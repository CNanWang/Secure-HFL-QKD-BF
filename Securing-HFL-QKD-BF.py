# -*- coding: utf-8 -*-
"""GHZ-based QKD + bit-flip key update for federated learning.

Key parameters (set in __main__):
    lr = 0.1                Adam learning rate
    ghz_d = 16              decoy photons per sequence (d = N/2, N = 32)
    abort_threshold = 0.10  decoy error threshold epsilon_th
    key_update_ts = 3       update period TS (GHZ re-key every 3rd round)

Figure 5: one establishment attempt = 4 sequences x d decoys = 64 photons.

Display convention: internal client id `cid` is 0-based (for indexing),
but all printed output follows the paper labels T1..T5 (see client_label).
"""

from typing import Tuple, Dict, List, Any
import random, base64, hashlib, io
import numpy as np
from cryptography.fernet import Fernet
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


# ---------------- pretty tables ----------------
def print_table(title: str, headers: List[str], rows: List[List[Any]], max_show: int = 12) -> None:
    if not rows:
        return
    str_rows = [[str(c) for c in r] for r in rows]
    if len(str_rows) > max_show:
        half = max_show // 2
        str_rows = str_rows[:half] + [['...'] + [''] * (len(headers) - 1)] + str_rows[-half:]
    widths = [len(h) for h in headers]
    for r in str_rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))

    def line(l, m, r_, fill='─'):
        return l + m.join(fill * (w + 2) for w in widths) + r_

    top, sep, bot = line('┌', '┬', '┐'), line('├', '┼', '┤'), line('└', '┴', '┘')
    bar = sum(widths) + 3 * len(headers) + 1
    print('\n' + '=' * bar)
    print(title)
    print('=' * bar)
    print(top)
    print('│ ' + ' │ '.join(h.ljust(widths[i]) for i, h in enumerate(headers)) + ' │')
    print(sep)
    for r in str_rows:
        if r[0] == '...':
            print('│ ' + '...'.ljust(widths[0]) + ' │ '
                  + ' │ '.join(''.ljust(widths[i]) for i in range(1, len(headers))) + ' │')
            print(sep)
        else:
            print('│ ' + ' │ '.join(r[i].ljust(widths[i]) for i in range(len(headers))) + ' │')
    print(bot)


def bits_preview(bits: List[int], n: int = 16) -> str:
    s = ''.join(map(str, bits))
    return s if len(s) <= n else s[:n] + '...'


def positions_preview(positions: List[int], n: int = 8) -> str:
    return ', '.join(str(p + 1) for p in positions[:n]) + (', ...' if len(positions) > n else '')


# [NEW] display helper: paper labels T1..T5 while internal cid stays 0-based
def client_label(cid: int) -> str:
    """Internal cid is 0-based (for indexing); display follows the paper: T1..T5."""
    return f"T{cid + 1}"


# ---------------- math / crypto ----------------
def stable_sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def serialize_array(arr: np.ndarray) -> bytes:
    bio = io.BytesIO(); np.save(bio, arr, allow_pickle=False); bio.seek(0)
    return bio.read()


def deserialize_array(b: bytes) -> np.ndarray:
    bio = io.BytesIO(b); bio.seek(0)
    return np.load(bio, allow_pickle=False)


def derive_fernet_key_from_bits(bits: List[int]) -> bytes:
    return base64.urlsafe_b64encode(
        hashlib.sha256(''.join(map(str, bits)).encode('utf-8')).digest())


SIMULATOR = AerSimulator()


# ---------------- eight GHZ types (Eq.(1)) ----------------
GHZ_PREP_GATES: Dict[int, List[Tuple[int, str]]] = {
    0: [],
    1: [(2, 'z')],
    2: [(0, 'x')],
    3: [(0, 'x'), (2, 'z')],
    4: [(1, 'x')],
    5: [(1, 'x'), (2, 'z')],
    6: [(0, 'x'), (1, 'x')],
    7: [(0, 'x'), (1, 'x'), (2, 'z')],
}

GHZ_SUPPORT: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (0, 0, 0),
    2: (1, 0, 0),
    3: (1, 0, 0),
    4: (0, 1, 0),
    5: (0, 1, 0),
    6: (1, 1, 0),
    7: (1, 1, 0),
}


def prepare_ghz_circuit(init_type: int) -> QuantumCircuit:
    qc = QuantumCircuit(3, 3)
    qc.h(0); qc.cx(0, 1); qc.cx(0, 2)
    for q, g in GHZ_PREP_GATES[init_type]:
        (qc.x if g == 'x' else qc.z)(q)
    return qc


def measure_ghz_z_once(t: int, xB: bool, xC: bool) -> Tuple[int, int, int]:
    qc = prepare_ghz_circuit(t)
    if xB:
        qc.x(1)
    if xC:
        qc.x(2)
    qc.measure([0, 1, 2], [0, 1, 2])
    counts = SIMULATOR.run(qc, shots=1).result().get_counts()
    out = next(iter(counts.keys())).replace(' ', '')
    return tuple(int(ch) for ch in out[::-1])


def recover_key_bits(t: int, outcome: Tuple[int, int, int]) -> Tuple[int, int]:
    a, b, c = outcome
    s1, s2, s3 = GHZ_SUPPORT[t]
    return (a ^ b) ^ (s1 ^ s2), (a ^ c) ^ (s1 ^ s3)


def self_test_eight_ghz_states(shots: int = 200) -> None:
    print("Self-test: 8 GHZ types x 4 Pauli ops ...")
    ok = True
    for t in range(8):
        for kB in (0, 1):
            for kC in (0, 1):
                qc = prepare_ghz_circuit(t)
                if kB:
                    qc.x(1)
                if kC:
                    qc.x(2)
                qc.measure([0, 1, 2], [0, 1, 2])
                for out in SIMULATOR.run(qc, shots=shots).result().get_counts():
                    a, b, c = (int(ch) for ch in out.replace(' ', '')[::-1])
                    if recover_key_bits(t, (a, b, c)) != (kB, kC):
                        ok = False
                        print(f"  MISMATCH: G{t}, applied=({kB},{kC}), outcome={out}")
    print("  Self-test PASSED (32/32 cases).\n" if ok else "  Self-test FAILED!\n")


# ---------------- decoy photons ----------------
def prepare_single_photon_circuit(state: str) -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    if state == '1':
        qc.x(0)
    elif state == '+':
        qc.h(0)
    elif state == '-':
        qc.x(0); qc.h(0)
    return qc


def measure_single_photon_once(state: str, basis: str) -> int:
    qc = prepare_single_photon_circuit(state)
    if basis.upper() == 'X':
        qc.h(0)
    qc.measure(0, 0)
    return int(next(iter(SIMULATOR.run(qc, shots=1).result().get_counts().keys()))[-1])


def decoy_expected_bit(state: str, basis: str):
    if basis == 'Z' and state in ('0', '1'):
        return int(state)
    if basis == 'X' and state == '+':
        return 0
    if basis == 'X' and state == '-':
        return 1
    return None


def make_decoy_entries(seq_len: int, d: int) -> List[Dict]:
    positions = sorted(random.sample(range(seq_len + d), d)) if d > 0 else []
    entries = []
    for pos in positions:
        basis = random.choice(['Z', 'X'])
        state = random.choice(['0', '1']) if basis == 'Z' else random.choice(['+', '-'])
        entries.append({'pos': pos, 'basis': basis, 'state': state})
    return entries


def check_decoy_channel(entries: List[Dict], attack_model: str, p_attack: float,
                        p_noise: float = 0.0) -> Tuple[float, int]:
    if not entries:
        return 0.0, 0
    errors = 0
    for ent in entries:
        expected = decoy_expected_bit(ent['state'], ent['basis'])
        measured = measure_single_photon_once(ent['state'], ent['basis'])
        if p_noise > 0 and random.random() < p_noise:
            measured ^= 1
        if attack_model == 'intercept_resend' and p_attack > 0 and random.random() < p_attack:
            measured ^= 1
        if expected is None or measured != expected:
            errors += 1
    return errors / float(len(entries)), errors


def intercept_resend_on_BC(triple: Tuple[int, int, int], p: float) -> Tuple[int, int, int]:
    a, b, c = triple
    if random.random() < p:
        b = random.randint(0, 1)
    if random.random() < p:
        c = random.randint(0, 1)
    return (a, b, c)


# ---------------- logistic regression ----------------
def logistic_loss_and_grad(w: np.ndarray, X: np.ndarray, y: np.ndarray):
    p = stable_sigmoid(X.dot(w))
    eps = 1e-9
    loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    return loss, X.T.dot(p - y), X.shape[0]


# ---------------- Figure 5: attack detection ----------------
def make_attack_detection_figure(n_groups: int = 32, d: int = 16,
                                 abort_threshold: float = 0.10,
                                 p_attack: float = 0.5, p_noise: float = 0.02,
                                 attempts: int = 5, seed: int = 2025,
                                 save_path: str = "figure5_attack_detection.png") -> None:
    """One establishment attempt = 4 sequences (B',C' outbound; BB',CC' return),
    each with d decoys -> 4*d = 64 photons checked per attempt."""
    random.seed(seed); np.random.seed(seed)
    err_attack, err_clean = [], []
    for _ in range(attempts):
        entries = [ent for s in range(4) for ent in make_decoy_entries(n_groups, d)]
        e, _ = check_decoy_channel(entries, 'intercept_resend', p_attack, p_noise)
        err_attack.append(e)
        e2, _ = check_decoy_channel(entries, 'none', 0.0, p_noise)
        err_clean.append(e2)

    x = np.arange(1, attempts + 1)
    plt.figure(figsize=(8.5, 4.6))
    plt.bar(x - 0.18, err_attack, width=0.36, color='#d62728', label='quantum + intercept-resend')
    plt.bar(x + 0.18, err_clean, width=0.36, color='#1f77b4', label='quantum, clean channel')
    plt.axhline(abort_threshold, color='k', ls='--', lw=1.5,
                label=fr'abort threshold ($\epsilon_{{th}}$) = {abort_threshold}')
    ax = plt.gca()
    for xi, ea, ec in zip(x, err_attack, err_clean):
        ax.text(xi - 0.18, ea + 0.012, f"{ea:.2f}", ha="center", fontsize=9)
        ax.text(xi + 0.18, ec + 0.012, f"{ec:.2f}", ha="center", fontsize=9)
        if ec == 0:  # mark zero-error attempts with a visible dot
            ax.plot(xi + 0.18, 0.006, 'o', color='#1f77b4',
                    markersize=5, clip_on=False, zorder=3)
    plt.xlabel('establishment attempt'); plt.ylabel('decoy-photon error rate')
    plt.ylim(0, 0.66)
    plt.legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=9)
    plt.grid(True, axis='y', alpha=0.4)
    plt.tight_layout(); plt.savefig(save_path, dpi=300, bbox_inches='tight'); plt.show()
    print(f"Figure 5 saved to {save_path}")


# ============================================================
# Core runner
# ============================================================
def run_fedfl_one_mode(
        mode: str,
        X_train_all: np.ndarray, y_train_all: np.ndarray,
        X_test: np.ndarray, y_test: np.ndarray,
        n_clients: int = 5, n_features: int = 12, fl_rounds: int = 12,
        lr: float = 0.1, random_seed: int = 2025,
        ghz_d: int = 16, client_private_key_len: int = 64,
        abort_threshold: float = 0.10, p_noise: float = 0.0,
        key_update_ts: int = 3, flip_fraction: float = 0.25,
        attack_model: str = 'none', p_attack: float = 0.0,
        max_retries: int = 3, verbose: bool = True,
        adam_beta1: float = 0.9, adam_beta2: float = 0.999,
        adam_eps: float = 1e-8, weight_decay: float = 1e-4
):
    assert mode in ('quantum', 'classical')
    np.random.seed(random_seed); random.seed(random_seed)

    clients_data, per, start = [], len(X_train_all) // n_clients, 0
    for i in range(n_clients):
        end = start + per if i < n_clients - 1 else len(X_train_all)
        clients_data.append((X_train_all[start:end], y_train_all[start:end]))
        start = end

    server_w = np.zeros(n_features)
    m_t = np.zeros_like(server_w); v_t = np.zeros_like(server_w); adam_t = 0

    client_bits_map: Dict[int, List[int]] = {}
    server_keys_map: Dict[int, List[int]] = {}
    client_fernets: Dict[int, Fernet] = {}
    qkey_rows: List[List[Any]] = []
    ghz_dist_records: List[Tuple[int, List[int]]] = []
    flip_rows: List[List[Any]] = []
    fl_round_rows: List[List[Any]] = []

    # ---- quantum establishment: N GHZ groups (random types) + d decoys per sequence ----
    def quantum_key_establish_for_client(cid: int) -> List[int]:
        attempt = 0
        L = client_private_key_len
        if L % 2 != 0:
            raise ValueError("client_private_key_len must be even (2N)")
        N, d = L // 2, ghz_d
        while attempt < max_retries:
            attempt += 1

            d_out = make_decoy_entries(N, d), make_decoy_entries(N, d)
            e_out = max(check_decoy_channel(d_out[0], attack_model, p_attack, p_noise)[0],
                        check_decoy_channel(d_out[1], attack_model, p_attack, p_noise)[0])
            if e_out > abort_threshold:  # epsilon_th, event-triggered
                if attempt < max_retries:
                    continue
                raise RuntimeError(f"Outbound decoy error exceeded the abort threshold "
                                   f"({e_out:.2f} > {abort_threshold}) after {max_retries} "
                                   f"attempts (client {client_label(cid)})")

            client_bits = [int(x) for x in np.random.randint(0, 2, size=L).tolist()]

            d_ret = make_decoy_entries(N, d), make_decoy_entries(N, d)
            e_ret = max(check_decoy_channel(d_ret[0], attack_model, p_attack, p_noise)[0],
                        check_decoy_channel(d_ret[1], attack_model, p_attack, p_noise)[0])
            if e_ret > abort_threshold:
                if attempt < max_retries:
                    continue
                raise RuntimeError(f"Return decoy error exceeded the abort threshold "
                                   f"({e_ret:.2f} > {abort_threshold}) after {max_retries} "
                                   f"attempts (client {client_label(cid)})")

            recovered: List[int] = []
            tampered, attacked = False, 0
            type_counts = [0] * 8
            for i in range(N):
                t = random.randint(0, 7)
                type_counts[t] += 1
                raw = measure_ghz_z_once(t, client_bits[2 * i] == 1, client_bits[2 * i + 1] == 1)
                raw2 = (intercept_resend_on_BC(raw, p_attack)
                        if attack_model == 'intercept_resend' and p_attack > 0 else raw)
                if raw != raw2:
                    tampered, attacked = True, attacked + 1
                    break
                recovered += list(recover_key_bits(t, raw2))
            if tampered:
                if attempt < max_retries:
                    continue
                raise RuntimeError(f"Quantum channel tampered repeatedly (client {client_label(cid)})")

            mismatch = sum(1 for a, b in zip(recovered, client_bits) if a != b)
            qkey_rows.append([client_label(cid), attempt, N, d,
                              f"{e_out:.4f}", f"{e_ret:.4f}",
                              f"{mismatch}/{L}", attacked,
                              bits_preview(recovered),
                              "OK" if mismatch == 0 and attacked == 0 else "FAIL"])
            ghz_dist_records.append((cid, type_counts))
            return recovered
        raise RuntimeError("Unexpected establishment flow")

    # classical mode: fresh random bits over the classical channel, every call
    def classical_key_establish_for_client(cid: int) -> List[int]:
        L = client_private_key_len
        bits = [int(x) for x in np.random.randint(0, 2, size=L).tolist()]
        # [CHANGED] dedicated 5-column row for the classical table
        qkey_rows.append([client_label(cid), f"{L} bits",
                          "fresh random bits", bits_preview(bits), "OK"])
        return bits

    # bit-flip update: CS picks positions, sends them to Ti (quantum mode only)
    def bit_flip_key_update_for_client(cid: int, round_id: int) -> None:
        prev_cs, prev_ti = server_keys_map[cid], client_bits_map[cid]
        L = len(prev_cs)
        n_flips = max(1, int(round(L * flip_fraction)))
        positions = sorted(random.sample(range(L), n_flips))
        new_cs, new_ti = prev_cs.copy(), prev_ti.copy()
        for p in positions:
            new_cs[p] ^= 1
            new_ti[p] ^= 1
        mismatch = sum(1 for a, b in zip(new_cs, new_ti) if a != b)
        # [CHANGED] client label T1..T5
        flip_rows.append([round_id, client_label(cid), n_flips, positions_preview(positions),
                          f"{mismatch}/{L}", "OK" if mismatch == 0 else "FAIL"])
        client_bits_map[cid], server_keys_map[cid] = new_ti, new_cs

    def install_key(cid: int, bits: List[int]) -> None:
        client_bits_map[cid] = list(bits)
        server_keys_map[cid] = list(bits)
        client_fernets[cid] = Fernet(derive_fernet_key_from_bits(bits))

    # [CHANGED] two dedicated header sets instead of one shared header
    KQ_HEADER_QUANTUM = ["Client", "Tries", "N", "d", "Out err", "Ret err",
                         "Key mismatch (CS vs Ti)", "Attacked", "Key (preview)", "Status"]
    KQ_HEADER_CLASSICAL = ["Client", "Key length", "Key source", "Key (preview)", "Status"]

    # [CHANGED] banner: multi-line, mode-specific layout
    if verbose:
        print(f"\n>>> {mode.upper()} mode: key management")
        if mode == 'quantum':
            print(f"    GHZ groups per client  : N = {client_private_key_len // 2} (8 random types)")
            print(f"    decoys per sequence    : d = {ghz_d}")
            print(f"    baseline noise         : {p_noise:.0%}")
            print(f"    abort threshold        : eps_th = {abort_threshold}")
        else:
            print(f"    key source          : fresh random bits (classical channel)")
            print(f"    key length / client : {client_private_key_len} bits")
            print(f"    eavesdropping test  : none")

    for cid in range(len(clients_data)):
        bits = (quantum_key_establish_for_client(cid) if mode == 'quantum'
                else classical_key_establish_for_client(cid))
        install_key(cid, bits)

    # [CHANGED] header selected by mode
    if qkey_rows:
        header = KQ_HEADER_QUANTUM if mode == 'quantum' else KQ_HEADER_CLASSICAL
        print_table(f"{mode.upper()} Key Distribution (Round 1)", header, qkey_rows)

    # [CHANGED] client label T1..T5
    for cid_, dist in ghz_dist_records:
        print(f" [Init-state distribution] {client_label(cid_)}: "
              + ", ".join(f"G{k}:{v}" for k, v in enumerate(dist) if v > 0))
    qkey_rows.clear(); ghz_dist_records.clear()

    class ClientLocal:
        def __init__(self, cid, Xloc, yloc, fernet):
            self.id, self.X, self.y = cid, Xloc, yloc
            self.fernet = fernet

        def local_grad(self, w):
            return logistic_loss_and_grad(w, self.X, self.y)

        def encrypt_arr(self, arr):
            return self.fernet.encrypt(serialize_array(arr))

        def decrypt_arr(self, tok):
            return deserialize_array(self.fernet.decrypt(tok))

    clients = [ClientLocal(cid, clients_data[cid][0], clients_data[cid][1], client_fernets[cid])
               for cid in range(len(clients_data))]

    server_fernets = dict(client_fernets)
    rng = np.random.default_rng(random_seed + 9999)

    rounds, tr_l, te_l, te_a = [], [], [], []

    for rnd in range(1, fl_rounds + 1):
        # ---- key schedule, mode-aware ----
        if mode == 'classical':
            tag = "classical key distribution"
            for cid in range(len(clients_data)):
                bits = classical_key_establish_for_client(cid)
                install_key(cid, bits)
                clients[cid].fernet = client_fernets[cid]
                server_fernets[cid] = client_fernets[cid]
            if verbose:
                # [CHANGED] T1-T5 labels instead of T0-T4
                print(f" Round {rnd}: fresh {client_private_key_len}-bit keys re-distributed to "
                      f"{client_label(0)}-{client_label(len(clients_data) - 1)} "
                      f"over the classical channel (no eavesdropping test).")
            # [FIXED] clear moved out of `if verbose:` so rows never accumulate
            qkey_rows.clear()
        else:
            # quantum schedule: GHZ establishment in round 1 and every TS-th round
            # (time-triggered); CS-initiated bit flips in between.
            if rnd == 1:
                tag = "initial key"
            elif (rnd - 1) % key_update_ts == 0:
                tag = "GHZ re-key"
                for cid in range(len(clients_data)):
                    bits = quantum_key_establish_for_client(cid)
                    install_key(cid, bits)
                    clients[cid].fernet = client_fernets[cid]
                    server_fernets[cid] = client_fernets[cid]
                # [CHANGED] header renamed to KQ_HEADER_QUANTUM
                if verbose and qkey_rows:
                    print_table(f"QUANTUM Round {rnd}: GHZ Re-key Summary",
                                KQ_HEADER_QUANTUM, qkey_rows)
                qkey_rows.clear(); ghz_dist_records.clear()
            else:
                tag = "bit-flip"
                start_idx = len(flip_rows)
                for cid in range(len(clients_data)):
                    bit_flip_key_update_for_client(cid, rnd)
                    clients[cid].fernet = client_fernets[cid]
                    server_fernets[cid] = client_fernets[cid]
                if verbose and len(flip_rows) > start_idx:
                    print_table(f"QUANTUM Round {rnd}: Bit-Flip Key Update (CS -> Ti)",
                                ["Round", "Client", "#Flips",
                                 "Positions sent by CS", "Mismatch", "Status"],
                                flip_rows[start_idx:])

        # ---- masked gradients + Fernet ----
        pairwise = {c.id: {j: rng.normal(0, 1, n_features)
                           for j in (o.id for o in clients if o.id != c.id)}
                    for c in clients}
        encrypted, total_n = {}, 0
        for c in clients:
            _, gsum, ns = c.local_grad(server_w)
            total_n += ns
            m_out = (np.sum(np.stack(list(pairwise[c.id].values())), axis=0)
                     if pairwise[c.id] else np.zeros(n_features))
            m_in = sum(pairwise[j][c.id] for j in pairwise if j != c.id)
            encrypted[c.id] = c.encrypt_arr(gsum + m_out - m_in)
        agg = sum((deserialize_array(server_fernets[cid].decrypt(tok))
                   for cid, tok in encrypted.items()),
                  start=np.zeros(n_features))
        avg_grad = agg / float(total_n) + (weight_decay * server_w if weight_decay > 0 else 0)

        adam_t += 1
        m_t = adam_beta1 * m_t + (1 - adam_beta1) * avg_grad
        v_t = adam_beta2 * v_t + (1 - adam_beta2) * (avg_grad ** 2)
        server_w -= lr * ((m_t / (1 - adam_beta1 ** adam_t)) /
                          (np.sqrt(v_t / (1 - adam_beta2 ** adam_t)) + adam_eps))

        for c in clients:
            _ = c.decrypt_arr(server_fernets[c.id].encrypt(serialize_array(server_w)))

        train_loss, _, _ = logistic_loss_and_grad(server_w, X_train_all, y_train_all)
        p_test = stable_sigmoid(X_test.dot(server_w))
        eps = 1e-9
        test_loss = -np.mean(y_test * np.log(p_test + eps) + (1 - y_test) * np.log(1 - p_test + eps))
        test_acc = float(np.mean((p_test >= 0.5).astype(int) == y_test))

        rounds.append(rnd); tr_l.append(train_loss); te_l.append(test_loss); te_a.append(test_acc)
        fl_round_rows.append([rnd, tag, f"{train_loss:.4f}", f"{test_loss:.4f}", f"{test_acc:.4f}"])

        if verbose and fl_round_rows:
            print_table(f"{mode.upper()} Federated Learning Rounds",
                        ["Round", "Key schedule", "Training loss", "Test loss", "Test acc"],
                        fl_round_rows, max_show=9)

    return {'rounds': rounds, 'train_losses': tr_l, 'test_losses': te_l, 'test_accs': te_a,
            'server_w': server_w, 'client_bits_map': client_bits_map,
            'server_keys_map': server_keys_map, 'flip_rows': flip_rows}


# ---------------- comparer (Figure 4) ----------------
def compare_quantum_vs_classical(
        n_clients=5, samples_per_client=300, n_features=12, fl_rounds=12,
        lr=0.1, random_seed=2025, ghz_d=16, client_private_key_len=64,
        abort_threshold=0.10, p_noise=0.0, key_update_ts=3,
        attack_model='none', p_attack=0.0, max_retries=3, verbose=True,
        fig4_save_path="figure4_loss_accuracy.png"
):
    X, y = make_classification(n_samples=n_clients * samples_per_client,
                               n_features=n_features,
                               n_informative=max(2, int(n_features * 0.8)),
                               n_redundant=0, n_clusters_per_class=1,
                               class_sep=1.5, random_state=random_seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=random_seed)
    sc = StandardScaler().fit(X_tr)
    X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)

    hq = run_fedfl_one_mode('quantum', X_tr, y_tr, X_te, y_te,
                            n_clients=n_clients, n_features=n_features,
                            fl_rounds=fl_rounds, lr=lr, random_seed=random_seed,
                            ghz_d=ghz_d, client_private_key_len=client_private_key_len,
                            abort_threshold=abort_threshold, p_noise=p_noise,
                            key_update_ts=key_update_ts,
                            attack_model=attack_model, p_attack=p_attack,
                            max_retries=max_retries, verbose=verbose)
    hc = run_fedfl_one_mode('classical', X_tr, y_tr, X_te, y_te,
                            n_clients=n_clients, n_features=n_features,
                            fl_rounds=fl_rounds, lr=lr, random_seed=random_seed,
                            ghz_d=ghz_d, client_private_key_len=client_private_key_len,
                            abort_threshold=abort_threshold, p_noise=p_noise,
                            key_update_ts=key_update_ts,
                            attack_model='none', p_attack=0.0,
                            max_retries=max_retries, verbose=verbose)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(hq['rounds'], hq['train_losses'], color='#1f77b4', lw=2, label='quantum training loss')
    plt.plot(hq['rounds'], hq['test_losses'], color='#4c8cff', lw=2, label='quantum test loss')
    plt.plot(hc['rounds'], hc['train_losses'], '--', color='#d62728', lw=2, label='classical training loss')
    plt.plot(hc['rounds'], hc['test_losses'], '--', color='#ff6b6b', lw=2, label='classical test loss')
    plt.xlabel('round'); plt.ylabel('loss'); plt.title('Loss: quantum vs classical'); plt.legend()
    plt.grid(True, alpha=0.6, lw=0.5)

    plt.subplot(1, 2, 2)
    plt.plot(hq['rounds'], hq['test_accs'], color='#1f77b4', lw=2, label='quantum test accuracy')
    plt.plot(hc['rounds'], hc['test_accs'], '--', color='#d62728', lw=2, label='classical test accuracy')
    plt.xlabel('round'); plt.ylabel('accuracy'); plt.ylim(0, 1.0)
    plt.title('Test Accuracy: quantum vs classical'); plt.legend()
    plt.grid(True, alpha=0.6, lw=0.5)

    plt.tight_layout(); plt.savefig(fig4_save_path, dpi=300); plt.show()
    print(f"Figure 4 saved to {fig4_save_path}")
    return hq, hc


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    self_test_eight_ghz_states(shots=200)

    # ---- Experiment 1: clean comparison (2% baseline noise, epsilon_th = 0.10) ----
    hist_q, hist_c = compare_quantum_vs_classical(
        n_clients=5, samples_per_client=300, n_features=12, fl_rounds=9,
        lr=0.1, random_seed=2025, ghz_d=16, client_private_key_len=64,
        abort_threshold=0.10, p_noise=0.02,
        key_update_ts=3,  # TS ('Middle'); 2 for 'High'
        attack_model='none', p_attack=0.0, max_retries=8, verbose=True,
    )

    print_table("Final Comparison (last round)",
                ["Mode", "Training loss", "Test loss", "Test acc"],
                [["Quantum", f"{hist_q['train_losses'][-1]:.4f}",
                  f"{hist_q['test_losses'][-1]:.4f}", f"{hist_q['test_accs'][-1]:.4f}"],
                 ["Classical", f"{hist_c['train_losses'][-1]:.4f}",
                  f"{hist_c['test_losses'][-1]:.4f}", f"{hist_c['test_accs'][-1]:.4f}"]])

    # ---- Figure 5: one attempt = 4 sequences x 16 decoys = 64 photons ----
    make_attack_detection_figure(n_groups=32, d=16, abort_threshold=0.10,
                                 p_attack=0.5, p_noise=0.02,
                                 attempts=5, seed=2025)

    # ---- Experiment 2: intercept-resend abort demo ----
    print("\n" + "#" * 64)
    print("# Experiment 2: intercept-resend attack detection (quantum setup)")
    print("#" * 64)
    X2, y2 = make_classification(n_samples=1500, n_features=12, n_informative=9,
                                 n_redundant=0, n_clusters_per_class=1,
                                 class_sep=1.5, random_state=2025)
    X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2, y2, test_size=0.2, random_state=2025)
    sc2 = StandardScaler().fit(X2_tr)
    try:
        run_fedfl_one_mode('quantum', sc2.transform(X2_tr), y2_tr,
                           sc2.transform(X2_te), y2_te,
                           n_clients=5, n_features=12, fl_rounds=3, lr=0.1,
                           random_seed=2025, ghz_d=16, client_private_key_len=64,
                           abort_threshold=0.10, p_noise=0.02, key_update_ts=3,
                           attack_model='intercept_resend', p_attack=0.5,
                           max_retries=5, verbose=True)
    except RuntimeError as e:
        print(f"\n[ABORT as expected] {e}")
        print("The classical setup applies no channel-level eavesdropping test.")
