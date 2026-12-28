"""GHZ-based QKD + bit-flip key update for federated learning.

Key parameters (set in __main__):
    lr = 0.1             Adam learning rate
    ghz_d = 16           decoy photons per sequence (d = N/2, N = 32)
    EPS_TH = 0.15        decoy error threshold epsilon_th (adopted value)
    key_update_ts = 3    update period UP (GHZ re-key every 3rd round)

Protected channel (Sections 2.5 and 3.3):
  * Every payload token carries the associated data (i, j, direction) inside the
    plaintext, so the Fernet HMAC covers it together with the message.
  * The bit-flip message Delta f_ij is sent by CS to Ti alone, not broadcast.
    It carries a MAC under K_i(j-1) and the round index j.

Experiments, numbered by order of appearance in the console output:
  1. main configuration, synthetic set, logistic regression -> Figure 4, Table 4
  2. intercept-measure-resend detection -> Figure 5
  3. extended configurations, 24 runs -> Table 6 and Table 9
  4. seed sweep, partition sweep, 30-round run -> Table 7, Section 4.2.3
  5. sensitivity analysis -> Table 8
"""

from typing import Tuple, Dict, List, Any
import random, base64, hashlib, hmac, io
import numpy as np
from cryptography.fernet import Fernet, InvalidToken
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from sklearn.datasets import make_classification, load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG1_PATH = "figure4_loss_accuracy.png"
FIG2_PATH = "figure5_attack_detection.png"

EPS_TH = 0.15   # adopted abort threshold, Section 4.2.1
GHZ_N = 32      # GHZ states per establishment (N)
GHZ_D = 16      # decoy photons per sequence (d = N/2)


# ---------------- display helpers ----------------
def client_label(cid: int) -> str:
    return f"T{cid + 1}"


MODEL_LABEL = {'logistic': 'logistic regression', 'mlp': 'two-layer perceptron'}
PART_LABEL = {'ordered': 'ordered', 'dirichlet': 'Dirichlet a=0.1', 'sorted': 'label-sorted'}


def print_table(title: str, headers: List[str], rows: List[List[Any]], max_show: int = 20) -> None:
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

    def line(l, m, r_):
        return l + m.join('─' * (w + 2) for w in widths) + r_

    top, sep, bot = line('┌', '┬', '┐'), line('├', '┼', '┤'), line('└', '┴', '┘')
    print('\n' + title)
    print(top)
    print('│ ' + ' │ '.join(h.ljust(widths[i]) for i, h in enumerate(headers)) + ' │')
    print(sep)
    for r in str_rows:
        if r[0] == '...':
            print('│ ' + '...'.ljust(widths[0]) + ' │')
            print(sep)
        else:
            print('│ ' + ' │ '.join(r[i].ljust(widths[i]) for i in range(len(headers))) + ' │')
    print(bot)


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
    bio = io.BytesIO(b)
    return np.load(bio, allow_pickle=False)


def derive_fernet_key_from_bits(bits: List[int]) -> bytes:
    """64 bits -> 64-char string -> SHA-256 -> 32 bytes -> base64url."""
    return base64.urlsafe_b64encode(
        hashlib.sha256(''.join(map(str, bits)).encode('utf-8')).digest())


SIMULATOR = AerSimulator()


# ---------------- protected channel (Sections 2.5 and 3.3) ----------------
STATS: Dict[str, int] = {"ad_failures": 0}


def frame_ad(i: int, j: int, direction: str, payload: bytes) -> bytes:
    header = f"{i}|{j}|{direction}".encode("ascii")
    return len(header).to_bytes(2, "big") + header + payload


def unframe_ad(blob: bytes, i: int, j: int, direction: str) -> bytes:
    if len(blob) < 2:
        STATS["ad_failures"] += 1
        raise ValueError("token too short")
    n = int.from_bytes(blob[:2], "big")
    if len(blob) < 2 + n:
        STATS["ad_failures"] += 1
        raise ValueError("truncated associated data")
    header = blob[2:2 + n].decode("ascii", "replace")
    expected = f"{i}|{j}|{direction}"
    if header != expected:
        STATS["ad_failures"] += 1
        raise ValueError(f"associated data mismatch: {header!r} != {expected!r}")
    return blob[2 + n:]


def encrypt_ad(fernet: Fernet, arr: np.ndarray, i: int, j: int, direction: str) -> bytes:
    return fernet.encrypt(frame_ad(i, j, direction, serialize_array(arr)))


def decrypt_ad(fernet: Fernet, token: bytes, i: int, j: int, direction: str) -> np.ndarray:
    try:
        blob = fernet.decrypt(token)
    except InvalidToken:
        STATS["ad_failures"] += 1
        raise
    return deserialize_array(unframe_ad(blob, i, j, direction))


def _mac_key(prev_bits: List[int]) -> bytes:
    return hmac.new(derive_fernet_key_from_bits(prev_bits)[:16], b"flip-update", hashlib.sha256).digest()


# ---------------- eight GHZ types (Eq.(1)) ----------------
GHZ_PREP_GATES: Dict[int, List[Tuple[int, str]]] = {
    0: [], 1: [(2, 'z')], 2: [(0, 'x')], 3: [(0, 'x'), (2, 'z')],
    4: [(1, 'x')], 5: [(1, 'x'), (2, 'z')],
    6: [(0, 'x'), (1, 'x')], 7: [(0, 'x'), (1, 'x'), (2, 'z')],
}

GHZ_SUPPORT: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0), 1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 0, 0),
    4: (0, 1, 0), 5: (0, 1, 0), 6: (1, 1, 0), 7: (1, 1, 0),
}


def prepare_ghz_circuit(init_type: int) -> QuantumCircuit:
    qc = QuantumCircuit(3, 3)
    qc.h(0); qc.cx(0, 1); qc.cx(0, 2)
    for q, g in GHZ_PREP_GATES[init_type]:
        (qc.x if g == 'x' else qc.z)(q)
    return qc


def measure_ghz_z_once(t: int, xB: bool, xC: bool) -> Tuple[int, int, int]:
    qc = prepare_ghz_circuit(t)
    if xB: qc.x(1)
    if xC: qc.x(2)
    qc.measure([0, 1, 2], [0, 1, 2])
    counts = SIMULATOR.run(qc, shots=1).result().get_counts()
    out = next(iter(counts.keys())).replace(' ', '')
    return tuple(int(ch) for ch in out[::-1])


def recover_key_bits(t: int, outcome: Tuple[int, int, int]) -> Tuple[int, int]:
    a, b, c = outcome
    s1, s2, s3 = GHZ_SUPPORT[t]
    return (a ^ b) ^ (s1 ^ s2), (a ^ c) ^ (s1 ^ s3)


def self_test_eight_ghz_states(shots: int = 200) -> bool:
    ok = True
    for t in range(8):
        for kB in (0, 1):
            for kC in (0, 1):
                qc = prepare_ghz_circuit(t)
                if kB: qc.x(1)
                if kC: qc.x(2)
                qc.measure([0, 1, 2], [0, 1, 2])
                for out in SIMULATOR.run(qc, shots=shots).result().get_counts():
                    a, b, c = (int(ch) for ch in out.replace(' ', '')[::-1])
                    if recover_key_bits(t, (a, b, c)) != (kB, kC):
                        ok = False
    print(f"[self-test] 8 GHZ types x 4 Pauli ops: {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- decoy photons ----------------
def prepare_single_photon_circuit(state: str) -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    if state == '1': qc.x(0)
    elif state == '+': qc.h(0)
    elif state == '-': qc.x(0); qc.h(0)
    return qc


def measure_single_photon_once(state: str, basis: str) -> int:
    qc = prepare_single_photon_circuit(state)
    if basis.upper() == 'X': qc.h(0)
    qc.measure(0, 0)
    return int(next(iter(SIMULATOR.run(qc, shots=1).result().get_counts().keys()))[-1])


def decoy_expected_bit(state: str, basis: str):
    if basis == 'Z' and state in ('0', '1'): return int(state)
    if basis == 'X' and state == '+': return 0
    if basis == 'X' and state == '-': return 1
    return None


def make_decoy_entries(seq_len: int, d: int) -> List[Dict]:
    positions = sorted(random.sample(range(seq_len + d), d)) if d > 0 else []
    entries = []
    for pos in positions:
        basis = random.choice(['Z', 'X'])
        state = random.choice(['0', '1']) if basis == 'Z' else random.choice(['+', '-'])
        entries.append({'pos': pos, 'basis': basis, 'state': state})
    return entries


def check_decoy_channel(entries: List[Dict], attack_model: str, p_attack: float, p_noise: float = 0.0, return_flags: bool = False):
    if not entries:
        return (0.0, []) if return_flags else 0.0
    errors, flags = 0, []
    for ent in entries:
        expected = decoy_expected_bit(ent['state'], ent['basis'])
        measured = measure_single_photon_once(ent['state'], ent['basis'])
        if p_noise > 0 and random.random() < p_noise:
            measured ^= 1
        if attack_model == 'intercept_resend' and p_attack > 0 and random.random() < p_attack:
            measured ^= 1
        bad = (expected is None or measured != expected)
        errors += bad
        flags.append(int(bad))
    return (errors / float(len(entries)), flags) if return_flags else errors / float(len(entries))


def intercept_resend_on_BC(triple: Tuple[int, int, int], p: float) -> Tuple[int, int, int]:
    a, b, c = triple
    if random.random() < p: b = random.randint(0, 1)
    if random.random() < p: c = random.randint(0, 1)
    return (a, b, c)


# ---------------- models ----------------
def logistic_loss_and_grad(w: np.ndarray, X: np.ndarray, y: np.ndarray):
    p = stable_sigmoid(X.dot(w)); eps = 1e-9
    loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    return loss, X.T.dot(p - y), X.shape[0]


def make_model(model: str, n_features: int, hidden_units: int, seed: int):
    if model == 'logistic':
        w0 = np.zeros(n_features)

        def f(params, X, y):
            return logistic_loss_and_grad(params, X, y)

        def predict(params, X):
            return stable_sigmoid(X.dot(params))
        return w0, f, predict

    if model == 'mlp':
        h = hidden_units
        rng = np.random.default_rng(seed)
        W1 = rng.normal(0.0, np.sqrt(2.0 / n_features), size=(n_features, h))
        b1 = np.zeros(h)
        W2 = rng.normal(0.0, np.sqrt(2.0 / h), size=(h,))
        b2 = np.zeros(1)
        w0 = np.concatenate([W1.ravel(), b1, W2, b2])
        n1 = n_features * h

        def unpack(p):
            return (p[:n1].reshape(n_features, h), p[n1:n1 + h], p[n1 + h:n1 + 2 * h], p[n1 + 2 * h:])

        def forward(p, X):
            W1_, b1_, W2_, b2_ = unpack(p)
            z1 = X.dot(W1_) + b1_
            a1 = np.maximum(z1, 0.0)
            z2 = a1.dot(W2_) + b2_
            return z1, a1, z2

        def f(params, X, y):
            W1_, b1_, W2_, b2_ = unpack(params)
            z1, a1, z2 = forward(params, X)
            p = stable_sigmoid(z2); eps = 1e-9
            loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            dz2 = (p - y) / X.shape[0]
            gW2 = a1.T.dot(dz2); gb2 = dz2.sum()
            da1 = np.outer(dz2, W2_); dz1 = da1 * (z1 > 0)
            gW1 = X.T.dot(dz1); gb1 = dz1.sum(axis=0)
            g = np.concatenate([gW1.ravel(), gb1, gW2, [gb2]])
            return loss, g, X.shape[0]

        def predict(params, X):
            _, _, z2 = forward(params, X)
            return stable_sigmoid(z2)
        return w0, f, predict

    raise ValueError(f"unknown model: {model}")


# ---------------- datasets ----------------
def load_dataset(name: str, total_samples: int = 1500, seed: int = 2025):
    if name == 'synthetic':
        X, y = make_classification(n_samples=total_samples, n_features=12, n_informative=9,
                                   n_redundant=0, n_clusters_per_class=1, class_sep=1.5, random_state=seed)
    elif name == 'breast_cancer':
        data = load_breast_cancer(); X, y = data.data, data.target
    elif name == 'digits2':
        data = load_digits(); X, y = data.data, (data.target >= 5).astype(int)
    else:
        raise ValueError(f"unknown dataset: {name}")
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


# ---------------- data partitions (Section 4.2.3) ----------------
def partition_indices(y, n_clients: int, mode: str = 'ordered', alpha: float = 0.1, seed: int = 2025) -> List[List[int]]:
    """ordered: generator order; sorted: one class per client; dirichlet: class-wise Dirichlet(alpha) split."""
    n = len(y)
    rng = np.random.default_rng(seed)
    if mode == 'ordered':
        per = n // n_clients
        return [list(range(i * per, (i + 1) * per if i < n_clients - 1 else n)) for i in range(n_clients)]
    if mode == 'sorted':
        order = np.argsort(y, kind='stable')
        return [list(order[i * n // n_clients:(i + 1) * n // n_clients]) for i in range(n_clients)]
    if mode == 'dirichlet':
        idx = [[] for _ in range(n_clients)]
        for c in np.unique(y):
            cls = rng.permutation(np.where(y == c)[0])
            props = rng.dirichlet([alpha] * n_clients)
            cuts = np.unique(np.clip((np.cumsum(props) * len(cls)).astype(int)[:-1], 0, len(cls) - 1))
            for cid, part in enumerate(np.split(cls, cuts)):
                idx[cid].extend(part.tolist())
        return [sorted(x) for x in idx]
    raise ValueError(f"unknown partition: {mode}")


# ---------------- Figure 5 (attack detection) ----------------
def make_attack_detection_figure(n_groups: int = GHZ_N, d: int = GHZ_D, abort_threshold: float = EPS_TH, p_attack: float = 0.5, p_noise: float = 0.02, attempts: int = 5, seed: int = 2025, save_path: str = FIG2_PATH) -> None:
    random.seed(seed); np.random.seed(seed)
    half, tot = 2 * d, 4 * d
    rec = {k: [] for k in ('a_out', 'a_ret', 'c_out', 'c_ret')}
    for _ in range(attempts):
        entries = [ent for _ in range(4) for ent in make_decoy_entries(n_groups, d)]
        _, fa = check_decoy_channel(entries, 'intercept_resend', p_attack, p_noise, return_flags=True)
        _, fc = check_decoy_channel(entries, 'none', 0.0, p_noise, return_flags=True)
        rec['a_out'].append(sum(fa[:half])); rec['a_ret'].append(sum(fa[half:]))
        rec['c_out'].append(sum(fc[:half])); rec['c_ret'].append(sum(fc[half:]))
    x = np.arange(1, attempts + 1)
    f = lambda k: np.array(rec[k], dtype=float) / tot
    plt.figure(figsize=(8.5, 4.8))
    plt.bar(x - 0.18, f('a_out'), width=0.36, color='#d62728', label='intercept-measure-resend, outbound (32)')
    plt.bar(x - 0.18, f('a_ret'), width=0.36, bottom=f('a_out'), color='#d62728', alpha=0.55, hatch='//', edgecolor='white', label='intercept-measure-resend, return (32)')
    plt.bar(x + 0.18, f('c_out'), width=0.36, color='#1f77b4', label='honest channel, outbound (32)')
    plt.bar(x + 0.18, f('c_ret'), width=0.36, bottom=f('c_out'), color='#1f77b4', alpha=0.55, hatch='//', edgecolor='white', label='honest channel, return (32)')
    plt.axhline(abort_threshold, color='k', ls='--', lw=1.5, label=fr'abort threshold ($\varepsilon_{{th}}$) = {abort_threshold}')
    for xi, ao, ar, co, cr in zip(x, rec['a_out'], rec['a_ret'], rec['c_out'], rec['c_ret']):
        plt.text(xi - 0.18, (ao + ar) / tot + 0.012, f"{ao + ar}/{tot}", ha="center", fontsize=8)
        plt.text(xi + 0.18, (co + cr) / tot + 0.012, f"{co + cr}/{tot}", ha="center", fontsize=8)
    plt.xlabel('establishment attempt')
    plt.ylabel('wrong decoys / 64 decoys per attempt')
    plt.ylim(0, 0.66)
    plt.legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=8)
    plt.grid(True, axis='y', alpha=0.4)
    plt.tight_layout(); plt.savefig(save_path, dpi=300, bbox_inches='tight'); plt.close()
    pooled_a = [(a + r) / tot for a, r in zip(rec['a_out'], rec['a_ret'])]
    pooled_c = [(a + r) / tot for a, r in zip(rec['c_out'], rec['c_ret'])]
    print(f"[figure 5] saved to {save_path} "
          f"(attack {min(pooled_a):.2f}-{max(pooled_a):.2f}, clean {max(pooled_c):.2f})")


# ============================================================
# Core runner
# ============================================================
def run_fedfl_one_mode(
    mode: str, X_train_all: np.ndarray, y_train_all: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
    n_clients: int = 5, fl_rounds: int = 9, lr: float = 0.1, random_seed: int = 2025,
    ghz_d: int = GHZ_D, client_private_key_len: int = 64, abort_threshold: float = EPS_TH,
    p_noise: float = 0.0, key_update_ts: int = 3, flip_fraction: float = 0.25,
    attack_model: str = 'none', p_attack: float = 0.0, max_retries: int = 3,
    adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_eps: float = 1e-8,
    weight_decay: float = 1e-4, model: str = 'logistic', hidden_units: int = 32,
    partition: str = 'ordered', dirichlet_alpha: float = 0.1,
):
    assert mode in ('quantum', 'classical')
    np.random.seed(random_seed); random.seed(random_seed)
    n_features = X_train_all.shape[1]
    w0, loss_and_grad, predict = make_model(model, n_features, hidden_units, random_seed + 4242)

    # --- data partition across clients (Section 3.4, Section 4.2.3) ---
    idx = partition_indices(y_train_all, n_clients, partition, dirichlet_alpha, random_seed)
    if any(len(ix) == 0 for ix in idx):
        raise ValueError(f"empty client under partition '{partition}'; raise alpha or lower the client count")
    clients_data = [(X_train_all[idx[i]], y_train_all[idx[i]]) for i in range(n_clients)]

    server_w = w0.copy()
    m_t = np.zeros_like(server_w); v_t = np.zeros_like(server_w); adam_t = 0
    client_bits_map: Dict[int, List[int]] = {}
    server_keys_map: Dict[int, List[int]] = {}
    client_fernets: Dict[int, Fernet] = {}

    def quantum_key_establish_for_client(cid: int) -> List[int]:
        attempt, L = 0, client_private_key_len
        if L % 2 != 0:
            raise ValueError("client_private_key_len must be even (2N)")
        N, d = L // 2, ghz_d
        while attempt < max_retries:
            attempt += 1
            d_out = make_decoy_entries(N, d), make_decoy_entries(N, d)
            e_out = max(check_decoy_channel(d_out[0], attack_model, p_attack, p_noise),
                        check_decoy_channel(d_out[1], attack_model, p_attack, p_noise))
            if e_out > abort_threshold:
                if attempt < max_retries:
                    continue
                raise RuntimeError(f"Outbound decoy error exceeded the abort threshold "
                                   f"({e_out:.2f} > {abort_threshold}), client {client_label(cid)}")
            client_bits = [int(x) for x in np.random.randint(0, 2, size=L).tolist()]
            d_ret = make_decoy_entries(N, d), make_decoy_entries(N, d)
            e_ret = max(check_decoy_channel(d_ret[0], attack_model, p_attack, p_noise),
                        check_decoy_channel(d_ret[1], attack_model, p_attack, p_noise))
            if e_ret > abort_threshold:
                if attempt < max_retries:
                    continue
                raise RuntimeError(f"Return decoy error exceeded the abort threshold "
                                   f"({e_ret:.2f} > {abort_threshold}), client {client_label(cid)}")
            recovered: List[int] = []
            tampered = False
            for i in range(N):
                t = random.randint(0, 7)
                raw = measure_ghz_z_once(t, client_bits[2 * i] == 1, client_bits[2 * i + 1] == 1)
                raw2 = (intercept_resend_on_BC(raw, p_attack) if attack_model == 'intercept_resend' and p_attack > 0 else raw)
                if raw != raw2:
                    tampered = True
                    break
                recovered += list(recover_key_bits(t, raw2))
            if tampered:
                if attempt < max_retries:
                    continue
                raise RuntimeError(f"Quantum channel tampered repeatedly, client {client_label(cid)}")
            return recovered
        raise RuntimeError("Unexpected establishment flow")

    def classical_key_establish_for_client(cid: int) -> List[int]:
        return [int(x) for x in np.random.randint(0, 2, size=client_private_key_len).tolist()]

    # --- bit-flip update: CS sends Delta f_ij to Ti alone (Section 3.3) ---
    def cs_make_flip_message(cid: int, rnd: int) -> Dict[str, Any]:
        prev_cs = list(server_keys_map[cid]); L = len(prev_cs)
        positions = sorted(random.sample(range(L), max(1, int(round(L * flip_fraction)))))
        new_cs = list(prev_cs)
        for p in positions:
            new_cs[p] ^= 1
        server_keys_map[cid] = new_cs
        msg = {"cid": cid, "round": rnd, "positions": positions}
        body = json.dumps(msg, sort_keys=True).encode()
        mac = hmac.new(_mac_key(prev_cs), body, hashlib.sha256).hexdigest()
        return {"msg": msg, "mac": mac}

    def ti_apply_flip_message(cid: int, rnd: int, packet: Dict[str, Any]) -> None:
        prev_ti = list(client_bits_map[cid])
        body = json.dumps(packet["msg"], sort_keys=True).encode()
        expected = hmac.new(_mac_key(prev_ti), body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, packet["mac"]):
            STATS["ad_failures"] += 1
            raise RuntimeError(f"flip message rejected, client {client_label(cid)}")
        if packet["msg"]["cid"] != cid or packet["msg"]["round"] != rnd:
            STATS["ad_failures"] += 1
            raise RuntimeError(f"stale flip message, client {client_label(cid)}")
        for p in packet["msg"]["positions"]:
            prev_ti[p] ^= 1
        client_bits_map[cid] = prev_ti

    def install_key(cid: int, bits: List[int]) -> None:
        client_bits_map[cid] = list(bits)
        server_keys_map[cid] = list(bits)
        client_fernets[cid] = Fernet(derive_fernet_key_from_bits(bits))

    for cid in range(len(clients_data)):
        install_key(cid, quantum_key_establish_for_client(cid) if mode == 'quantum' else classical_key_establish_for_client(cid))

    class ClientLocal:
        def __init__(self, cid, Xloc, yloc, fernet):
            self.id, self.X, self.y, self.fernet = cid, Xloc, yloc, fernet

        def local_grad(self, w):
            return loss_and_grad(w, self.X, self.y)

        def encrypt_arr(self, arr, j: int, direction: str):
            return encrypt_ad(self.fernet, arr, self.id, j, direction)

        def decrypt_arr(self, tok, j: int, direction: str):
            return decrypt_ad(self.fernet, tok, self.id, j, direction)

    clients = [ClientLocal(cid, clients_data[cid][0], clients_data[cid][1], client_fernets[cid]) for cid in range(len(clients_data))]
    server_fernets = dict(client_fernets)
    rounds, tr_l, te_l, te_a, tags = [], [], [], [], []
    ad_failures_before = STATS["ad_failures"]
    for rnd in range(1, fl_rounds + 1):
        if mode == 'classical':
            tag = "Classical key"
            for cid in range(len(clients_data)):
                install_key(cid, classical_key_establish_for_client(cid))
                clients[cid].fernet = client_fernets[cid]
                server_fernets[cid] = client_fernets[cid]
        else:
            if rnd == 1:
                tag = "GHZ-based key"
            elif (rnd - 1) % key_update_ts == 0:
                tag = "GHZ-based key"
                for cid in range(len(clients_data)):
                    install_key(cid, quantum_key_establish_for_client(cid))
                    clients[cid].fernet = client_fernets[cid]
                    server_fernets[cid] = client_fernets[cid]
            else:
                tag = "Bit-flip"
                for cid in range(len(clients_data)):
                    packet = cs_make_flip_message(cid, rnd)
                    ti_apply_flip_message(cid, rnd, packet)
                    client_fernets[cid] = Fernet(derive_fernet_key_from_bits(server_keys_map[cid]))
                    clients[cid].fernet = client_fernets[cid]
                    server_fernets[cid] = client_fernets[cid]
        tags.append(tag)
        encrypted, total_n = {}, 0
        for c in clients:
            _, gsum, ns = c.local_grad(server_w)
            total_n += ns
            encrypted[c.id] = c.encrypt_arr(gsum, rnd, "up")
        agg = sum((decrypt_ad(server_fernets[cid], tok, cid, rnd, "up") for cid, tok in encrypted.items()), start=np.zeros(server_w.size))
        avg_grad = agg / float(total_n) + (weight_decay * server_w if weight_decay > 0 else 0)
        adam_t += 1
        m_t = adam_beta1 * m_t + (1 - adam_beta1) * avg_grad
        v_t = adam_beta2 * v_t + (1 - adam_beta2) * (avg_grad ** 2)
        server_w -= lr * ((m_t / (1 - adam_beta1 ** adam_t)) / (np.sqrt(v_t / (1 - adam_beta2 ** adam_t)) + adam_eps))
        for c in clients:
            token = encrypt_ad(server_fernets[c.id], server_w, c.id, rnd, "down")
            assert np.array_equal(c.decrypt_arr(token, rnd, "down"), server_w), \
                f"key mismatch, client {client_label(c.id)}"
        train_loss, _, _ = loss_and_grad(server_w, X_train_all, y_train_all)
        p_test = predict(server_w, X_test); eps = 1e-9
        test_loss = -np.mean(y_test * np.log(p_test + eps) + (1 - y_test) * np.log(1 - p_test + eps))
        test_acc = float(np.mean((p_test >= 0.5).astype(int) == y_test))
        rounds.append(rnd); tr_l.append(train_loss); te_l.append(test_loss); te_a.append(test_acc)
    return {'rounds': rounds, 'tags': tags, 'train_losses': tr_l, 'test_losses': te_l, 'test_accs': te_a, 'ad_failures': STATS["ad_failures"] - ad_failures_before}


def print_table4(hq, hc) -> None:
    rows = [[r, hq['tags'][k], hc['tags'][k], f"{hq['train_losses'][k]:.4f}", f"{hq['test_losses'][k]:.4f}", f"{hq['test_accs'][k]:.4f}"] for k, r in enumerate(hq['rounds'])]
    print_table("Table 4. Per-round key schedule and FL metrics for both setups for seed 2025.",
                ["Round", "Quantum", "Classical", "Training loss", "Test loss", "Test accuracy"], rows)


# ---------------- Experiment 1: Figure 4 + Table 4 ----------------
def compare_quantum_vs_classical(n_clients=5, n_features=12, fl_rounds=9, lr=0.1, random_seed=2025, ghz_d=GHZ_D, client_private_key_len=64, abort_threshold=EPS_TH, p_noise=0.02, key_update_ts=3, attack_model='none', p_attack=0.0, max_retries=3, fig1_save_path=FIG1_PATH, model='logistic', hidden_units=32, partition='ordered'):
    X, y = make_classification(n_samples=1500, n_features=n_features, n_informative=9, n_redundant=0, n_clusters_per_class=1, class_sep=1.5, random_state=random_seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=random_seed)
    sc = StandardScaler().fit(X_tr)
    X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
    common = dict(n_clients=n_clients, fl_rounds=fl_rounds, lr=lr, random_seed=random_seed, ghz_d=ghz_d, client_private_key_len=client_private_key_len, abort_threshold=abort_threshold, p_noise=p_noise, key_update_ts=key_update_ts, max_retries=max_retries, model=model, hidden_units=hidden_units, partition=partition)
    hq = run_fedfl_one_mode('quantum', X_tr, y_tr, X_te, y_te, attack_model=attack_model, p_attack=p_attack, **common)
    hc = run_fedfl_one_mode('classical', X_tr, y_tr, X_te, y_te, attack_model='none', p_attack=0.0, **common)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(hq['rounds'], hq['train_losses'], color='#1f77b4', lw=2, label='quantum training loss')
    plt.plot(hq['rounds'], hq['test_losses'], color='#4c8cff', lw=2, label='quantum test loss')
    plt.plot(hc['rounds'], hc['train_losses'], '--', color='#d62728', lw=2, label='classical training loss')
    plt.plot(hc['rounds'], hc['test_losses'], '--', color='#ff6b6b', lw=2, label='classical test loss')
    plt.xlabel('round'); plt.ylabel('loss'); plt.title('Loss: quantum vs classical')
    plt.legend(); plt.grid(True, alpha=0.6, lw=0.5)
    plt.subplot(1, 2, 2)
    plt.plot(hq['rounds'], hq['test_accs'], color='#1f77b4', lw=2, label='quantum test accuracy')
    plt.plot(hc['rounds'], hc['test_accs'], '--', color='#d62728', lw=2, label='classical test accuracy')
    plt.xlabel('round'); plt.ylabel('accuracy'); plt.ylim(0, 1.0)
    plt.title('Test Accuracy: quantum vs classical'); plt.legend()
    plt.grid(True, alpha=0.6, lw=0.5)
    plt.tight_layout(); plt.savefig(fig1_save_path, dpi=300); plt.close()
    return hq, hc


# ---------------- Experiment 3: Table 6 + Table 9 ----------------
def run_configuration(dataset, n_clients, model, fl_rounds=9, lr=0.1, seed=2025, hidden_units=32, partition='ordered', alpha=0.1, max_retries=8):
    X, y = load_dataset(dataset, total_samples=1500, seed=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    sc = StandardScaler().fit(X_tr)
    X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
    common = dict(n_clients=n_clients, fl_rounds=fl_rounds, lr=lr, random_seed=seed, p_noise=0.02, model=model, hidden_units=hidden_units, partition=partition, dirichlet_alpha=alpha, max_retries=max_retries)
    hq = run_fedfl_one_mode('quantum', X_tr, y_tr, X_te, y_te, **common)
    hc = run_fedfl_one_mode('classical', X_tr, y_tr, X_te, y_te, **common)
    dev = max(max(abs(a - b) for a, b in zip(hq['train_losses'], hc['train_losses'])),
              max(abs(a - b) for a, b in zip(hq['test_losses'], hc['test_losses'])),
              max(abs(a - b) for a, b in zip(hq['test_accs'], hc['test_accs'])))
    return {'dataset': dataset, 'clients': n_clients, 'model': model, 'loss': hq['test_losses'][-1], 'acc': hq['test_accs'][-1], 'dev': dev}


def sweep_configurations(datasets=('synthetic', 'breast_cancer', 'digits2'), client_counts=(5, 10, 20, 50), models=('logistic', 'mlp'), fl_rounds=9, lr=0.1, seed=2025, hidden_units=32, progress=True):
    results = {}
    for ds in datasets:
        for mdl in models:
            for n in client_counts:
                r = run_configuration(ds, n, mdl, fl_rounds=fl_rounds, lr=lr, seed=seed, hidden_units=hidden_units)
                results[(ds, mdl, n)] = r
                if progress:
                    print(f" {ds:>13s} clients={n:>2d} {MODEL_LABEL[mdl]:>22s} "
                          f"loss={r['loss']:.4f} acc={r['acc']:.4f} max|diff|={r['dev']:.1e}")
    headers = (["Dataset", "Model"] + [f"{n} clients" for n in client_counts] + ["Max |diff|"])
    rows = []
    for ds in datasets:
        for mdl in models:
            cells = [ds, MODEL_LABEL[mdl]]
            for n in client_counts:
                r = results[(ds, mdl, n)]
                cells.append(f"{r['loss']:.4f} / {r['acc']:.4f}")
            dev = max(results[(ds, mdl, n)]['dev'] for n in client_counts)
            cells.append(f"{dev:.1e}")
            rows.append(cells)
    print_table("Table 6. Test loss and test accuracy of the extended configurations for seed 2025. "
                "Each cell under a client count gives test loss / test accuracy. "
                "Max |diff| is the largest difference between the two setups.",
                headers, rows)
    return rows


def cost_table(N=GHZ_N, d=GHZ_D, UP=3, key_len=64, clients=(5, 10, 20, 50)):
    q_client = (3 * N + 4 * d) / UP
    rows = [[n, f"{n * q_client:.1f}", f"{n * key_len:.0f}"] for n in clients]
    print(f"\nPer client per round: quantum {q_client:.2f} particles "
          f"(N={N}, d={d}, UP={UP}), classical {key_len} bits.")
    print_table("Table 9. Cost per round of the two setups (console output for Section 4.2.3).",
                ["Clients", "Quantum particles per round", "Classical bits per round"], rows)
    return rows


# ---------------- Experiment 4: seeds, partitions, 30 rounds ----------------
def seed_sweep(seeds=(2025, 1, 7, 42, 123), n_clients=5, rounds=9, partition='ordered'):
    """Five seeds; the two setups must agree at every round of every seed."""
    rows = []
    for s in seeds:
        r = run_configuration('synthetic', n_clients, 'logistic', fl_rounds=rounds, seed=s, partition=partition)
        rows.append([s, f"{r['loss']:.4f}", f"{r['acc']:.4f}", f"{r['dev']:.1e}"])
        print(f" seed={s:>5d} loss={r['loss']:.4f} acc={r['acc']:.4f} "
              f"max|diff|={r['dev']:.1e}")
    print_table("Table 7. Final test loss and test accuracy of both setups across five seeds, "
                "with logistic regression and five clients. The two setups agree to numerical "
                "precision at every seed, so one value is reported for both.",
                ["Seed", "Test loss", "Test accuracy", "Max |diff|"], rows)
    return rows


def partition_sweep(partitions=('ordered', 'dirichlet', 'sorted'), models=('logistic', 'mlp'), n_clients=5, rounds=9, seed=2025):
    rows = []
    for mdl in models:
        for part in partitions:
            r = run_configuration('synthetic', n_clients, mdl, fl_rounds=rounds, seed=seed, partition=part)
            rows.append([MODEL_LABEL[mdl], PART_LABEL[part], f"{r['loss']:.4f}", f"{r['acc']:.4f}", f"{r['dev']:.1e}"])
            print(f" {MODEL_LABEL[mdl]:>22s} {PART_LABEL[part]:>16s} "
                  f"loss={r['loss']:.4f} acc={r['acc']:.4f} max|diff|={r['dev']:.1e}")
    print_table("Partitions (Section 4.2.3). Final test loss / accuracy and the largest "
                "difference between the two setups.",
                ["Model", "Partition", "Test loss", "Test accuracy", "Max |diff|"], rows)
    return rows


def long_run(rounds=30, up=3, seed=2025, n_clients=5, partition='ordered'):
    """30 rounds with UP = 3: ten establishments, twenty update rounds."""
    X, y = load_dataset('synthetic', total_samples=1500, seed=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    sc = StandardScaler().fit(X_tr)
    common = dict(n_clients=n_clients, fl_rounds=rounds, lr=0.1, random_seed=seed, p_noise=0.02, ghz_d=GHZ_D, abort_threshold=EPS_TH, max_retries=8, key_update_ts=up, partition=partition)
    hq = run_fedfl_one_mode('quantum', sc.transform(X_tr), y_tr, sc.transform(X_te), y_te, **common)
    hc = run_fedfl_one_mode('classical', sc.transform(X_tr), y_tr, sc.transform(X_te), y_te, **common)
    dev = max(max(abs(a - b) for a, b in zip(hq[k], hc[k])) for k in ('train_losses', 'test_losses', 'test_accs'))
    n_est = sum(1 for t in hq['tags'] if t == 'GHZ-based key')
    print(f" rounds={rounds} UP={up} establishments={n_est} "
          f"loss={hq['test_losses'][-1]:.4f} acc={hq['test_accs'][-1]:.4f} "
          f"max|diff|={dev:.1e}")
    return hq, hc, dev, n_est


# ============================================================
# Sensitivity analysis, Section 4.2.4
# ============================================================
def establishment(d=GHZ_D, abort_threshold=EPS_TH, p_attack=0.5, p_noise=0.02, n_groups=32, attack=True):
    am, pa = ('intercept_resend', p_attack) if attack else ('none', 0.0)

    def chk():
        return check_decoy_channel(make_decoy_entries(n_groups, d), am, pa, p_noise)

    e_out = max(chk(), chk())
    if e_out > abort_threshold:
        return e_out, True
    e_ret = max(chk(), chk())
    e = max(e_out, e_ret)
    return e, e > abort_threshold


def decoy_sweep(attempts=100, seed=2025, **kw):
    random.seed(seed); np.random.seed(seed)
    es, ab = [], 0
    for _ in range(attempts):
        e, a = establishment(**kw); es.append(e); ab += a
    return sum(es) / len(es), ab / attempts


def agreement(up=3, seed=2025, max_retries=8, fl_rounds=9):
    """Largest difference between the two setups over fl_rounds (clean channel)."""
    X, y = make_classification(n_samples=1500, n_features=12, n_informative=9, n_redundant=0, n_clusters_per_class=1, class_sep=1.5, random_state=2025)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=2025)
    sc = StandardScaler().fit(X_tr)
    common = dict(n_clients=5, fl_rounds=fl_rounds, lr=0.1, random_seed=seed, p_noise=0.02, ghz_d=GHZ_D, abort_threshold=EPS_TH, max_retries=max_retries)
    try:
        hq = run_fedfl_one_mode('quantum', sc.transform(X_tr), y_tr, sc.transform(X_te), y_te, key_update_ts=up, **common)
    except RuntimeError as e:
        return None, str(e)
    hc = run_fedfl_one_mode('classical', sc.transform(X_tr), y_tr, sc.transform(X_te), y_te, **common)
    return max(max(abs(a - b) for a, b in zip(hq[k], hc[k])) for k in ('train_losses', 'test_losses', 'test_accs')), None


def fl_abort(up=3, repeats=3, seed=2025, fl_rounds=9):
    n = 0
    for i in range(repeats):
        X, y = make_classification(n_samples=1500, n_features=12, n_informative=9, n_redundant=0, n_clusters_per_class=1, class_sep=1.5, random_state=2025)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=2025)
        sc = StandardScaler().fit(X_tr)
        try:
            run_fedfl_one_mode('quantum', sc.transform(X_tr), y_tr, sc.transform(X_te), y_te, n_clients=5, fl_rounds=fl_rounds, lr=0.1, random_seed=seed + i, p_noise=0.02, ghz_d=GHZ_D, abort_threshold=EPS_TH, key_update_ts=up, max_retries=8, attack_model='intercept_resend', p_attack=0.5)
        except RuntimeError:
            n += 1
    return n / repeats


# ============================================================
# Table 8 : sensitivity, Section 4.2.4
# ============================================================
SENS_PATH = "table_x_results.json"
LABEL = "Table 8"

LEVELS = {
    'd': (4, 8, 16, 32),
    'eps': (0.05, 0.10, 0.15, 0.20, 0.40, 0.45, 0.50),
    'up': (1, 3, 5),
    'attack': (0.05, 0.10, 0.15, 0.25, 0.50, 1.00),
    'noise': (0.00, 0.02, 0.03, 0.05, 0.08, 0.10),
}


def _load_sens():
    return json.load(open(SENS_PATH)) if os.path.exists(SENS_PATH) else {}


def _save_sens(r):
    with open(SENS_PATH, "w") as f:
        json.dump(r, f, indent=1)


def run_section(key, fl_rounds=9):
    r = _load_sens()
    if key == 'd':
        rows = []
        for d in LEVELS['d']:
            _, a = decoy_sweep(d=d, attack=True)
            _, f = decoy_sweep(d=d, attack=False)
            rows.append([d, round(a, 2), round(f, 2)])
            print(f" d={d:>2d} detect={a:.2f} false-abort={f:.2f} run-abort(8)={f ** 8:.1e}")
        r['d'] = rows
    elif key == 'eps':
        rows = []
        for eps in LEVELS['eps']:
            _, a = decoy_sweep(abort_threshold=eps)
            _, f = decoy_sweep(abort_threshold=eps, attack=False)
            rows.append([eps, round(a, 2), round(f, 2)])
            print(f" eps={eps:.2f} detect={a:.2f} false-abort={f:.2f} run-abort(8)={f ** 8:.1e}")
        r['eps'] = rows
    elif key == 'up':
        rows = []
        for up in LEVELS['up']:
            n_est = 1 + (fl_rounds - 1) // up
            per_round = (3 * GHZ_N + 4 * GHZ_D) * n_est / fl_rounds
            dev, err = agreement(up, fl_rounds=fl_rounds)
            ra = fl_abort(up, fl_rounds=fl_rounds)
            rows.append([up, n_est, round(per_round, 1), None if dev is None else float(f"{dev:.1e}"), round(ra, 2)])
            print(f" UP={up} establishments={n_est} particles/client/round={per_round:.1f} "
                  f"window={up} max|diff|={'abort: ' + str(err) if dev is None else format(dev, '.1e')} "
                  f"run-abort={ra:.2f}")
        r['up'] = rows
    elif key == 'attack':
        rows = []
        for pa in LEVELS['attack']:
            _, a = decoy_sweep(p_attack=pa)
            rows.append([pa, round(a, 2), round(1 - (1 - a) ** 3, 2)])
            print(f" p_attack={pa:.2f} detect={a:.2f} run-detect(3 est.)={1 - (1 - a) ** 3:.2f}")
        r['attack'] = rows
    elif key == 'noise':
        rows = []
        for pn in LEVELS['noise']:
            _, f = decoy_sweep(p_noise=pn, attack=False)
            rows.append([pn, round(f, 2), f"{f ** 8:.1e}"])
            print(f" p_noise={pn:.2f} false-abort={f:.2f} run-abort(8)={f ** 8:.1e}")
        r['noise'] = rows
    _save_sens(r)
    return r


def _block(title: str, note: str, rows) -> None:
    n = max(len(v) for _, v in rows)
    widths = [max(len(str(v[j])) for _, v in rows if j < len(v)) for j in range(n)]
    print(f"\n{title}")
    for label, vals in rows:
        print(f" {label:<15}" + " ".join(f"{str(vals[j]):>{widths[j]}}" for j in range(len(vals))))
    if note:
        print(f" {'note':<15}{note}")


def show_table8() -> None:
    r = _load_sens()
    print(f"\n=== {LABEL} ===")
    print("100 attempts per point. Defaults: d = 16, eps_th = 0.15, "
          "p_attack = 0.5, p_noise = 0.02.")
    if 'd' in r:
        _block("d decoy photons per sequence", "detection is not binding; the false abort falls with d", [("value", [x[0] for x in r['d']]), ("detection", [f"{x[1]:.2f}" for x in r['d']]), ("false abort", [f"{x[2]:.2f}" for x in r['d']]), ("run-level", [f"{x[2] ** 8:.1e}" for x in r['d']])])
    if 'eps' in r:
        _block("eps_th decoy error threshold", "0.15 is adopted; the usable band is 0.10 to 0.40", [("value", [x[0] for x in r['eps']]), ("detection", [f"{x[1]:.2f}" for x in r['eps']]), ("false abort", [f"{x[2]:.2f}" for x in r['eps']]), ("run-level", [f"{x[2] ** 8:.1e}" for x in r['eps']])])
    if 'up' in r:
        _block("UP update period", "cost against exposure", [("value", [x[0] for x in r['up']]), ("establishments", [x[1] for x in r['up']]), ("particles/round", [x[2] for x in r['up']]), ("max |diff|", [x[3] for x in r['up']]), ("run abort", [f"{x[4]:.2f}" for x in r['up']])])
    if 'attack' in r:
        _block("p_attack attack strength", "below 0.13 detection rests on sampling", [("value", [x[0] for x in r['attack']]), ("detection", [f"{x[1]:.2f}" for x in r['attack']]), ("per run", [f"{x[2]:.2f}" for x in r['attack']])])
    if 'noise' in r:
        _block("p_noise channel noise", "eight retries keep the run-level rate negligible up to 10% noise", [("value", [x[0] for x in r['noise']]), ("false abort", [f"{x[1]:.2f}" for x in r['noise']]), ("run-level", [x[2] for x in r['noise']])])
    missing = [k for k in LEVELS if len(r.get(k, [])) != len(LEVELS[k])]
    if missing:
        print(f"\n[not complete] " + ", ".join(missing))


def table_8(section='all', fl_rounds=9):
    print(f"\n[sensitivity] {LABEL} ({section})")
    if section == 'show':
        show_table8(); return
    for s in (('d', 'eps', 'up', 'attack', 'noise') if section == 'all' else (section,)):
        print(f"-- {s} --"); run_section(s, fl_rounds=fl_rounds)
    show_table8()


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    self_test_eight_ghz_states(shots=200)
    _a = np.arange(6, dtype=float).reshape(2, 3)
    assert np.array_equal(deserialize_array(serialize_array(_a)), _a)
    print(f"[main] eps_th = {EPS_TH}, tolerance = {int(EPS_TH * GHZ_D)} "
          f"wrong decoys per sequence of {GHZ_D}")

    # ---- Experiment 1: main configuration -> Figure 4, Table 4 ----
    print("\n[experiment 1] main configuration: 5 clients, 9 rounds, logistic regression")
    hq, hc = compare_quantum_vs_classical(
        n_clients=5, n_features=12, fl_rounds=9, lr=0.1, random_seed=2025, ghz_d=GHZ_D,
        client_private_key_len=64, abort_threshold=EPS_TH, p_noise=0.02, key_update_ts=3,
        attack_model='none', p_attack=0.0, max_retries=8)
    print_table4(hq, hc)
    print(f"[figure 4] saved to {FIG1_PATH}")
    print(f"[protected channel] rejected tokens: "
          f"{hq.get('ad_failures', 0)} (quantum), {hc.get('ad_failures', 0)} (classical)")

    # ---- Figure 5: intercept-resend detection ----
    print()
    make_attack_detection_figure(n_groups=GHZ_N, d=GHZ_D, abort_threshold=EPS_TH, p_attack=0.5, p_noise=0.02, attempts=5, seed=2025)

    # ---- Experiment 2: abort check (one line) ----
    X2, y2 = make_classification(n_samples=1500, n_features=12, n_informative=9, n_redundant=0, n_clusters_per_class=1, class_sep=1.5, random_state=2025)
    X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2, y2, test_size=0.2, random_state=2025)
    sc2 = StandardScaler().fit(X2_tr)
    try:
        run_fedfl_one_mode('quantum', sc2.transform(X2_tr), y2_tr, sc2.transform(X2_te), y2_te, n_clients=5, fl_rounds=3, lr=0.1, random_seed=2025, ghz_d=GHZ_D, client_private_key_len=64, abort_threshold=EPS_TH, p_noise=0.02, key_update_ts=3, attack_model='intercept_resend', p_attack=0.5, max_retries=5)
    except RuntimeError as e:
        print(f"\n[experiment 2] abort check, Section 4.1: {e}")

    # ---- Experiment 3: Table 6 (24 configurations) + Table 9 ----
    print("\n[experiment 3] three datasets, 5/10/20/50 clients, "
          "logistic regression + two-layer perceptron (24 configurations)")
    sweep_configurations(fl_rounds=9)
    cost_table()

    # ---- Experiment 4: seeds, partitions, 30 rounds (Section 4.2.3) ----
    print("\n[experiment 4] five seeds")
    seed_sweep(seeds=(2025, 1, 7, 42, 123), n_clients=5, rounds=9, partition='ordered')
    print("\n[experiment 4] three partitions, both models")
    partition_sweep(partitions=('ordered', 'dirichlet', 'sorted'), models=('logistic', 'mlp'), n_clients=5, rounds=9, seed=2025)
    print("\n[experiment 4] 30 rounds, UP = 3")
    long_run(rounds=30, up=3, seed=2025, n_clients=5, partition='ordered')

    # ---- Sensitivity, Section 4.2.4 -> Table 8 ----
    section = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'all'
    table_8(section, fl_rounds=9)

    # ---- diagnostic for the d = 8 vs d = 16 comparison (Section 4.2.4) ----
    if '--dcheck' in sys.argv:
        print("\n[d check] detection rate at d = 8 and d = 16, eps_th = 0.15")
        for d in (8, 16):
            for pa in LEVELS['attack']:
                _, a = decoy_sweep(d=d, p_attack=pa)
                print(f" d={d:>2d} p_attack={pa:.2f} detect={a:.2f}")
