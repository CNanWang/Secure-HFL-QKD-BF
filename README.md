Code and simulation results for "Securing Horizontal Federated Learning via Quantum Key Distribution and Bit-Flip Key Updates"

The script simulates GHZ-state-based QKD with bit-flip key updates for HFL: five clients and one server train a logistic regression model, and the quantum setup is compared with a classical baseline.

Python >= 3.9, pip install numpy scikit-learn matplotlib qiskit qiskit-aer cryptography

python Securing-HFL-QKD-BF.py

One run includes a GHZ self-test, the quantum vs classical FL experiment (9 rounds, Figure 4), the decoy-photon detection test (Figure 5), and an intercept-resend abort demo
