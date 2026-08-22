import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector, DensityMatrix, Kraus, SuperOp


# Example 1: unitary channels on a single qubit (system qubit S).


def unitary_A(circ, q_system):
    """Apply channel A as a unitary on the system qubit."""
    circ.rx(np.pi / 4, q_system)
    circ.rz(np.pi / 3, q_system)


def unitary_B(circ, q_system):
    """Apply channel B as a unitary on the system qubit."""
    circ.ry(np.pi / 5, q_system)
    circ.rz(-np.pi / 4, q_system)


# Example 2: Kraus channels using Qiskit quantum_info.


def kraus_amplitude_damping(gamma):
    """Return Kraus operators for single-qubit amplitude damping."""
    K0 = np.array([[1, 0],
                   [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)],
                   [0, 0]], dtype=complex)
    return [K0, K1]


def make_kraus_channel(kraus_ops):
    """Return a Qiskit Kraus channel object from a list of Kraus matrices."""
    return Kraus(kraus_ops)


def apply_kraus_channel_to_state(rho_system, kraus_ops):
    """
    Apply a Kraus channel (list of 2x2 matrices) to a single-qubit density matrix.
    """
    rho_out = np.zeros_like(rho_system, dtype=complex)
    for K in kraus_ops:
        rho_out += K @ rho_system @ K.conj().T
    return rho_out


def build_quantum_switch_circuit():
    """
    Build a minimal quantum switch circuit:
    - control qubit C,
    - system qubit S,
    - channels A and B applied in a controlled superposition of orders.
    """
    q = QuantumRegister(2, "q")     # q[0] = control, q[1] = system
    c = ClassicalRegister(2, "c")   # measurement register
    qc = QuantumCircuit(q, c)

    qC = q[0]
    qS = q[1]

    # Prepare control in |+> and system in |+>
    qc.h(qC)
    qc.h(qS)

    # Toy "switch-like" construction: conditional ordering.

    # Branch for control = 0: A then B
    qc.x(qC)
    qc.cx(qC, qS)
    unitary_A(qc, qS)
    qc.cx(qC, qS)
    unitary_B(qc, qS)
    qc.x(qC)

    # Branch for control = 1: B then A
    qc.cx(qC, qS)
    unitary_B(qc, qS)
    qc.cx(qC, qS)
    unitary_A(qc, qS)

    # Add measurements for the counts run.
    qc.measure_all()

    return qc


def run_quantum_switch(shots=2048, backend_method="statevector"):
    """
    Run the quantum switch circuit on AerSimulator and return:
    - the circuit,
    - measurement counts,
    - final statevector or density matrix (when available).
    """
    qc = build_quantum_switch_circuit()

    # First, get measurement counts from a standard shot-based simulation.
    backend_counts = AerSimulator()
    qc_counts_t = transpile(qc, backend_counts)
    result_counts = backend_counts.run(qc_counts_t, shots=shots).result()
    counts = result_counts.get_counts()

    if backend_method == "statevector":
        # Remove final measurements for the statevector snapshot.
        qc_sv = qc.remove_final_measurements(inplace=False)

        backend_sv = AerSimulator(method="statevector")
        # Insert save_statevector so the result contains the statevector entry.
        qc_sv.save_statevector()
        qc_sv_t = transpile(qc_sv, backend_sv)
        result_sv = backend_sv.run(qc_sv_t).result()
        # This now works because of save_statevector.
        state = result_sv.get_statevector()

        return qc, counts, Statevector(state)

    elif backend_method == "density_matrix":
        # Remove final measurements for the density matrix snapshot.
        qc_dm = qc.remove_final_measurements(inplace=False)

        backend_dm = AerSimulator(method="density_matrix")
        # Insert save_density_matrix to get the density matrix in the result data.
        qc_dm.save_density_matrix()
        qc_dm_t = transpile(qc_dm, backend_dm)
        result_dm = backend_dm.run(qc_dm_t).result()
        rho = result_dm.data(0).get("density_matrix", None)

        return qc, counts, DensityMatrix(rho) if rho is not None else None

    else:
        # Generic simulation with counts only.
        backend = AerSimulator()
        qc_t = transpile(qc, backend)
        result = backend.run(qc_t, shots=shots).result()
        counts_generic = result.get_counts()
        return qc, counts_generic, None


# Example usage
qc_switch, counts_switch, state_switch = run_quantum_switch()

print("Quantum switch circuit:")
print(qc_switch)

print("\nMeasurement counts:")
print(counts_switch)

print("\nFinal statevector / state object:")
print(state_switch)