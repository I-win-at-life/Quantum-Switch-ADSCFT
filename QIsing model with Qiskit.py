"""
Transverse Field Ising Model (TFIM) simulated with Qiskit
=========================================================

Model
-----
    H(h) = -J * sum_i Z_i Z_{i+1}  -  h * sum_i X_i  -  eps * sum_i Z_i

(open boundary conditions, J > 0 ferromagnetic coupling)

The tiny longitudinal field `eps << J` explicitly breaks the Z2 symmetry.
Without it, the exact finite-N ground state for h < J is a cat state
(|0...0> + |1...1>)/sqrt(2) whose <M> vanishes identically, and the
spontaneous magnetisation could not be read off from <Z> at finite N.

What this script does
---------------------
1. Builds the TFIM Hamiltonian as a Qiskit `SparsePauliOp`.
2. Computes the ground state exactly (NumPy diagonalisation) -> reference.
3. Finds the ground state with a Qiskit VQE (hardware-efficient RY/CX ansatz
   optimised via the `StatevectorEstimator` primitive + COBYLA).
4. Plots the longitudinal magnetisation |<M>| = |(1/N) sum_i <Z_i>|
   against the transverse field strength h for both methods -> validation plot.

Expected physics
----------------
For h << J the ground state is ferromagnetic (|<M>| ~ 1); for h >> J it is
paramagnetic (|<M>| ~ 0). The crossover is near the quantum critical point
h_c = J (a sharp transition only in the thermodynamic limit; for N = 6 it
appears as a smooth crossover).

Run
---
    uv run "QIsing model with Qiskit.py"

Output
------
    tfim_magnetisation_validation.png
"""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless-safe backend; plot is saved to file
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.primitives import StatevectorEstimator

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
N_SITES = 6                            # number of spins == number of qubits
J_COUPLING = 1.0                       # ferromagnetic coupling
EPS_LONGITUDINAL = 0.02                # tiny longitudinal field (Z2 breaking)
H_VALUES = np.linspace(0.0, 3.0, 21)   # transverse field sweep
VQE_MAXITER = 3000
SEED = 42

rng = np.random.default_rng(SEED)


# ======================================================================
# 1. Hamiltonian:  H = -J * sum Z_i Z_{i+1}  -  h * sum X_i
# ======================================================================
def build_tfim_hamiltonian(n_sites: int, j: float, h: float,
                           eps: float = 0.0) -> SparsePauliOp:
    """TFIM Hamiltonian on `n_sites` qubits (open chain) as a SparsePauliOp:

        H = -J * sum_i Z_i Z_{i+1}  -  h * sum_i X_i  -  eps * sum_i Z_i
    """
    terms = []

    # Nearest-neighbour ZZ couplings (open boundary conditions)
    for i in range(n_sites - 1):
        label = ["I"] * n_sites
        label[i], label[i + 1] = "Z", "Z"
        # Qiskit labels are little-endian: leftmost char is the highest qubit.
        terms.append(("".join(reversed(label)), -j))

    # Transverse field on every site
    for i in range(n_sites):
        label = ["I"] * n_sites
        label[i] = "X"
        terms.append(("".join(reversed(label)), -h))

    # Tiny longitudinal field: selects a unique symmetry-broken ground state
    if eps:
        for i in range(n_sites):
            label = ["I"] * n_sites
            label[i] = "Z"
            terms.append(("".join(reversed(label)), -eps))

    return SparsePauliOp.from_list(terms)


def magnetisation_operator(n_sites: int) -> SparsePauliOp:
    """Normalised longitudinal magnetisation  M = (1/N) * sum_i Z_i."""
    terms = []
    for i in range(n_sites):
        label = ["I"] * n_sites
        label[i] = "Z"
        terms.append(("".join(reversed(label)), 1.0 / n_sites))
    return SparsePauliOp.from_list(terms)


# ======================================================================
# 2. Exact diagonalisation reference (NumPy)
# ======================================================================
def exact_magnetisation(hamiltonian: SparsePauliOp,
                        magnetisation: SparsePauliOp) -> float:
    """Ground-state |<M>| from exact diagonalisation."""
    evals, evecs = np.linalg.eigh(hamiltonian.to_matrix())
    psi0 = evecs[:, 0]
    m = np.real(psi0.conj() @ (magnetisation.to_matrix() @ psi0))
    return abs(float(m))


def exact_energy(hamiltonian: SparsePauliOp) -> float:
    """Exact ground-state energy."""
    return float(np.linalg.eigvalsh(hamiltonian.to_matrix())[0])


# ======================================================================
# 3. Qiskit VQE (hardware-efficient ansatz + StatevectorEstimator)
# ======================================================================
def make_ansatz(n_sites: int, reps: int = 4) -> QuantumCircuit:
    """Hardware-efficient real-amplitude ansatz:
    `reps` blocks of [RY layer -> linear CX entanglers], plus a final RY layer."""
    params = ParameterVector("theta", (reps + 1) * n_sites)
    qc = QuantumCircuit(n_sites)

    idx = 0
    for layer in range(reps):
        for q in range(n_sites):
            qc.ry(params[idx], q)
            idx += 1
        for q in range(n_sites - 1):
            qc.cx(q, q + 1)
    # final rotation layer
    for q in range(n_sites):
        qc.ry(params[idx], q)
        idx += 1

    return qc


def vqe_solve(hamiltonian: SparsePauliOp, ansatz: QuantumCircuit,
              x0: np.ndarray | None = None,
              maxiter: int = VQE_MAXITER):
    """Minimise <H> over the ansatz parameters. Returns (energy, params).

    The optimisation loop evaluates <psi|H|psi> with an exact, noiseless
    `Statevector` (fast).  For shot-based or hardware runs, swap in a
    backend Estimator primitive instead.
    """
    def energy(params: np.ndarray) -> float:
        bound = ansatz.assign_parameters(params)
        value = Statevector(bound).expectation_value(hamiltonian)
        return float(np.real(value))

    if x0 is None:
        x0 = np.random.default_rng(SEED).uniform(-0.1, 0.1,
                                                 ansatz.num_parameters)
    opt = minimize(energy, x0, method="COBYLA",
                   options={"maxiter": maxiter, "rhobeg": 0.5, "tol": 1e-6})
    return energy(opt.x), opt.x


def vqe_magnetisation(ansatz: QuantumCircuit, params: np.ndarray,
                      magnetisation: SparsePauliOp) -> float:
    """|<M>| evaluated on the VQE-optimised state."""
    estimator = StatevectorEstimator()
    bound = ansatz.assign_parameters(params)
    result = estimator.run([(bound, magnetisation)]).result()
    return abs(float(np.real(result[0].data.evs)))


# ======================================================================
# 4. Field sweep + validation plot
# ======================================================================
def main() -> None:
    print(f"TFIM validation: N = {N_SITES} spins, J = {J_COUPLING}")
    print(f"Sweeping transverse field h over {len(H_VALUES)} points...\n")

    mag_op = magnetisation_operator(N_SITES)
    ansatz = make_ansatz(N_SITES, reps=4)

    h_list, m_exact_list, m_vqe_list = [], [], []
    e_exact_list, e_vqe_list = [], []

    x_prev = None  # warm start: previous optimum seeds the next VQE run

    for idx, h in enumerate(H_VALUES):
        hamiltonian = build_tfim_hamiltonian(N_SITES, J_COUPLING, h,
                                             EPS_LONGITUDINAL)

        # --- exact reference ---
        e_ex = exact_energy(hamiltonian)
        m_ex = exact_magnetisation(hamiltonian, mag_op)

        # --- Qiskit VQE (warm-started from the previous field point) ---
        e_vq, params = vqe_solve(hamiltonian, ansatz, x0=x_prev)
        x_prev = params
        m_vq = vqe_magnetisation(ansatz, params, mag_op)

        h_list.append(h)
        e_exact_list.append(e_ex)
        e_vqe_list.append(e_vq)
        m_exact_list.append(m_ex)
        m_vqe_list.append(m_vq)

        print(f"[{idx + 1:2d}/{len(H_VALUES)}] h = {h:4.2f} | "
              f"E_exact = {e_ex:9.5f} | E_VQE = {e_vq:9.5f} | "
              f"|M|_exact = {m_ex:6.4f} | |M|_VQE = {m_vq:6.4f}",
              flush=True)

    # ------------------------------------------------------------------
    # Validation plot
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Panel 1: magnetisation vs field strength (the requested validation plot)
    ax1.plot(h_list, m_exact_list, "o-", color="tab:blue", lw=2, ms=5,
             label="Exact diagonalisation")
    ax1.plot(h_list, m_vqe_list, "s--", color="tab:red", lw=1.5, ms=5,
             label="Qiskit VQE")
    ax1.axvline(J_COUPLING, color="gray", ls=":", lw=1.5,
                label=r"critical point $h_c = J$")
    ax1.set_xlabel(r"transverse field strength $h$", fontsize=12)
    ax1.set_ylabel(r"$|\langle M\rangle| = \left|\frac{1}{N}\sum_i \langle Z_i\rangle\right|$",
                   fontsize=12)
    ax1.set_title(f"TFIM magnetisation vs field (N = {N_SITES})", fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)

    # Panel 2: ground-state energy sanity check
    ax2.plot(h_list, e_exact_list, "o-", color="tab:blue", lw=2, ms=5,
             label="Exact diagonalisation")
    ax2.plot(h_list, e_vqe_list, "s--", color="tab:red", lw=1.5, ms=5,
             label="Qiskit VQE")
    ax2.set_xlabel(r"transverse field strength $h$", fontsize=12)
    ax2.set_ylabel(r"ground-state energy $E_0$", fontsize=12)
    ax2.set_title("Ground-state energy (sanity check)", fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_path = "tfim_magnetisation_validation.png"
    plt.savefig(out_path, dpi=200)
    print(f"\nValidation plot saved to: {out_path}")

    # ------------------------------------------------------------------
    # Quantitative validation summary
    # ------------------------------------------------------------------
    e_err = np.abs(np.array(e_vqe_list) - np.array(e_exact_list))
    m_err = np.abs(np.array(m_vqe_list) - np.array(m_exact_list))
    print("\n--- Validation summary ---")
    print(f"max |E_VQE - E_exact|  = {e_err.max():.6f}")
    print(f"max |M_VQE - M_exact|  = {m_err.max():.6f}")
    print(f"mean |M_VQE - M_exact| = {m_err.mean():.6f}")


if __name__ == "__main__":
    main()