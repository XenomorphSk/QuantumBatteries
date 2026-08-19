"""
QUANTUM BATTERIES -- Scrambling Charger Experiment
=====================================================
Pergunta: um carregador de "scrambling rapido" (acoplamento global,
tipo SYK -- todos os qubits interagindo entre si) carrega o [[5,1,3]]
mais rapido que um carregador local (vizinho mais proximo)? E se sim,
esse ganho de velocidade custa alguma coisa em termos de:
  (a) o quanto o estado carregado realmente cai dentro do codeword |1_L>
      (ou "vaza" para fora do subespaco do codigo)?
  (b) o quanto de ergotropia sobrevive ao mesmo ruido de sempre, depois
      de carregar por cada metodo?

Isso testa diretamente a tensao "velocidade vs protecao" entre dois
campos que normalmente nao se falam: SYK/fast-scrambling batteries
(Rossini et al. 2020) e holographic QEC (Pastawski et al. 2015).
"""

import numpy as np
from scipy.linalg import expm
from scipy.stats import unitary_group

rng = np.random.default_rng(4242)

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = {'I': I2, 'X': X, 'Y': Y, 'Z': Z}

def pauli_string_op(s):
    op = PAULIS[s[0]]
    for c in s[1:]:
        op = np.kron(op, PAULIS[c])
    return op

def embed_1q(op, pos, n=5):
    full = np.array([[1]], dtype=complex)
    for i in range(n):
        full = np.kron(full, op if i == pos else I2)
    return full

def embed_2q(op_a, op_b, i, j, n=5):
    """op_a at qubit i, op_b at qubit j, identity elsewhere."""
    ops = [I2] * n
    ops[i] = op_a
    ops[j] = op_b
    full = np.array([[1]], dtype=complex)
    for o in ops:
        full = np.kron(full, o)
    return full

# ----------------------------------------------------------------------
# [[5,1,3]] codewords (same construction as before)
# ----------------------------------------------------------------------

STABILIZERS = ['XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ']
STAB_OPS = [pauli_string_op(s) for s in STABILIZERS]
XL = pauli_string_op('XXXXX')
ZL = pauli_string_op('ZZZZZ')

def build_513_codewords():
    dim = 32
    P = np.eye(dim, dtype=complex)
    for S in STAB_OPS:
        P = P @ ((np.eye(dim) + S) / 2)
    seed = np.zeros(dim, dtype=complex)
    seed[0] = 1.0
    zero_L = P @ seed
    zero_L /= np.linalg.norm(zero_L)
    one_L = XL @ zero_L
    one_L /= np.linalg.norm(one_L)
    return zero_L, one_L

zero_L, one_L = build_513_codewords()
PI_CODE = np.outer(zero_L, zero_L.conj()) + np.outer(one_L, one_L.conj())  # code-space projector

E0 = 1.0
H_battery = (np.eye(32) - ZL) / 2 * E0

def ergotropy(rho, H):
    rho = (rho + rho.conj().T) / 2
    H = (H + H.conj().T) / 2
    r_eigs, _ = np.linalg.eigh(rho)
    h_eigs, _ = np.linalg.eigh(H)
    r_sorted = np.sort(r_eigs)[::-1]
    h_sorted = np.sort(h_eigs)
    e_actual = np.trace(H @ rho).real
    e_passive = np.sum(r_sorted * h_sorted)
    return e_actual - e_passive

# ----------------------------------------------------------------------
# Chargers: local (nearest-neighbor) vs scrambling (all-to-all, SYK-like)
# Both normalized to the same operator (spectral) norm for a fair race.
# ----------------------------------------------------------------------

def build_local_charger():
    """Local transverse-field + nearest-neighbor ZZ coupling (transverse-field
    Ising ring). The X_i field is what actually drives population between
    |0_L> and |1_L> -- pure XX+YY+ZZ exchange (tried first) turned out to be
    proportional to SWAP, which commutes exactly with Z_L and therefore
    NEVER charges the battery (caught via [H,H_battery]=0 sanity check
    below; this is why that check is included and should always be run
    before trusting a new charger Hamiltonian)."""
    H = np.zeros((32, 32), dtype=complex)
    h_field = 1.0
    J_coupling = 0.3
    for i in range(5):
        H += h_field * embed_1q(X, i)
    for i in range(5):
        j = (i + 1) % 5
        H += J_coupling * embed_2q(Z, Z, i, j)
    return H

def build_scrambling_charger():
    """Fully random (GUE-like) Hermitian coupling across all 5 qubits --
    idealized maximal-scrambling proxy (no locality structure at all),
    representing the fast-scrambling limit that SYK-type chargers approach."""
    dim = 32
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    H = (A + A.conj().T) / 2
    return H

def normalize_spectral(H, target_norm=1.0):
    norm = np.linalg.norm(H, ord=2)  # spectral norm
    return H * (target_norm / norm)

H_local = normalize_spectral(build_local_charger())
H_scramble = normalize_spectral(build_scrambling_charger())

# sanity check: a charger that commutes with H_battery can NEVER charge
# anything (energy would be exactly conserved) -- verify this isn't the case
comm_local = np.linalg.norm(H_local @ H_battery - H_battery @ H_local)
comm_scr = np.linalg.norm(H_scramble @ H_battery - H_battery @ H_scramble)
print(f"[H_local, H_battery] norm    = {comm_local:.4f}  (must be >0 to charge at all)")
print(f"[H_scramble, H_battery] norm = {comm_scr:.4f}  (must be >0 to charge at all)")
assert comm_local > 1e-6 and comm_scr > 1e-6, "Charger commutes with battery Hamiltonian -- cannot charge!"

print("Chargers built and normalized to equal spectral norm (fair comparison).")

# ----------------------------------------------------------------------
# Time evolution: charge from |0_L> under each charger, track ergotropy(t)
# ----------------------------------------------------------------------

rho0 = np.outer(zero_L, zero_L.conj())
t_grid = np.linspace(0, 20, 401)  # extended + finer to ensure both chargers reach a true peak, not a boundary artifact

def evolve_and_track(H, rho0, t_grid):
    ergs = []
    fidelities_to_1L = []
    code_space_pop = []
    for t in t_grid:
        U = expm(-1j * H * t)
        rho_t = U @ rho0 @ U.conj().T
        ergs.append(ergotropy(rho_t, H_battery))
        fidelities_to_1L.append(np.real(np.vdot(one_L, rho_t @ one_L)))
        code_space_pop.append(np.real(np.trace(PI_CODE @ rho_t)))
    return np.array(ergs), np.array(fidelities_to_1L), np.array(code_space_pop)

print("\nEvoluindo sob carregador LOCAL...")
erg_local, fid_local, code_local = evolve_and_track(H_local, rho0, t_grid)

print("Evoluindo sob carregador SCRAMBLING (all-to-all)...")
erg_scramble, fid_scramble, code_scramble = evolve_and_track(H_scramble, rho0, t_grid)

# ----------------------------------------------------------------------
# Find peak ergotropy and time-to-peak for each
# ----------------------------------------------------------------------

def analyze_charging(ergs, t_grid, label):
    idx_peak = np.argmax(ergs)
    t_peak = t_grid[idx_peak]
    W_peak = ergs[idx_peak]
    threshold = 0.9 * W_peak
    idx_90 = np.argmax(ergs >= threshold)
    t_90 = t_grid[idx_90]
    power_avg = W_peak / t_peak if t_peak > 0 else float('inf')
    boundary_warning = " *** AT GRID BOUNDARY - extend t_grid, peak may not be real ***" if idx_peak == len(t_grid) - 1 else ""
    print(f"\n{label}:")
    print(f"  Peak ergotropy W_peak = {W_peak:.4f} at t = {t_peak:.3f}{boundary_warning}")
    print(f"  Time to reach 90% of peak: t_90 = {t_90:.3f}")
    print(f"  Average charging power (W_peak/t_peak) = {power_avg:.4f}")
    return idx_peak, t_peak, W_peak, t_90

idx_local, t_peak_local, W_peak_local, t90_local = analyze_charging(erg_local, t_grid, "LOCAL charger")
idx_scr, t_peak_scr, W_peak_scr, t90_scr = analyze_charging(erg_scramble, t_grid, "SCRAMBLING charger")

speedup = t90_local / t90_scr if t90_scr > 0 else float('inf')
print(f"\nSpeedup (t90_local / t90_scramble) = {speedup:.2f}\u00d7")

# ----------------------------------------------------------------------
# Leakage check: how much of the peak-ergotropy state actually sits
# inside the [[5,1,3]] code space vs. leaked outside it?
# ----------------------------------------------------------------------

print(f"\nCode-space population at peak-ergotropy time:")
print(f"  LOCAL charger:       {code_local[idx_local]:.6f}  (fidelity to |1_L> = {fid_local[idx_local]:.6f})")
print(f"  SCRAMBLING charger:  {code_scramble[idx_scr]:.6f}  (fidelity to |1_L> = {fid_scramble[idx_scr]:.6f})")

# ----------------------------------------------------------------------
# The real test: charge via each method, THEN apply standard noise,
# compare retained ergotropy against the "ideal" directly-prepared |1_L>
# baseline from the previous QUANTUM BATTERIES experiments.
# ----------------------------------------------------------------------

def depolarizing_kraus_1q(p):
    k0 = np.sqrt(1 - 3 * p / 4) * I2
    k1 = np.sqrt(p / 4) * X
    k2 = np.sqrt(p / 4) * Y
    k3 = np.sqrt(p / 4) * Z
    return [k0, k1, k2, k3]

def apply_depolarizing_all_qubits(rho, n_qubits, p):
    out = rho.copy()
    for q in range(n_qubits):
        Ks = depolarizing_kraus_1q(p)
        new_out = np.zeros_like(out)
        for K in Ks:
            full = embed_1q(K, q)
            new_out += full @ out @ full.conj().T
        out = new_out
    return out

U_local_peak = expm(-1j * H_local * t_peak_local)
rho_local_peak = U_local_peak @ rho0 @ U_local_peak.conj().T

U_scr_peak = expm(-1j * H_scramble * t_peak_scr)
rho_scr_peak = U_scr_peak @ rho0 @ U_scr_peak.conj().T

rho_ideal = np.outer(one_L, one_L.conj())  # directly-prepared codeword (previous experiments)

NOISE_LEVELS = [0.00, 0.05, 0.10, 0.20, 0.30]

print(f"\n{'p':>6} | {'W (ideal |1_L>)':>16} | {'W (local-charged)':>18} | {'W (scramble-charged)':>21}")
print("-" * 72)
for p in NOISE_LEVELS:
    W_ideal = ergotropy(apply_depolarizing_all_qubits(rho_ideal, 5, p), H_battery)
    W_local_after = ergotropy(apply_depolarizing_all_qubits(rho_local_peak, 5, p), H_battery)
    W_scr_after = ergotropy(apply_depolarizing_all_qubits(rho_scr_peak, 5, p), H_battery)
    print(f"{p:>6.2f} | {W_ideal:>16.4f} | {W_local_after:>18.4f} | {W_scr_after:>21.4f}")

print("\n" + "=" * 72)
print("INTERPRETACAO")
print("=" * 72)
print("""
Se a carga via scrambling for MAIS RAPIDA (menor t_90) mas produzir um
estado com MENOR populacao no subespaco do codigo (leakage maior), isso
demonstra uma tensao real: velocidade de carga (vantagem tipo-SYK) compete
com blindagem estrutural do codigo holografico. Se a fidelidade ao
codeword |1_L> for alta para ambos os metodos, a tensao nao se confirma
nesta escala -- resultado tambem reportado com o mesmo peso.
""")
