"""
MANYWORLDS-BATTERY v0.1 -- Simulacao
=======================================
Pergunta: um qubit-bateria codificado holograficamente ([[5,1,3]]) retem mais
ERGOTROPIA (trabalho maximo extraivel) sob ruido fisico independente do que
um encoder aleatorio ou um qubit nao-codificado?

Reusa a mesma arquitetura do MANYWORLDS Handshake:
  - Encoder [[5,1,3]] construido via projecao de estabilizadores (exato)
  - Encoders aleatorios via isometria Haar-random (baseline, N_RAND=20)
  - Estado "bare" (nao-codificado, 1 qubit fisico)
  - Ruido depolarizante independente por qubit, mesmos niveis do MANYWORLDS
    original (p = 0.05, 0.10, 0.20, 0.30, 0.50)

Metrica nova: Ergotropia W(rho) = Tr[H*rho] - Tr[H*rho_passive]
  onde rho_passive reordena os autovalores de rho para minimizar energia
  (populacao maior -> autoestado de menor energia de H).

Hamiltoniano da bateria: H = (I - Z_L)/2 * E0  (E0=1)
  |0_L> = estado "descarregado" (passivo, H=0)
  |1_L> = estado "carregado" (H=E0, ergotropia maxima antes do ruido)
"""

import numpy as np
from scipy.stats import unitary_group

rng = np.random.default_rng(2026)

# ----------------------------------------------------------------------
# [[5,1,3]] via projecao de estabilizadores (mesmo metodo do MANYWORLDS)
# ----------------------------------------------------------------------

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = {'I': I2, 'X': X, 'Y': Y, 'Z': Z}

def pauli_string_op(s):
    op = PAULIS[s[0]]
    for c in s[1:]:
        op = np.kron(op, PAULIS[c])
    return op

STABILIZERS = ['XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ']
XL = pauli_string_op('XXXXX')
ZL = pauli_string_op('ZZZZZ')

def build_513_codewords():
    dim = 32
    # projector P = prod_i (I + S_i)/2
    P = np.eye(dim, dtype=complex)
    for s in STABILIZERS:
        S = pauli_string_op(s)
        P = P @ ((np.eye(dim) + S) / 2)
    # seed |00000>
    seed = np.zeros(dim, dtype=complex)
    seed[0] = 1.0
    zero_L = P @ seed
    zero_L = zero_L / np.linalg.norm(zero_L)
    one_L = XL @ zero_L
    one_L = one_L / np.linalg.norm(one_L)
    return zero_L, one_L

zero_L, one_L = build_513_codewords()

# sanity check: verify stabilizers and logical Z eigenvalues
for s in STABILIZERS:
    S = pauli_string_op(s)
    ev0 = np.vdot(zero_L, S @ zero_L).real
    assert abs(ev0 - 1.0) < 1e-9, f"stabilizer {s} check failed: {ev0}"
zl0 = np.vdot(zero_L, ZL @ zero_L).real
zl1 = np.vdot(one_L, ZL @ one_L).real
assert abs(zl0 - 1.0) < 1e-9 and abs(zl1 + 1.0) < 1e-9
print(f"[[5,1,3]] codewords verified: <0_L|Z_L|0_L>={zl0:.6f}, <1_L|Z_L|1_L>={zl1:.6f}")

ENCODER_513 = np.column_stack([zero_L, one_L])  # 32x2 isometry

# ----------------------------------------------------------------------
# Hamiltoniano da bateria (5 qubits fisicos, definido via Z_L)
# ----------------------------------------------------------------------

E0 = 1.0
H_battery_5q = (np.eye(32) - ZL) / 2 * E0   # H|0_L>=0, H|1_L>=E0

# ----------------------------------------------------------------------
# Ergotropia
# ----------------------------------------------------------------------

def ergotropy(rho, H):
    rho = (rho + rho.conj().T) / 2
    H = (H + H.conj().T) / 2
    r_eigs, _ = np.linalg.eigh(rho)
    h_eigs, _ = np.linalg.eigh(H)
    r_sorted = np.sort(r_eigs)[::-1]      # decreasing population
    h_sorted = np.sort(h_eigs)            # increasing energy
    e_actual = np.trace(H @ rho).real
    e_passive = np.sum(r_sorted * h_sorted)
    return e_actual - e_passive

# ----------------------------------------------------------------------
# Canal de ruido depolarizante independente por qubit fisico
# ----------------------------------------------------------------------

def depolarizing_kraus_1q(p):
    """Standard 1-qubit depolarizing channel with probability p."""
    k0 = np.sqrt(1 - 3 * p / 4) * I2
    k1 = np.sqrt(p / 4) * X
    k2 = np.sqrt(p / 4) * Y
    k3 = np.sqrt(p / 4) * Z
    return [k0, k1, k2, k3]

def apply_depolarizing_all_qubits(rho, n_qubits, p):
    """Apply independent single-qubit depolarizing noise to every physical qubit."""
    dim = 2 ** n_qubits
    out = rho.copy()
    for q in range(n_qubits):
        Ks = depolarizing_kraus_1q(p)
        new_out = np.zeros_like(out)
        for K in Ks:
            # build full operator: identity on all qubits except q
            full = np.array([[1]], dtype=complex)
            for i in range(n_qubits):
                full = np.kron(full, K if i == q else I2)
            new_out += full @ out @ full.conj().T
        out = new_out
    return out

# ----------------------------------------------------------------------
# Encoders aleatorios (baseline, N_RAND realizacoes)
# ----------------------------------------------------------------------

def random_encoder_5q():
    U = unitary_group.rvs(32, random_state=rng.integers(0, 2**31 - 1))
    return U[:, :2]  # random 2-dim isometry into 32-dim space

# ----------------------------------------------------------------------
# Protocolo principal
# ----------------------------------------------------------------------

NOISE_LEVELS = [0.00, 0.05, 0.10, 0.20, 0.30, 0.50]
N_RAND = 20

def charged_state_density(encoder):
    """rho for the fully-charged logical state |1_L> under a given encoder isometry."""
    psi = encoder[:, 1]  # second column = logical |1>
    return np.outer(psi, psi.conj())

results = {'holo': [], 'rand_mean': [], 'rand_std': [], 'bare': []}

print("\nRodando MANYWORLDS-BATTERY...\n")
print(f"{'p_noise':>8} | {'W_holo':>8} | {'W_rand (mean±std)':>20} | {'W_bare':>8} | {'holo/rand':>10}")
print("-" * 68)

# bare qubit setup (1 physical qubit, H = (I-Z)/2)
H_bare = (I2 - Z) / 2 * E0
rho_bare_charged = np.outer(np.array([0, 1], dtype=complex), np.array([0, 1], dtype=complex).conj())  # |1> excited

for p in NOISE_LEVELS:
    # holo
    rho0 = charged_state_density(ENCODER_513)
    rho_after = apply_depolarizing_all_qubits(rho0, 5, p)
    W_holo = ergotropy(rho_after, H_battery_5q)

    # random encoders
    W_rands = []
    for _ in range(N_RAND):
        enc = random_encoder_5q()
        rho0_r = charged_state_density(enc)
        rho_after_r = apply_depolarizing_all_qubits(rho0_r, 5, p)
        W_rands.append(ergotropy(rho_after_r, H_battery_5q))
    W_rands = np.array(W_rands)

    # bare
    rho_bare_after = apply_depolarizing_all_qubits(rho_bare_charged, 1, p)
    W_bare = ergotropy(rho_bare_after, H_bare)

    results['holo'].append(W_holo)
    results['rand_mean'].append(W_rands.mean())
    results['rand_std'].append(W_rands.std())
    results['bare'].append(W_bare)

    ratio = W_holo / W_rands.mean() if W_rands.mean() > 1e-9 else float('inf')
    print(f"{p:>8.2f} | {W_holo:>8.4f} | {W_rands.mean():>8.4f} \u00b1 {W_rands.std():>6.4f} | "
          f"{W_bare:>8.4f} | {ratio:>9.2f}\u00d7")

# ----------------------------------------------------------------------
# Estatistica: Welch t-test holo vs rand, agregando todos os niveis com ruido>0
# ----------------------------------------------------------------------

from scipy import stats

# recompute with per-noise-level raw rand samples stored for stats
print("\nRodando teste estatistico (Welch t-test agregado, p>0 apenas)...\n")

holo_vals = []
rand_vals = []
for p in NOISE_LEVELS:
    if p == 0.0:
        continue
    rho0 = charged_state_density(ENCODER_513)
    rho_after = apply_depolarizing_all_qubits(rho0, 5, p)
    W_holo = ergotropy(rho_after, H_battery_5q)
    holo_vals.append(W_holo)
    for _ in range(N_RAND):
        enc = random_encoder_5q()
        rho0_r = charged_state_density(enc)
        rho_after_r = apply_depolarizing_all_qubits(rho0_r, 5, p)
        rand_vals.append(ergotropy(rho_after_r, H_battery_5q))

holo_vals = np.array(holo_vals)
rand_vals = np.array(rand_vals)
t, pval = stats.ttest_ind(holo_vals, rand_vals, equal_var=False)
print(f"W_holo mean = {holo_vals.mean():.4f} (n={len(holo_vals)})")
print(f"W_rand mean = {rand_vals.mean():.4f} +/- {rand_vals.std():.4f} (n={len(rand_vals)})")
print(f"Welch t = {t:.3f}, p = {pval:.2e}")

print("\n" + "=" * 68)
print("CONCLUSAO")
print("=" * 68)
if holo_vals.mean() > rand_vals.mean() and pval < 0.05:
    print("H_BATTERY SUPORTADA (simulacao): o encoder [[5,1,3]] retem mais")
    print("ergotropia sob ruido fisico independente do que encoders aleatorios,")
    print("com significancia estatistica. Proximo passo: replicar em hardware")
    print("IBM Quantum e testar escala com distancia de codigo (d=3,5,7).")
else:
    print("H_BATTERY NAO suportada nesta simulacao -- reportar como null result")
    print("honesto, investigar mecanismo antes de prosseguir para hardware.")
