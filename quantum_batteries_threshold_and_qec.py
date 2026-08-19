"""
MANYWORLDS-BATTERY v0.2
=========================
Parte A: busca fina do limiar de inversao (crossover) entre p=0.30 e p=0.50
Parte B: mesma pergunta, mas com RECUPERACAO ATIVA (medida de sindrome +
         correcao de Pauli) apos o ruido -- testa se QEC ativo empurra o
         limiar para mais longe, como no experimento Leggett-Garg com QEC
         ativo do MANYWORLDS original (Secao 6.28).
"""

import numpy as np
from scipy.stats import unitary_group
from itertools import product

rng = np.random.default_rng(2026)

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
ENCODER_513 = np.column_stack([zero_L, one_L])

E0 = 1.0
H_battery_5q = (np.eye(32) - ZL) / 2 * E0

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
            full = np.array([[1]], dtype=complex)
            for i in range(n_qubits):
                full = np.kron(full, K if i == q else I2)
            new_out += full @ out @ full.conj().T
        out = new_out
    return out

def random_encoder_5q():
    U = unitary_group.rvs(32, random_state=rng.integers(0, 2**31 - 1))
    return U[:, :2]

def charged_state_density(encoder):
    psi = encoder[:, 1]
    return np.outer(psi, psi.conj())

# ----------------------------------------------------------------------
# PARTE A: busca fina do limiar (p entre 0.30 e 0.50)
# ----------------------------------------------------------------------

print("=" * 70)
print("PARTE A -- Busca fina do limiar de inversao")
print("=" * 70)

N_RAND = 30
fine_grid = np.arange(0.30, 0.51, 0.02)

print(f"\n{'p':>6} | {'W_holo':>8} | {'W_rand mean±std':>20} | {'z-score':>9}")
print("-" * 55)

crossover_p = None
for p in fine_grid:
    rho0 = charged_state_density(ENCODER_513)
    rho_after = apply_depolarizing_all_qubits(rho0, 5, p)
    W_holo = ergotropy(rho_after, H_battery_5q)

    W_rands = []
    for _ in range(N_RAND):
        enc = random_encoder_5q()
        rho0_r = charged_state_density(enc)
        rho_after_r = apply_depolarizing_all_qubits(rho0_r, 5, p)
        W_rands.append(ergotropy(rho_after_r, H_battery_5q))
    W_rands = np.array(W_rands)

    z = (W_holo - W_rands.mean()) / W_rands.std()
    marker = ""
    if crossover_p is None and z < 0:
        crossover_p = p
        marker = "  <-- crossover"
    print(f"{p:>6.2f} | {W_holo:>8.4f} | {W_rands.mean():>8.4f} \u00b1 {W_rands.std():>6.4f} | {z:>9.2f}{marker}")

print(f"\nLimiar de inversao (crossover, sem correcao ativa): p \u2248 {crossover_p:.2f}")

# ----------------------------------------------------------------------
# PARTE B: recuperacao ativa (sindrome + correcao de Pauli)
# ----------------------------------------------------------------------

print("\n" + "=" * 70)
print("PARTE B -- Com recuperacao ativa (syndrome measurement + correction)")
print("=" * 70)

# Construir tabela sindrome -> operador de correcao (erros de peso <=1)
def commutes(A, B, tol=1e-9):
    return np.allclose(A @ B, B @ A, atol=tol)

candidate_errors = {'I': np.eye(32, dtype=complex)}
for pos in range(5):
    for label, P in [('X', X), ('Y', Y), ('Z', Z)]:
        op = np.array([[1]], dtype=complex)
        for i in range(5):
            op = np.kron(op, P if i == pos else I2)
        candidate_errors[f"{label}{pos}"] = op

syndrome_table = {}
for name, E in candidate_errors.items():
    syndrome = tuple(0 if commutes(E, S) else 1 for S in STAB_OPS)
    if syndrome not in syndrome_table:
        syndrome_table[syndrome] = E  # correction = same Pauli (self-inverse)

print(f"\nSindromes mapeadas: {len(syndrome_table)} / 16 possiveis "
      f"(esperado 16 para codigo perfeito: 1 identidade + 15 erros de peso 1)")

# Projetores de sindrome (todas as 16 combinacoes de autovalores dos 4 estabilizadores)
def stabilizer_projectors():
    projs = {}
    for signs in product([1, -1], repeat=4):
        P = np.eye(32, dtype=complex)
        for sign, S in zip(signs, STAB_OPS):
            P = P @ ((np.eye(32) + sign * S) / 2)
        syndrome = tuple(0 if s == 1 else 1 for s in signs)
        projs[syndrome] = P
    return projs

syndrome_projectors = stabilizer_projectors()

def recovery_channel(rho):
    """Non-selective syndrome measurement + Pauli correction."""
    out = np.zeros_like(rho)
    for syndrome, Pi in syndrome_projectors.items():
        correction = syndrome_table.get(syndrome, np.eye(32, dtype=complex))
        branch = Pi @ rho @ Pi
        out += correction @ branch @ correction.conj().T
    return out

# sanity check: single X error on codeword should be perfectly corrected
test_rho = charged_state_density(ENCODER_513)
X0 = candidate_errors['X0']
test_rho_err = X0 @ test_rho @ X0.conj().T
test_rho_rec = recovery_channel(test_rho_err)
fidelity = np.trace(test_rho_rec @ test_rho).real
print(f"Sanity check -- fidelidade apos erro X(q0) + recuperacao: {fidelity:.6f} (esperado ~1.0)")

print(f"\n{'p':>6} | {'W_holo_QEC':>10} | {'W_rand mean±std':>20} | {'z-score':>9}")
print("-" * 58)

crossover_p_qec = None
for p in fine_grid:
    rho0 = charged_state_density(ENCODER_513)
    rho_noisy = apply_depolarizing_all_qubits(rho0, 5, p)
    rho_recovered = recovery_channel(rho_noisy)
    W_holo_qec = ergotropy(rho_recovered, H_battery_5q)

    # random encoders get no analogous correction (no known code structure)
    W_rands = []
    for _ in range(N_RAND):
        enc = random_encoder_5q()
        rho0_r = charged_state_density(enc)
        rho_after_r = apply_depolarizing_all_qubits(rho0_r, 5, p)
        W_rands.append(ergotropy(rho_after_r, H_battery_5q))
    W_rands = np.array(W_rands)

    z = (W_holo_qec - W_rands.mean()) / W_rands.std()
    marker = ""
    if crossover_p_qec is None and z < 0:
        crossover_p_qec = p
        marker = "  <-- crossover"
    print(f"{p:>6.2f} | {W_holo_qec:>10.4f} | {W_rands.mean():>8.4f} \u00b1 {W_rands.std():>6.4f} | {z:>9.2f}{marker}")

if crossover_p_qec is not None:
    print(f"\nLimiar de inversao (COM recuperacao ativa): p \u2248 {crossover_p_qec:.2f}")
else:
    print(f"\nNenhuma inversao encontrada ate p=0.50 com recuperacao ativa "
          f"(holo permanece vantajoso em toda a grade testada).")

print("\n" + "=" * 70)
print("COMPARACAO FINAL")
print("=" * 70)
print(f"Sem correcao ativa: limiar de inversao em p \u2248 {crossover_p:.2f}")
if crossover_p_qec is not None:
    print(f"Com correcao ativa: limiar de inversao em p \u2248 {crossover_p_qec:.2f}")
    delta = crossover_p_qec - crossover_p
    print(f"Recuperacao ativa {'empurrou' if delta > 0 else 'NAO empurrou'} "
          f"o limiar em {abs(delta):.2f} (regime testado)")
else:
    print(f"Com correcao ativa: sem inversao ate p=0.50 -- recuperacao ativa")
    print(f"elimina (ou empurra para alem de 0.50) o limiar de falha observado")
    print(f"no caso sem correcao.")
