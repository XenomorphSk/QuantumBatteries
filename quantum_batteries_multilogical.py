"""
QUANTUM BATTERIES -- Multi-Logical-Qubit Scrambling
=======================================================
A pergunta que ficou em aberto: a vantagem de scrambling tipo-SYK e' real,
mas so aparece em ESCALA (potencia crescendo com N corpos). Testamos isso
com 1 qubit logico (N=1) e a "estrutura" nao tinha nada pra explorar -- so
existe 1 grau de liberdade logico, nao ha "outros corpos" pra fazer
scrambling.

Agora: 2 qubits logicos, cada um seu proprio [[5,1,3]] (10 qubits fisicos,
espaco de Hilbert 1024-dim). Construimos Hamiltonianos SOMENTE a partir de
operadores logicos de cada bloco -- isso GARANTE preservacao do subespaco
de codigo conjunto (4-dim: |0_L0_L>, |0_L1_L>, |1_L0_L>, |1_L1_L>) por
construcao, sem risco de leakage.

Comparacao:
  - Carregador LOCAL: Y_L^A + Y_L^B (cada logico carrega independente,
    sem acoplamento entre eles -- equivalente a rodar o experimento
    anterior duas vezes em paralelo)
  - Carregador ENTRELACADOR (colective/global): acoplamento aleatorio
    entre os DOIS qubits logicos (soma de P_L^A x Q_L^B com coeficientes
    aleatorios) -- isso e' o analogo real de "scrambling entre corpos"
    que a literatura de baterias SYK preve dar vantagem em ESCALA.

Se o entrelacador vencer o local numa metrica justa (tempo ate alvo
absoluto comum), isso confirma a vantagem coletiva de carga -- dentro
do subespaco protegido, sem nenhum leakage.
"""

import numpy as np
import time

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
STAB_OPS_1BLOCK = [pauli_string_op(s) for s in STABILIZERS]
XL_1 = pauli_string_op('XXXXX')
ZL_1 = pauli_string_op('ZZZZZ')
YL_1 = 1j * XL_1 @ ZL_1

def build_513_codewords():
    dim = 32
    P = np.eye(dim, dtype=complex)
    for S in STAB_OPS_1BLOCK:
        P = P @ ((np.eye(dim) + S) / 2)
    seed = np.zeros(dim, dtype=complex)
    seed[0] = 1.0
    zero_L = P @ seed
    zero_L /= np.linalg.norm(zero_L)
    one_L = XL_1 @ zero_L
    one_L /= np.linalg.norm(one_L)
    return zero_L, one_L

zero_L_1block, one_L_1block = build_513_codewords()
I32 = np.eye(32, dtype=complex)

print("Construindo espaco de 2 blocos logicos (dim=1024)...")

# Logical operators for block A (first 5 physical qubits) and block B (last 5)
XL_A, YL_A, ZL_A = np.kron(XL_1, I32), np.kron(YL_1, I32), np.kron(ZL_1, I32)
XL_B, YL_B, ZL_B = np.kron(I32, XL_1), np.kron(I32, YL_1), np.kron(I32, ZL_1)

LOGICAL_OPS_A = {'X': XL_A, 'Y': YL_A, 'Z': ZL_A}
LOGICAL_OPS_B = {'X': XL_B, 'Y': YL_B, 'Z': ZL_B}

I1024 = np.eye(1024, dtype=complex)

# Battery Hamiltonian: total extractable work over BOTH logical qubits
H_battery_total = (I1024 - ZL_A) / 2 + (I1024 - ZL_B) / 2
# ground state is |0_L>|0_L> with E=0 (both terms vanish) -- exact, no diagonalization needed

psi0 = np.kron(zero_L_1block, zero_L_1block)
psi0 = psi0 / np.linalg.norm(psi0)

# sanity check: E(psi0) should be exactly 0
E0_check = np.real(np.vdot(psi0, H_battery_total @ psi0))
print(f"Sanity check -- E(|0_L0_L>) = {E0_check:.10f} (esperado 0.0)")

def normalize_spectral(H, target_norm=1.0):
    return H * (target_norm / np.linalg.norm(H, ord=2))

def pure_state_ergotropy(psi, H, E_ground):
    """For a pure state, ergotropy = <H> - E_ground(H) exactly (no eigh needed)."""
    return np.real(np.vdot(psi, H @ psi)) - E_ground

# ----------------------------------------------------------------------
# Charger 1: LOCAL logical (independent, no coupling between A and B)
# ----------------------------------------------------------------------

H_local2 = normalize_spectral(YL_A + YL_B)

# ----------------------------------------------------------------------
# Charger 2: ENTANGLING logical (random coupling BETWEEN blocks A and B)
# ----------------------------------------------------------------------

rng = np.random.default_rng(777)

def build_entangling_charger(seed):
    r = np.random.default_rng(seed)
    H = np.zeros((1024, 1024), dtype=complex)
    for pa in ['X', 'Y', 'Z']:
        for pb in ['X', 'Y', 'Z']:
            J = r.normal(0, 1)
            H += J * (LOGICAL_OPS_A[pa] @ LOGICAL_OPS_B[pb])
    return H

# ----------------------------------------------------------------------
# Sanity: verify code-space preservation (commute with all 8 stabilizers)
# ----------------------------------------------------------------------

STAB_A = [np.kron(S, I32) for S in STAB_OPS_1BLOCK]
STAB_B = [np.kron(I32, S) for S in STAB_OPS_1BLOCK]
ALL_STABS = STAB_A + STAB_B

print("\nVerificando preservacao do subespaco de codigo conjunto (8 estabilizadores)...")
H_ent_test = build_entangling_charger(seed=1)
max_comm = 0
for S in ALL_STABS:
    c = np.linalg.norm(H_local2 @ S - S @ H_local2)
    max_comm = max(max_comm, c)
    c2 = np.linalg.norm(H_ent_test @ S - S @ H_ent_test)
    max_comm = max(max_comm, c2)
print(f"Maior norma de comutador encontrada: {max_comm:.2e} (deve ser ~0)")
assert max_comm < 1e-8, "Charger nao preserva o subespaco -- ERRO"
print("OK -- ambos os carregadores preservam o subespaco de codigo conjunto exatamente.")

# ----------------------------------------------------------------------
# Fast time evolution via eigendecomposition (avoid repeated expm calls)
# ----------------------------------------------------------------------

def evolve_via_eigh(H, psi0, t_grid):
    print("  Diagonalizando H (1024x1024, pode levar um tempo)...")
    t0 = time.time()
    evals, evecs = np.linalg.eigh(H)
    print(f"  Diagonalizacao concluida em {time.time()-t0:.1f}s")
    c = evecs.conj().T @ psi0  # coefficients in eigenbasis
    E_ground = 0.0  # known exactly for H_battery_total, computed once outside
    ergs = np.zeros(len(t_grid))
    for k, t in enumerate(t_grid):
        phase = np.exp(-1j * evals * t)
        psi_t = evecs @ (phase * c)
        ergs[k] = pure_state_ergotropy(psi_t, H_battery_total, E0_check)
    return ergs

t_grid = np.linspace(0, 20, 201)

print("\nEvoluindo carregador LOCAL (Y_L^A + Y_L^B)...")
erg_local2 = evolve_via_eigh(H_local2, psi0, t_grid)

N_SEEDS = 6
print(f"\nEvoluindo carregador ENTRELACADOR ({N_SEEDS} sementes)...")
erg_ent_all = []
for s in range(N_SEEDS):
    print(f" seed {s}:")
    H_ent = normalize_spectral(build_entangling_charger(seed=2000 + s))
    erg = evolve_via_eigh(H_ent, psi0, t_grid)
    erg_ent_all.append(erg)
erg_ent_all = np.array(erg_ent_all)

# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------

def time_to_target(ergs, t_grid, target):
    idx = np.argmax(ergs >= target)
    if ergs[idx] < target:
        return None
    return t_grid[idx]

W_TARGET = 1.0  # 50% of max total (max = 2.0, one E0 per logical qubit)

t_local = time_to_target(erg_local2, t_grid, W_TARGET)
peak_local = erg_local2.max()

t_ent_list = [time_to_target(e, t_grid, W_TARGET) for e in erg_ent_all]
peak_ent_list = erg_ent_all.max(axis=1)

print("\n" + "=" * 70)
print(f"RESULTADO -- tempo ate alvo total W={W_TARGET} (de max=2.0)")
print("=" * 70)
print(f"LOCAL (independente):    t={t_local}, peak={peak_local:.4f}")
print(f"ENTRELACADOR (por semente):")
for s, (t, p) in enumerate(zip(t_ent_list, peak_ent_list)):
    print(f"  seed {s}: t={t}, peak={p:.4f}")

t_ent_valid = [t for t in t_ent_list if t is not None]
if t_ent_valid:
    print(f"\nENTRELACADOR media: t={np.mean(t_ent_valid):.3f} +/- {np.std(t_ent_valid):.3f} "
          f"({len(t_ent_valid)}/{N_SEEDS} sementes atingiram o alvo)")

print("\n" + "=" * 70)
print("VEREDITO")
print("=" * 70)
if t_ent_valid and np.mean(t_ent_valid) < t_local:
    print("VANTAGEM COLETIVA CONFIRMADA: acoplamento entre qubits logicos")
    print("carrega mais rapido que carga independente/paralela, DENTRO do")
    print("subespaco protegido (zero leakage). Isso e' a assinatura real de")
    print("vantagem tipo-SYK em escala -- nao um artefato de vazamento.")
else:
    print("Vantagem coletiva NAO confirmada nesta configuracao -- reportar")
    print("como resultado null/misto, com o mesmo peso do resultado positivo.")
