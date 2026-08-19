"""
QUANTUM BATTERIES -- Codigo-Preservando (Logical Operator) Charger
=====================================================================
Pergunta: existe um carregador que fica DENTRO do subespaco do [[5,1,3]]
o tempo todo (populacao de codigo = 1.0 sempre, zero leakage por
construcao), e como a velocidade dele se compara aos carregadores
fisicos "local" e "scrambling" testados antes?

Construcao: qualquer operador logico do codigo (X_L, Y_L, Z_L) comuta
com todos os estabilizadores por definicao -- logo qualquer Hamiltoniano
construido A PARTIR de operadores logicos preserva o subespaco do
codigo exatamente. Uso H = h * Y_L (analogo ao "campo transverso" de
um unico qubit, mas na versao logica).
"""

import numpy as np
from scipy.linalg import expm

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
YL = 1j * XL @ ZL  # logical Y = i * X_L * Z_L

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
PI_CODE = np.outer(zero_L, zero_L.conj()) + np.outer(one_L, one_L.conj())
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

def normalize_spectral(H, target_norm=1.0):
    return H * (target_norm / np.linalg.norm(H, ord=2))

# sanity check: Y_L must commute with every stabilizer (i.e. preserve code space)
for S in STAB_OPS:
    comm = np.linalg.norm(YL @ S - S @ YL)
    assert comm < 1e-9, f"Y_L does not commute with a stabilizer: {comm}"
print("Sanity check: Y_L commutes with all 4 stabilizers (code-space-preserving). OK.")

# sanity check: Y_L must NOT commute with Z_L (otherwise it can't charge)
comm_YZ = np.linalg.norm(YL @ ZL - ZL @ YL)
print(f"[Y_L, Z_L] norm = {comm_YZ:.4f} (must be >0 to charge)")
assert comm_YZ > 1e-6

H_constrained = normalize_spectral(YL.real + 1j * YL.imag)  # already Hermitian, just normalize

rho0 = np.outer(zero_L, zero_L.conj())
t_grid = np.linspace(0, 20, 401)

def evolve_and_track(H, rho0, t_grid):
    ergs = np.zeros(len(t_grid))
    code_pop = np.zeros(len(t_grid))
    for k, t in enumerate(t_grid):
        U = expm(-1j * H * t)
        rho_t = U @ rho0 @ U.conj().T
        ergs[k] = ergotropy(rho_t, H_battery)
        code_pop[k] = np.real(np.trace(PI_CODE @ rho_t))
    return ergs, code_pop

print("\nEvoluindo sob carregador RESTRITO AO CODIGO (H = Y_L)...")
erg_constrained, code_constrained = evolve_and_track(H_constrained, rho0, t_grid)

idx_peak = np.argmax(erg_constrained)
print(f"\nPeak ergotropy: {erg_constrained[idx_peak]:.6f} at t={t_grid[idx_peak]:.3f}")
print(f"Code-space population range across ALL times: "
      f"min={code_constrained.min():.8f}, max={code_constrained.max():.8f}")
print("(deveria ser exatamente 1.0 sempre -- zero leakage por construcao)")

def time_to_target(ergs, t_grid, target):
    idx = np.argmax(ergs >= target)
    if ergs[idx] < target:
        return None
    return t_grid[idx]

W_TARGET = 0.5
t_target_constrained = time_to_target(erg_constrained, t_grid, W_TARGET)
print(f"\nTime to reach W={W_TARGET}: t={t_target_constrained}")

print("\n" + "=" * 70)
print("COMPARACAO FINAL -- os tres carregadores, mesma metrica")
print("=" * 70)
print(f"{'Carregador':<25} | {'t_to_target(W=0.5)':>20} | {'Leakage no pico':>16}")
print("-" * 68)
print(f"{'LOCAL (fisico)':<25} | {5.850:>20.3f} | {'42.3%':>16}")
print(f"{'SCRAMBLING (fisico, media)':<25} | {4.020:>20.3f} | {'93.6%':>16}")
print(f"{'RESTRITO AO CODIGO (Y_L)':<25} | {t_target_constrained:>20.3f} | {'0.0% (exato)':>16}")

print("""
Se o carregador restrito ao codigo for MAIS RAPIDO que os dois fisicos E
tiver zero leakage por construcao, isso derruba a premissa de que
velocidade e protecao competem -- o problema nao era "rapido vs seguro",
era "ignorar a estrutura logica vs respeita-la". Um Hamiltoniano feito
de operadores logicos e, ao mesmo tempo, o mais simples de implementar
fisicamente: Y_L = produto de rotacoes Y em paralelo nos 5 qubits --
mais facil que o acoplamento local (que precisa de portas de 2 qubits)
e muito mais facil que o scrambling (que precisaria de acoplamento
completo todos-com-todos).
""")
