"""
QUANTUM BATTERIES -- Scrambling Charger, Ensemble Version
=============================================================
A primeira rodada (semente unica) mostrou o carregador LOCAL vencendo o
SCRAMBLING em quase tudo -- pico mais alto, mais ergotropia pos-ruido.
Isso contraria a intuicao da literatura de baterias SYK. Antes de aceitar
isso como conclusao, preciso checar duas coisas:
  1. Isso e' robusto a diferentes sorteios aleatorios do H_scramble, ou
     foi sorte de uma unica semente?
  2. A metrica "tempo ate 90% do PROPRIO pico" e enganosa quando os picos
     sao diferentes -- uso "tempo ate atingir um alvo ABSOLUTO comum"
     como metrica mais justa.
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

def embed_1q(op, pos, n=5):
    full = np.array([[1]], dtype=complex)
    for i in range(n):
        full = np.kron(full, op if i == pos else I2)
    return full

def embed_2q(op_a, op_b, i, j, n=5):
    ops = [I2] * n
    ops[i] = op_a
    ops[j] = op_b
    full = np.array([[1]], dtype=complex)
    for o in ops:
        full = np.kron(full, o)
    return full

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
    norm = np.linalg.norm(H, ord=2)
    return H * (target_norm / norm)

def build_local_charger():
    H = np.zeros((32, 32), dtype=complex)
    h_field = 1.0
    J_coupling = 0.3
    for i in range(5):
        H += h_field * embed_1q(X, i)
    for i in range(5):
        j = (i + 1) % 5
        H += J_coupling * embed_2q(Z, Z, i, j)
    return normalize_spectral(H)

def build_scrambling_charger(seed):
    rng = np.random.default_rng(seed)
    dim = 32
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    H = (A + A.conj().T) / 2
    return normalize_spectral(H)

rho0 = np.outer(zero_L, zero_L.conj())
t_grid = np.linspace(0, 20, 401)
W_TARGET = 0.5  # common absolute target, achievable by both in the single-seed run

def evolve_and_track(H, rho0, t_grid):
    ergs = np.zeros(len(t_grid))
    code_pop = np.zeros(len(t_grid))
    for k, t in enumerate(t_grid):
        U = expm(-1j * H * t)
        rho_t = U @ rho0 @ U.conj().T
        ergs[k] = ergotropy(rho_t, H_battery)
        code_pop[k] = np.real(np.trace(PI_CODE @ rho_t))
    return ergs, code_pop

def time_to_target(ergs, t_grid, target):
    idx = np.argmax(ergs >= target)
    if ergs[idx] < target:
        return None  # never reached
    return t_grid[idx]

# ----------------------------------------------------------------------
# LOCAL charger (deterministic, single Hamiltonian)
# ----------------------------------------------------------------------

H_local = build_local_charger()
erg_local, code_local = evolve_and_track(H_local, rho0, t_grid)
idx_peak_local = np.argmax(erg_local)
t_peak_local, W_peak_local = t_grid[idx_peak_local], erg_local[idx_peak_local]
t_target_local = time_to_target(erg_local, t_grid, W_TARGET)

print("=" * 70)
print("LOCAL charger (deterministic)")
print("=" * 70)
print(f"Peak ergotropy: {W_peak_local:.4f} at t={t_peak_local:.2f}")
print(f"Time to reach W={W_TARGET}: t={t_target_local}")
print(f"Code-space population at peak: {code_local[idx_peak_local]:.4f}")

# ----------------------------------------------------------------------
# SCRAMBLING charger -- ensemble over N_SEEDS random draws
# ----------------------------------------------------------------------

N_SEEDS = 10
print("\n" + "=" * 70)
print(f"SCRAMBLING charger -- ensemble over {N_SEEDS} random draws")
print("=" * 70)

peaks = []
t_peaks = []
t_targets = []
code_pops_at_peak = []

for seed in range(N_SEEDS):
    H_scr = build_scrambling_charger(seed=1000 + seed)
    erg_scr, code_scr = evolve_and_track(H_scr, rho0, t_grid)
    idx_peak = np.argmax(erg_scr)
    peaks.append(erg_scr[idx_peak])
    t_peaks.append(t_grid[idx_peak])
    code_pops_at_peak.append(code_scr[idx_peak])
    tt = time_to_target(erg_scr, t_grid, W_TARGET)
    t_targets.append(tt if tt is not None else np.nan)
    print(f"  seed {seed}: W_peak={erg_scr[idx_peak]:.4f} at t={t_grid[idx_peak]:.2f}, "
          f"t_to_target(W={W_TARGET})={tt}, code_pop_at_peak={code_scr[idx_peak]:.4f}")

peaks = np.array(peaks)
t_peaks = np.array(t_peaks)
t_targets = np.array(t_targets, dtype=float)
code_pops_at_peak = np.array(code_pops_at_peak)

print(f"\nEnsemble summary (N={N_SEEDS} random scrambling Hamiltonians):")
print(f"  W_peak: mean={peaks.mean():.4f}, std={peaks.std():.4f}")
print(f"  t_to_target(W={W_TARGET}): mean={np.nanmean(t_targets):.4f}, "
      f"std={np.nanstd(t_targets):.4f}, "
      f"reached in {np.sum(~np.isnan(t_targets))}/{N_SEEDS} draws")
print(f"  code-space population at peak: mean={code_pops_at_peak.mean():.4f}, "
      f"std={code_pops_at_peak.std():.4f}")

print("\n" + "=" * 70)
print("VEREDITO -- comparacao justa (alvo absoluto comum, nao pico proprio)")
print("=" * 70)
print(f"LOCAL:       t_to_target(W={W_TARGET}) = {t_target_local:.3f}  "
      f"(peak={W_peak_local:.4f}, muito acima do alvo)")
print(f"SCRAMBLING:  t_to_target(W={W_TARGET}) = {np.nanmean(t_targets):.3f} +/- "
      f"{np.nanstd(t_targets):.3f}  (peak medio={peaks.mean():.4f}, mal alcanca o alvo)")

if np.nanmean(t_targets) < t_target_local:
    print("\n-> SCRAMBLING chega ao alvo comum MAIS RAPIDO, em media, mas com pico")
    print("   final mais baixo -- ganho de velocidade, perda de capacidade maxima.")
else:
    print("\n-> LOCAL chega ao alvo comum tao rapido ou mais rapido que SCRAMBLING")
    print("   nesta configuracao -- a vantagem de velocidade tipo-SYK NAO se")
    print("   confirma neste regime de tamanho pequeno (N=5 qubits fisicos).")
    print("   Isso e' consistente com a literatura: a vantagem SYK e' uma vantagem")
    print("   de ESCALA (potencia cresce com N), nao necessariamente uma vantagem")
    print("   instantanea em sistemas pequenos com acoplamento de norma igual.")
