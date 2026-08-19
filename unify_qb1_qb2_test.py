"""
UNIFICANDO QB I + QB II -- Carga coletiva desloca o limiar de ruido?
"""

import numpy as np
from scipy.linalg import expm
from scipy.stats import unitary_group

I2 = np.eye(2, dtype=complex)
X1 = np.array([[0, 1], [1, 0]], dtype=complex)
Y1 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z1 = np.array([[1, 0], [0, -1]], dtype=complex)

def pauli_string_op(s):
    P = {'I': I2, 'X': X1, 'Y': Y1, 'Z': Z1}
    op = P[s[0]]
    for c in s[1:]:
        op = np.kron(op, P[c])
    return op

STABILIZERS = ['XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ']
STAB_OPS_1BLOCK = [pauli_string_op(s) for s in STABILIZERS]
XL_1 = pauli_string_op('XXXXX')
ZL_1 = pauli_string_op('ZZZZZ')
YL_1 = 1j * XL_1 @ ZL_1

def build_codewords():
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

zero_L, one_L = build_codewords()
I32 = np.eye(32, dtype=complex)

XL_A, YL_A, ZL_A = np.kron(XL_1, I32), np.kron(YL_1, I32), np.kron(ZL_1, I32)
XL_B, YL_B, ZL_B = np.kron(I32, XL_1), np.kron(I32, YL_1), np.kron(I32, ZL_1)

I1024 = np.eye(1024, dtype=complex)
H_battery = (I1024 - ZL_A) / 2 + (I1024 - ZL_B) / 2
H_battery_evals_sorted = np.sort(np.linalg.eigvalsh((H_battery + H_battery.conj().T) / 2))

def normalize_spectral(H, target=1.0):
    return H * (target / np.linalg.norm(H, ord=2))

def ergotropy(rho, H):
    """H sempre e H_battery (fixo) neste script -- reusa autodecomposicao
    pre-calculada em vez de recalcular eigh(H) a cada chamada (bug de
    performance real: eigh 1024x1024 custa ~2.5s, chamado centenas de vezes)."""
    rho = (rho + rho.conj().T) / 2
    r_eigs = np.linalg.eigvalsh(rho)
    r_sorted = np.sort(r_eigs)[::-1]
    e_actual = np.trace(H @ rho).real
    e_passive = np.sum(r_sorted * H_battery_evals_sorted)
    return e_actual - e_passive

H_local = normalize_spectral(YL_A + YL_B, target=2.0)
H_collective = normalize_spectral(YL_A @ YL_B, target=2.0)

psi0 = np.kron(zero_L, zero_L)

def find_charge_time(H, psi0, H_bat_evals_sorted, t_max=6, n_pts=201):
    """Para estado PURO, ergotropia tem forma fechada -- populacao=1 vai
    pro autoestado de menor energia de H, sem precisar diagonalizar rho:
    ergotropy = <psi|H|psi> - min(autovalores de H_bat)."""
    evals, evecs = np.linalg.eigh(H)
    c = evecs.conj().T @ psi0
    t_grid = np.linspace(0, t_max, n_pts)
    E_min = H_bat_evals_sorted[0]
    best_erg, best_t = -1, 0
    for t in t_grid:
        phase = np.exp(-1j * evals * t)
        psi_t = evecs @ (phase * c)
        e_actual = np.real(np.vdot(psi_t, H_battery @ psi_t))
        e = e_actual - E_min
        if e > best_erg:
            best_erg, best_t = e, t
    return best_t, best_erg

print("Encontrando tempo de carga completa...")
t_local, e_local = find_charge_time(H_local, psi0, H_battery_evals_sorted)
t_coll, e_coll = find_charge_time(H_collective, psi0, H_battery_evals_sorted)
print(f"Local:     t_carga={t_local:.3f}, ergotropia={e_local:.4f} (max=2.0)")
print(f"Coletivo:  t_carga={t_coll:.3f}, ergotropia={e_coll:.4f} (max=2.0)")

U_local = expm(-1j * H_local * t_local)
psi_charged_local = U_local @ psi0
rho_charged_local = np.outer(psi_charged_local, psi_charged_local.conj())

U_coll = expm(-1j * H_collective * t_coll)
psi_charged_coll = U_coll @ psi0
rho_charged_coll = np.outer(psi_charged_coll, psi_charged_coll.conj())

def depolarizing_kraus_1q(p):
    k0 = np.sqrt(1 - 3*p/4) * I2
    k1 = np.sqrt(p/4) * X1
    k2 = np.sqrt(p/4) * Y1
    k3 = np.sqrt(p/4) * Z1
    return [k0, k1, k2, k3]

def apply_noise_all_qubits(rho, n_qubits, p):
    """Versao otimizada: aplica canal 1-qubit via reshape/einsum, evitando
    construir operadores kron completos de 1024x1024 a cada passo."""
    dim = 2 ** n_qubits
    Ks = depolarizing_kraus_1q(p)
    rho_work = rho.copy()
    for q in range(n_qubits):
        left = 2 ** q
        right = 2 ** (n_qubits - q - 1)
        rho_t = rho_work.reshape(left, 2, right, left, 2, right)
        new_rho = np.zeros_like(rho_t)
        for K in Ks:
            tmp = np.einsum('xy,lyrLzR->lxrLzR', K, rho_t)
            tmp = np.einsum('lxrLzR,zw->lxrLwR', tmp, K.conj().T)
            new_rho += tmp
        rho_work = new_rho.reshape(dim, dim)
    return rho_work

def random_encoder_2block():
    U = unitary_group.rvs(1024)
    return U[:, :4]

print("\nAplicando ruido e localizando limiar para ambos os carregadores...")
print(f"{'p':>6} | {'W_local':>10} | {'W_coletivo':>12} | {'W_rand (media)':>15}")
print("-" * 52)

import sys
N_RAND = 5
if len(sys.argv) > 1:
    p_grid = [float(sys.argv[1])]
else:
    p_grid = np.arange(0.20, 0.55, 0.07)

results = []
for p in p_grid:
    rho_local_noisy = apply_noise_all_qubits(rho_charged_local, 10, p)
    W_local = ergotropy(rho_local_noisy, H_battery)

    rho_coll_noisy = apply_noise_all_qubits(rho_charged_coll, 10, p)
    W_coll = ergotropy(rho_coll_noisy, H_battery)

    W_rands = []
    rng = np.random.default_rng(int(p*1000))
    for _ in range(N_RAND):
        enc = random_encoder_2block()
        psi_r = enc[:, -1]
        psi_r = psi_r / np.linalg.norm(psi_r)
        rho_r = np.outer(psi_r, psi_r.conj())
        rho_r_noisy = apply_noise_all_qubits(rho_r, 10, p)
        W_rands.append(ergotropy(rho_r_noisy, H_battery))
    W_rand_mean = np.mean(W_rands)

    results.append((p, W_local, W_coll, W_rand_mean))
    print(f"{p:>6.2f} | {W_local:>10.4f} | {W_coll:>12.4f} | {W_rand_mean:>15.4f}")
    with open('/home/claude/unify_results.txt', 'a') as f:
        f.write(f"{p}\t{W_local}\t{W_coll}\t{W_rand_mean}\n")

print("\n" + "=" * 70)
print("LOCALIZANDO OS LIMIARES")
print("=" * 70)

def find_crossover(results, idx_W):
    for i in range(len(results) - 1):
        p0, W0, prand0 = results[i][0], results[i][idx_W], results[i][3]
        p1, W1, prand1 = results[i+1][0], results[i+1][idx_W], results[i+1][3]
        if (W0 - prand0) > 0 and (W1 - prand1) <= 0:
            return (p0 + p1) / 2
    return None

crossover_local = find_crossover(results, 1)
crossover_coll = find_crossover(results, 2)

print(f"Limiar (carga LOCAL):     p \u2248 {crossover_local}")
print(f"Limiar (carga COLETIVA):  p \u2248 {crossover_coll}")
