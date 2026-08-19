"""
QUEBRANDO A SIMETRIA -- Sera que o ansatz simetrico escondia crescimento?
"""

import numpy as np
from scipy.optimize import minimize
from scipy.signal import find_peaks
import time

I2 = np.eye(2, dtype=complex)
X1 = np.array([[0, 1], [1, 0]], dtype=complex)
Y1 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z1 = np.array([[1, 0], [0, -1]], dtype=complex)

def embed(op, pos, n):
    full = np.array([[1]], dtype=complex)
    for i in range(n):
        full = np.kron(full, op if i == pos else I2)
    return full

def build_logical_ops(n):
    Xs = [embed(X1, i, n) for i in range(n)]
    Ys = [embed(Y1, i, n) for i in range(n)]
    Zs = [embed(Z1, i, n) for i in range(n)]
    return Xs, Ys, Zs

def battery_hamiltonian(Zs, n):
    dim = 2 ** n
    H = np.zeros((dim, dim), dtype=complex)
    for Zi in Zs:
        H += (np.eye(dim) - Zi) / 2
    return H

def local_charger(Ys):
    dim = Ys[0].shape[0]
    H = np.zeros((dim, dim), dtype=complex)
    for Yi in Ys:
        H += 1.0 * Yi
    return H

def pair_term_list(Xs, Ys, Zs, n):
    P_ops = [Xs, Ys, Zs]
    terms = []
    for i in range(n):
        for j in range(i + 1, n):
            for Pi_list in P_ops:
                for Pj_list in P_ops:
                    terms.append(Pi_list[i] @ Pj_list[j])
    return terms

def evolve_ergotropy(H, psi0, H_battery, t_grid):
    evals, evecs = np.linalg.eigh(H)
    c = evecs.conj().T @ psi0
    ergs = np.zeros(len(t_grid))
    for k, t in enumerate(t_grid):
        phase = np.exp(-1j * evals * t)
        psi_t = evecs @ (phase * c)
        ergs[k] = np.real(np.vdot(psi_t, H_battery @ psi_t))
    return ergs

def peak_power(ergs, t_grid):
    peaks, _ = find_peaks(ergs, prominence=0.01 * (ergs.max() - ergs.min() + 1e-12))
    idx_peak = peaks[0] if len(peaks) > 0 else int(np.argmax(ergs))
    t_peak = t_grid[idx_peak]
    W_peak = ergs[idx_peak]
    return (W_peak / t_peak) if t_peak > 0 else 0.0

def build_H_unrestricted(theta, terms, target_norm):
    theta_dir = theta / np.linalg.norm(theta)
    H_raw = sum(c * T for c, T in zip(theta_dir, terms))
    raw_norm = np.linalg.norm(H_raw, ord=2)
    return H_raw * (target_norm / raw_norm)

import sys
N_VALUES = [int(sys.argv[1])] if len(sys.argv) > 1 else [2, 3, 4, 5]
t_grid = np.linspace(0, 15, 151)
N_RESTARTS = 4
MAXITER_BASE = 100

print(f"{'N':>3} | {'n_params':>9} | {'P_local':>9} | {'P_opt (unrestricted)':>20} | {'ratio':>8} | {'tempo':>7}")
print("-" * 78)

results_unrestricted = {}
rng = np.random.default_rng(20260819)

for n in N_VALUES:
    t0 = time.time()
    Xs, Ys, Zs = build_logical_ops(n)
    dim = 2 ** n
    H_bat = battery_hamiltonian(Zs, n)
    psi0 = np.zeros(dim, dtype=complex)
    psi0[0] = 1.0

    H_loc = local_charger(Ys)
    target_norm = np.linalg.norm(H_loc, ord=2)
    erg_loc = evolve_ergotropy(H_loc, psi0, H_bat, t_grid)
    P_loc = peak_power(erg_loc, t_grid)

    terms = pair_term_list(Xs, Ys, Zs, n)
    n_terms = len(terms)

    def neg_power(theta):
        H = build_H_unrestricted(theta, terms, target_norm)
        erg = evolve_ergotropy(H, psi0, H_bat, t_grid)
        return -peak_power(erg, t_grid)

    best_val = np.inf
    best_theta = None
    maxiter = max(50, MAXITER_BASE - n_terms)
    for r in range(N_RESTARTS):
        theta0 = rng.normal(size=n_terms)
        res = minimize(neg_power, theta0, method='Powell',
                        options={'maxiter': maxiter, 'xtol': 1e-4, 'ftol': 1e-5})
        if res.fun < best_val:
            best_val = res.fun
            best_theta = res.x

    P_opt = -best_val
    ratio = P_opt / P_loc if P_loc > 0 else float('nan')
    results_unrestricted[n] = ratio

    print(f"{n:>3} | {n_terms:>9} | {P_loc:>9.4f} | {P_opt:>20.4f} | {ratio:>7.3f}\u00d7 | "
          f"{time.time()-t0:>6.0f}s")

print("\n" + "=" * 78)
print("COMPARACAO -- ansatz SEM restricao (agora) vs. ansatz SIMETRICO (antes)")
print("=" * 78)
symmetric_results = {2: 2.002, 3: 2.124, 4: 2.002, 5: 1.948}
print(f"{'N':>3} | {'Simetrico (restrito)':>22} | {'Sem restricao':>16} | {'diferenca':>12}")
print("-" * 60)
for n in N_VALUES:
    sym = symmetric_results[n]
    unr = results_unrestricted[n]
    diff = unr - sym
    print(f"{n:>3} | {sym:>22.3f}\u00d7 | {unr:>16.3f}\u00d7 | {diff:>+11.3f}")
