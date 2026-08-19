"""
QUANTUM BATTERIES II -- Escala N=2..8 com Otimizador Simetrico (rapido)
===========================================================================
O otimizador Powell anterior tinha 9*C(N,2) parametros livres -- cresce
quadraticamente com N (9 em N=2, ate 252 em N=8), tornando N>=5
computacionalmente proibitivo com busca livre.

Truque: o problema tem simetria de permutacao entre os N qubits logicos
(o Hamiltoniano da bateria e o carregador local sao ambos simetricos).
Isso motiva um ansatz SIMETRICO: mesmo peso relativo theta_ab para cada
tipo de combinacao de Pauli (a,b), aplicado uniformemente a TODOS os
pares (i,j) -- reduzindo a busca para sempre 9 parametros, independente
de N. Muito mais barato, converge melhor, e da uma estimativa honesta
(possivelmente um limite inferior, se a simetria nao for estritamente
otima) do que e alcancavel.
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

def build_symmetric_aggregates(Xs, Ys, Zs, n):
    """Precompute, for each of the 9 Pauli-type combinations (a,b), the SUM
    over all pairs i<j of P_a(i) P_b(j). Fixed cost per N; the optimization
    then only searches over the 9 coefficients multiplying these."""
    P = {'X': Xs, 'Y': Ys, 'Z': Zs}
    aggregates = {}
    dim = 2 ** n
    for a in ['X', 'Y', 'Z']:
        for b in ['X', 'Y', 'Z']:
            agg = np.zeros((dim, dim), dtype=complex)
            for i in range(n):
                for j in range(i + 1, n):
                    agg += P[a][i] @ P[b][j]
            aggregates[(a, b)] = agg
    return aggregates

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

def build_H_symmetric(theta, aggregates, target_norm):
    keys = list(aggregates.keys())
    H_raw = sum(theta[k] * aggregates[keys[k]] for k in range(len(keys)))
    raw_norm = np.linalg.norm(H_raw, ord=2)
    if raw_norm < 1e-12:
        return H_raw
    return H_raw * (target_norm / raw_norm)

import sys

N_VALUES = [int(sys.argv[1])] if len(sys.argv) > 1 else [2, 3, 4, 5, 6, 7, 8]
t_grid = np.linspace(0, 15, 151)
N_RESTARTS = 1
MAXITER = 30

print(f"{'N':>3} | {'dim':>5} | {'P_local':>9} | {'P_optimized (sym)':>18} | {'ratio':>8} | {'time':>6}")
print("-" * 68)

results = {}
for n in N_VALUES:
    t0 = time.time()
    print(f"Starting N={n}...", flush=True)
    Xs, Ys, Zs = build_logical_ops(n)
    dim = 2 ** n
    H_bat = battery_hamiltonian(Zs, n)
    psi0 = np.zeros(dim, dtype=complex)
    psi0[0] = 1.0

    H_loc = local_charger(Ys)
    target_norm = np.linalg.norm(H_loc, ord=2)
    erg_loc = evolve_ergotropy(H_loc, psi0, H_bat, t_grid)
    P_loc = peak_power(erg_loc, t_grid)

    aggregates = build_symmetric_aggregates(Xs, Ys, Zs, n)

    def neg_power(theta):
        H = build_H_symmetric(theta, aggregates, target_norm)
        erg = evolve_ergotropy(H, psi0, H_bat, t_grid)
        return -peak_power(erg, t_grid)

    rng = np.random.default_rng(6000 + n)
    best_val = np.inf
    best_theta = None
    for r in range(N_RESTARTS):
        theta0 = rng.normal(size=9)
        res = minimize(neg_power, theta0, method='Powell',
                        options={'maxiter': MAXITER, 'xtol': 1e-5, 'ftol': 1e-6})
        if res.fun < best_val:
            best_val = res.fun
            best_theta = res.x
        print(f"  N={n} restart {r}: power={-res.fun:.4f} ({time.time()-t0:.0f}s elapsed)", flush=True)

    P_opt = -best_val

    # verify budget was respected
    H_check = build_H_symmetric(best_theta, aggregates, target_norm)
    actual_norm = np.linalg.norm(H_check, ord=2)
    assert abs(actual_norm - target_norm) < 1e-6, "Budget violated!"

    ratio = P_opt / P_loc if P_loc > 0 else float('nan')
    results[n] = dict(P_local=P_loc, P_opt=P_opt, ratio=ratio, theta=best_theta)

    print(f"{n:>3} | {dim:>5} | {P_loc:>9.4f} | {P_opt:>18.4f} | {ratio:>7.3f}\u00d7 | "
          f"{time.time()-t0:>5.0f}s")

    with open('/home/claude/scaling_results.txt', 'a') as f:
        f.write(f"{n}\t{P_loc}\t{P_opt}\t{ratio}\t{list(best_theta)}\n")

print("\n" + "=" * 68)
print("ANALISE DE ESCALA -- ansatz simetrico otimizado, N=2..8")
print("=" * 68)

Ns = np.array(N_VALUES)
ratios = np.array([results[n]['ratio'] for n in N_VALUES])
print(f"\nRazoes: {[f'{r:.3f}' for r in ratios]}")

log_N = np.log(Ns)
log_R = np.log(ratios)
alpha = np.polyfit(log_N, log_R, 1)[0]
print(f"Ajuste razao ~ N^alpha: alpha = {alpha:.3f}")

if alpha > 0.1:
    print("\nVANTAGEM CRESCE com N -- escala tipo-SYK confirmada com otimizacao")
    print("simetrica ate N=8.")
elif alpha < -0.1:
    print("\nVantagem DIMINUI com N mesmo com busca otimizada e simetrica --")
    print("resultado negativo honesto, forte evidencia contra escala tipo-SYK")
    print("nesta construcao especifica.")
else:
    print("\nVantagem aproximadamente CONSTANTE com N ate N=8 -- vantagem real")
    print("e estavel, mas sem assinatura de escala crescente.")

print("\nMelhores coeficientes (theta) encontrados por N, para referencia:")
for n in N_VALUES:
    print(f"  N={n}: {np.round(results[n]['theta'], 3)}")
