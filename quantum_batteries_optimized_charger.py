"""
QUANTUM BATTERIES -- Carregador Entrelacador OTIMIZADO
===========================================================
O acoplamento aleatorio (script anterior) NAO superou o carregador local
apos corrigir a normalizacao -- a vantagem coletiva da literatura vem de
CONTROLE OTIMO (Campaioli et al., GRAPE-style), nao de qualquer
acoplamento global aleatorio. Aqui otimizamos os coeficientes de
acoplamento (mesmo orcamento de energia por termo, ||theta||=sqrt(n_terms)
fixo -- so a DIRECAO e otimizada, nao a escala) para maximizar a potencia
de carga, e comparamos o MELHOR CASO possivel contra o carregador local.
"""

import numpy as np
from scipy.optimize import minimize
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
    """All 9*C(n,2) pairwise Pauli-product operators, precomputed once."""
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
    """FIRST local maximum, not global argmax. For periodic/quasi-periodic
    dynamics, the trajectory revisits near-identical maxima many times;
    global argmax picks whichever revival happens to be a hair larger due
    to floating-point noise, which can be a much LATER (or spuriously
    earlier) peak than the true first charging peak -- corrupting the
    power metric with noise instead of physics. Using the first local max
    (via scipy.signal.find_peaks with a prominence threshold to reject
    tiny numerical wiggles) fixes this."""
    from scipy.signal import find_peaks
    peaks, props = find_peaks(ergs, prominence=0.01 * (ergs.max() - ergs.min() + 1e-12))
    if len(peaks) == 0:
        idx_peak = np.argmax(ergs)
    else:
        idx_peak = peaks[0]
    t_peak = t_grid[idx_peak]
    W_peak = ergs[idx_peak]
    return (W_peak / t_peak) if t_peak > 0 else 0.0

def build_H_from_theta(theta, terms, n_terms, target_spectral_norm):
    """Build H from coefficients, then rescale the RESULTING OPERATOR's
    spectral norm to match the local charger's exactly (=target_spectral_norm).
    Normalizing only the coefficient vector's L2 norm is NOT equivalent to
    this when the underlying terms don't commute -- an optimizer can (and
    did, in the first version of this script) find a direction where
    constructive interference between non-commuting terms inflates the
    operator's spectral norm far past what the coefficient-vector budget
    implied, effectively handing itself a bigger energy budget than the
    local charger has. This is the correct, fully fair normalization."""
    theta_dir = theta / np.linalg.norm(theta)  # only the direction matters now
    H_raw = sum(c * T for c, T in zip(theta_dir, terms))
    raw_norm = np.linalg.norm(H_raw, ord=2)
    return H_raw * (target_spectral_norm / raw_norm)

N_VALUES = [2, 3, 4]
t_grid = np.linspace(0, 15, 151)
N_RESTARTS = 2
MAXITER = 60

results = {}

print(f"{'N':>3} | {'P_local':>9} | {'P_ent_random_best':>18} | {'P_ent_OPTIMIZED':>16} | {'opt/local':>10}")
print("-" * 74)

for n in N_VALUES:
    t0 = time.time()
    Xs, Ys, Zs = build_logical_ops(n)
    dim = 2 ** n
    H_bat = battery_hamiltonian(Zs, n)
    psi0 = np.zeros(dim, dtype=complex)
    psi0[0] = 1.0

    H_loc = local_charger(Ys)
    erg_loc = evolve_ergotropy(H_loc, psi0, H_bat, t_grid)
    P_loc = peak_power(erg_loc, t_grid)
    target_norm = np.linalg.norm(H_loc, ord=2)  # = N exactly; both chargers share this budget

    terms = pair_term_list(Xs, Ys, Zs, n)
    n_terms = len(terms)

    # random baseline (best of several draws, for reference)
    rng = np.random.default_rng(9000 + n)
    P_rand_best = 0.0
    for _ in range(10):
        theta0 = rng.normal(size=n_terms)
        H_r = build_H_from_theta(theta0, terms, n_terms, target_norm)
        erg_r = evolve_ergotropy(H_r, psi0, H_bat, t_grid)
        P_rand_best = max(P_rand_best, peak_power(erg_r, t_grid))

    # optimization: maximize peak_power over theta DIRECTION only
    # (spectral norm is always rescaled to target_norm inside build_H_from_theta,
    # so the optimizer cannot cheat by inflating the energy budget)
    def neg_power(theta):
        H = build_H_from_theta(theta, terms, n_terms, target_norm)
        erg = evolve_ergotropy(H, psi0, H_bat, t_grid)
        return -peak_power(erg, t_grid)

    best_val = np.inf
    best_theta = None
    for r in range(N_RESTARTS):
        theta0 = rng.normal(size=n_terms)
        res = minimize(neg_power, theta0, method='Powell',
                        options={'maxiter': MAXITER, 'xtol': 1e-4, 'ftol': 1e-4})
        if res.fun < best_val:
            best_val = res.fun
            best_theta = res.x

    P_opt = -best_val
    ratio = P_opt / P_loc if P_loc > 0 else float('nan')

    # sanity check: verify the optimizer never exceeded the fair energy budget
    H_check = build_H_from_theta(best_theta, terms, n_terms, target_norm)
    actual_norm = np.linalg.norm(H_check, ord=2)
    assert abs(actual_norm - target_norm) < 1e-6, \
        f"Budget violated! target={target_norm}, actual={actual_norm}"

    results[n] = dict(P_local=P_loc, P_rand_best=P_rand_best, P_opt=P_opt, ratio=ratio)

    print(f"{n:>3} | {P_loc:>9.4f} | {P_rand_best:>18.4f} | {P_opt:>16.4f} | {ratio:>9.3f}\u00d7"
          f"   ({time.time()-t0:.0f}s)")

print("\n" + "=" * 74)
print("ANALISE -- com carregador OTIMIZADO, a vantagem coletiva aparece?")
print("=" * 74)

Ns = np.array(N_VALUES)
ratios = np.array([results[n]['ratio'] for n in N_VALUES])
print(f"\nRazoes (P_otimizado / P_local): {[f'{r:.3f}' for r in ratios]}")

if len(Ns) >= 3:
    log_N = np.log(Ns)
    log_R = np.log(ratios)
    alpha = np.polyfit(log_N, log_R, 1)[0]
    print(f"\nAjuste razao ~ N^alpha: alpha = {alpha:.3f}")
    if np.all(ratios > 1.0) and alpha > 0.05:
        print("VANTAGEM COLETIVA OTIMIZADA CONFIRMADA e CRESCENTE com N --")
        print("agora sim consistente com a literatura de vantagem tipo-SYK,")
        print("mas so aparece com controle otimizado, nao com acoplamento aleatorio.")
    elif np.all(ratios > 1.0):
        print("Vantagem coletiva otimizada existe (razao>1 em todo N testado)")
        print("mas sem tendencia clara de crescimento nesta faixa pequena de N.")
    else:
        print("Mesmo otimizado, o acoplamento entre qubits logicos nao supera")
        print("a carga local independente nesta configuracao -- resultado nulo")
        print("honesto, reportado com o mesmo peso.")
