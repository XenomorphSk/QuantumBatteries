"""
QUANTUM BATTERIES -- Escala com N (Vantagem Coletiva vs Numero de Corpos)
=============================================================================
Justificativa da reducao computacional (nao e' aproximacao, e' exata):
Ja provamos (N=1, N=2) que qualquer Hamiltoniano construido SOMENTE a
partir de operadores logicos (X_L, Y_L, Z_L de cada bloco) comuta com
todos os estabilizadores e portanto preserva o subespaco de codigo
conjunto exatamente. Operadores logicos de blocos [[5,1,3]] distintos
satisfazem a MESMA algebra de Pauli que qubits abstratos comuns
(X_L^2=I, {X_L,Z_L}=0, etc, por construcao do codigo). Logo a dinamica
inteira, restrita ao subespaco de codigo, e ISOMORFA a N qubits comuns
de dimensao 2^N -- nao precisamos simular os 2^(5N) qubits fisicos.// # NOSSA
Isso permite escalar de N=2 ate N=8+ sem custo computacional proibitivo.

Pergunta: a vantagem de carga coletiva (acoplamento entre qubits logicos
vs carga independente) CRESCE com N, como a literatura de baterias SYK
preve (potencia ~ sqrt(N) ou melhor para operacoes globais)?
"""

import numpy as np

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

def normalize_spectral(H, target_norm=1.0):
    return H * (target_norm / np.linalg.norm(H, ord=2))

def battery_hamiltonian(Zs, n):
    dim = 2 ** n
    H = np.zeros((dim, dim), dtype=complex)
    for Zi in Zs:
        H += (np.eye(dim) - Zi) / 2
    return H

def local_charger(Ys):
    """Fixed per-term coupling strength h=1 (NOT normalized by total spectral
    norm, which scales as N for a sum of N commuting terms and would unfairly
    weaken this charger as N grows -- see write-up for why this matters)."""
    dim = Ys[0].shape[0]
    H = np.zeros((dim, dim), dtype=complex)
    for Yi in Ys:
        H += 1.0 * Yi
    return H

def entangling_charger(Xs, Ys, Zs, n, seed):
    """Fixed per-term coupling scale (J ~ N(0,1) per pair-Pauli term), with
    an overall 1/sqrt(n_terms) normalization -- the standard SYK-model
    convention for keeping the ENERGY SCALE per particle comparable as the
    number of terms grows with N, rather than normalizing the total operator
    norm to an arbitrary fixed constant regardless of how many terms it's
    built from."""
    r = np.random.default_rng(seed)
    dim = 2 ** n
    H = np.zeros((dim, dim), dtype=complex)
    P_ops = [Xs, Ys, Zs]
    n_terms = 0
    for i in range(n):
        for j in range(i + 1, n):
            for Pi_list in P_ops:
                for Pj_list in P_ops:
                    J = r.normal(0, 1)
                    H += J * (Pi_list[i] @ Pj_list[j])
                    n_terms += 1
    return H / np.sqrt(n_terms)

def evolve_ergotropy(H, psi0, H_battery, t_grid):
    evals, evecs = np.linalg.eigh(H)
    c = evecs.conj().T @ psi0
    ergs = np.zeros(len(t_grid))
    for k, t in enumerate(t_grid):
        phase = np.exp(-1j * evals * t)
        psi_t = evecs @ (phase * c)
        ergs[k] = np.real(np.vdot(psi_t, H_battery @ psi_t))  # E_ground=0 exactly
    return ergs

def peak_power(ergs, t_grid):
    """Average charging power to the FIRST peak: W_peak / t_peak.
    More robust than first-passage-time-to-fixed-target, which is highly
    sensitive to oscillation noise right at the threshold in a small,
    closed (non-dissipative) system -- a single unlucky near-miss can
    swing the crossing time by a large factor. Peak power is the metric
    actually used in the quantum-battery literature (e.g. Rossini et al.
    2020, Campaioli et al. 2017) and averages out this instability better."""
    idx_peak = np.argmax(ergs)
    t_peak = t_grid[idx_peak]
    W_peak = ergs[idx_peak]
    if t_peak == 0:
        return 0.0
    return W_peak / t_peak

def time_to_target(ergs, t_grid, target):
    idx = np.argmax(ergs >= target)
    if ergs[idx] < target:
        return None
    return t_grid[idx]

N_VALUES = [2, 3, 4, 5, 6, 7, 8]
N_SEEDS = 25  # increased substantially -- N_SEEDS=5 gave contradictory
              # results between two runs at N=2, indicating the metric/
              # sample size combination was too noisy to trust
t_grid = np.linspace(0, 20, 401)  # finer grid too, for better peak resolution

results = {}

print(f"{'N':>3} | {'P_local':>9} | {'P_entangling (mean\u00b1SEM)':>26} | {'ratio (ent/local)':>18}")
print("-" * 70)

for n in N_VALUES:
    Xs, Ys, Zs = build_logical_ops(n)
    dim = 2 ** n
    H_bat = battery_hamiltonian(Zs, n)
    psi0 = np.zeros(dim, dtype=complex)
    psi0[0] = 1.0

    H_loc = local_charger(Ys)
    erg_loc = evolve_ergotropy(H_loc, psi0, H_bat, t_grid)
    P_loc = peak_power(erg_loc, t_grid)

    P_ents = []
    for s in range(N_SEEDS):
        H_ent = entangling_charger(Xs, Ys, Zs, n, seed=5000 + n * 100 + s)
        erg_ent = evolve_ergotropy(H_ent, psi0, H_bat, t_grid)
        P_ents.append(peak_power(erg_ent, t_grid))
    P_ents = np.array(P_ents)

    P_ent_mean = P_ents.mean()
    P_ent_sem = P_ents.std() / np.sqrt(len(P_ents))  # standard error of the mean
    ratio = P_ent_mean / P_loc if P_loc > 0 else float('nan')

    results[n] = dict(P_local=P_loc, P_ent_mean=P_ent_mean, P_ent_sem=P_ent_sem, ratio=ratio)

    print(f"{n:>3} | {P_loc:>9.4f} | {P_ent_mean:>9.4f} \u00b1 {P_ent_sem:>6.4f}"
          f"{'':>10} | {ratio:>17.3f}\u00d7")

print("\n" + "=" * 70)
print("ANALISE DE ESCALA -- a POTENCIA de carga coletiva cresce com N?")
print("=" * 70)

Ns = np.array(N_VALUES)
ratios = np.array([results[n]['ratio'] for n in N_VALUES])

log_N = np.log(Ns)
log_R = np.log(ratios)
coeffs = np.polyfit(log_N, log_R, 1)
alpha = coeffs[0]
print(f"\nAjuste (ratio de potencia) ~ N^alpha: alpha = {alpha:.3f}")
if alpha > 0.1:
    print(f"A vantagem coletiva CRESCE com N (expoente {alpha:.2f}) -- consistente")
    print(f"com vantagem de escala tipo-SYK (literatura tipicamente reporta")
    print(f"alpha~0.5 para acoplamento all-to-all aleatorio).")
elif alpha < -0.1:
    print(f"A vantagem coletiva DIMINUI com N (expoente {alpha:.2f}) nesta")
    print(f"configuracao -- reportado honestamente, mesmo sendo o oposto do")
    print(f"esperado pela intuicao da literatura.")
else:
    print(f"Sem tendencia clara de escala nesta faixa de N -- resultado nulo,")
    print(f"reportado com o mesmo peso que um resultado positivo teria.")

print(f"\nN testados: {list(Ns)}")
print(f"Ratios (potencia entrelacador / potencia local): {[f'{r:.3f}' for r in ratios]}")
