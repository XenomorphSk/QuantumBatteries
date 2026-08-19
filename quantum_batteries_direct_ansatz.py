"""
QUANTUM BATTERIES -- Ansatz Fisico (YY direto) para Escala Barata
=======================================================================
A otimizacao (script anterior) revelou o mecanismo: acoplamento Y_i Y_j
conecta |00...0> a |11...1> num salto direto, dentro de um subespaco
fechado de 2 niveis -- e essa e a fonte da vantagem, nao alguma estrutura
aleatoria complexa. Em vez de reotimizar as custosas otimizacoes Powell
em alta dimensao para cada N (proibitivo para N>=5), usamos esse insight
para construir um ansatz analitico direto:

    H_direto = sum_{i<j} Y_i Y_j   (normalizado para norma espectral = N,
                                     mesmo orcamento do carregador local)

Isso e' MUITO mais barato (nenhuma otimizacao, so uma avaliacao por N) e
permite escalar ate N=8 facilmente. Primeiro validamos que reproduz (ou
supera) o resultado otimizado em N=2,3,4 antes de confiar nele para N maior.
"""

import numpy as np

I2 = np.eye(2, dtype=complex)
Y1 = np.array([[0, -1j], [1j, 0]], dtype=complex)

def embed(op, pos, n):
    full = np.array([[1]], dtype=complex)
    for i in range(n):
        full = np.kron(full, op if i == pos else I2)
    return full

def build_Y_ops(n):
    return [embed(Y1, i, n) for i in range(n)]

def battery_hamiltonian(Ys, n):
    # Z_i = -i * (nothing) -- need Z separately; rebuild Z ops directly
    Z1 = np.array([[1, 0], [0, -1]], dtype=complex)
    Zs = [embed(Z1, i, n) for i in range(n)]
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

def direct_YY_charger(Ys, n, target_norm):
    dim = Ys[0].shape[0]
    H = np.zeros((dim, dim), dtype=complex)
    for i in range(n):
        for j in range(i + 1, n):
            H += Ys[i] @ Ys[j]
    raw_norm = np.linalg.norm(H, ord=2)
    return H * (target_norm / raw_norm)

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

N_VALUES = [2, 3, 4, 5, 6, 7, 8]
t_grid = np.linspace(0, 15, 601)

print("Validacao contra resultado otimizado (N=2,3,4):")
print("  N=2: otimizado deu 2.500 (razao 13.75x) -- comparar abaixo")
print("  N=3: otimizado deu 3.333 (razao 12.22x)")
print("  N=4: otimizado deu 4.000 (razao 11.00x)\n")

print(f"{'N':>3} | {'P_local':>9} | {'P_direto (ansatz YY)':>20} | {'razao':>8}")
print("-" * 55)

results = {}
for n in N_VALUES:
    Ys = build_Y_ops(n)
    H_bat = battery_hamiltonian(Ys, n)
    dim = 2 ** n
    psi0 = np.zeros(dim, dtype=complex)
    psi0[0] = 1.0

    H_loc = local_charger(Ys)
    target_norm = np.linalg.norm(H_loc, ord=2)
    erg_loc = evolve_ergotropy(H_loc, psi0, H_bat, t_grid)
    P_loc = peak_power(erg_loc, t_grid)

    H_direct = direct_YY_charger(Ys, n, target_norm)
    erg_direct = evolve_ergotropy(H_direct, psi0, H_bat, t_grid)
    P_direct = peak_power(erg_direct, t_grid)

    ratio = P_direct / P_loc if P_loc > 0 else float('nan')
    results[n] = dict(P_local=P_loc, P_direct=P_direct, ratio=ratio)
    print(f"{n:>3} | {P_loc:>9.4f} | {P_direct:>20.4f} | {ratio:>7.3f}\u00d7")

print("\n" + "=" * 55)
print("ANALISE DE ESCALA -- ansatz YY direto")
print("=" * 55)

Ns = np.array(N_VALUES)
ratios = np.array([results[n]['ratio'] for n in N_VALUES])
log_N = np.log(Ns)
log_R = np.log(ratios)
alpha = np.polyfit(log_N, log_R, 1)[0]
print(f"\nRazoes: {[f'{r:.3f}' for r in ratios]}")
print(f"Ajuste razao ~ N^alpha: alpha = {alpha:.3f}")

if alpha > 0.1:
    print("\nVANTAGEM CRESCE com N -- assinatura de escala tipo-SYK confirmada")
    print("com o ansatz fisico direto (nao apenas em otimizacao pontual).")
elif alpha < -0.1:
    print("\nVantagem DIMINUI com N mesmo com o ansatz direto -- reportado")
    print("honestamente. O mecanismo de 'salto direto' pode perder forca")
    print("relativa conforme mais qubits precisam ser conectados simultaneamente.")
else:
    print("\nVantagem aproximadamente CONSTANTE com N (nem cresce nem cai muito)")
    print("-- ainda uma vantagem real e grande, mas sem assinatura clara de escala.")
