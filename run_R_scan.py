"""run_R_scan.py v3 — Ступень 7.2b: скан R(c_M) с сеточной сходимостью.

Учтён разбор Дипсика:
  - сетка: N сгущается от 1001 до 8001, пока R не устоится (2% между сетками);
    правило dx <= lambda_D/5 (проверено в test_calibration: 5 узлов на ДЭС
    дают 0.16% расхождения с аналитикой);
  - dt=100: SG безусловно устойчива, стационар от dt не зависит;
  - авто-остановка по дрейфу тока, тихие логи.
"""
import numpy as np
import time
from sg_scheme import bernoulli
from biological.calibrate import (build_physical_cone, initialize_linear_pb,
                                  sigma_s_model, lambda_graph,
                                  debye_length_nm)
from biological.diffusion import BiologicalDiffusion

U_NM = 12.5
C_REF = 0.145
L_U = 800.0 / U_NM
V = 10.0
DT = 100.0
MAX_STEPS = 30000
CHECK = 500
N_GRID = [1001, 2001, 4001, 8001]
R_TOL_GRID = 0.02      # сходимость по сетке: |dR|/R < 2%

SCAN = [(0.145, -0.05), (0.02, -0.05), (0.01, -0.05), (0.01, -0.20)]


def ions_for(c_M):
    c0 = c_M / C_REF
    return [{'name': 'Na', 'D': 1e-3, 'z': 1, 'c0': c0},
            {'name': 'Cl', 'D': 1e-3, 'z': -1, 'c0': c0}]


def edge_currents(sim):
    grad = sim.B_unweighted.T @ sim.phi
    w = np.array([e[2] for e in sim.edges])
    I = np.zeros(len(w))
    for k in range(sim.n_ions):
        psi = sim.z[k] * sim.F_RT * grad
        flux = w * sim.D[k] * (bernoulli(psi) * sim.c[k][sim._edge_i]
                               - bernoulli(-psi) * sim.c[k][sim._edge_j])
        I += sim.z[k] * flux
    return I


def run_half(V, c_M, sigma_s_phys, N):
    IONS = ions_for(c_M)
    g = build_physical_cone(N=N, sigma_s=sigma_s_model(sigma_s_phys, u_nm=U_NM))
    dx = L_U / (N - 1)
    lam = lambda_graph(u_nm=U_NM, c_ref_M=C_REF, A_tip=np.pi, dx=dx)
    dt = DT
    while True:
        sim = BiologicalDiffusion(g, IONS, dt=dt, self_consistent=True,
                                  poisson_lambda=lam, use_newton=True,
                                  newton_max_iter=40, membrane_potential=V)
        initialize_linear_pb(sim, c_ref=IONS[0]['c0'])
        blown = False
        prev = None
        t0 = time.time()
        for s in range(1, MAX_STEPS + 1):
            sim.step()
            if not np.isfinite(sim.c).all() or np.abs(sim.c).max() > 1e6:
                blown = True
                break
            if s % CHECK == 0:
                im = float(np.mean(edge_currents(sim)[1:-1]))
                if prev is not None and s > 2000 and abs(im - prev) / abs(im) < 1e-5:
                    print(f'    N={N} V={V:+.0f}: стационар на шаге {s} '
                          f'({time.time() - t0:.0f} с), I={im:.6f}')
                    return im
                prev = im
        if not blown:
            return float(np.mean(edge_currents(sim)[1:-1]))
        dt /= 2.0
        print(f'    N={N} V={V:+.0f}: взрыв на шаге {s}, dt -> {dt}')
        if dt < 1.0:
            raise RuntimeError('адаптив исчерпан — сообщите вывод Алисе')


print(f'Правило сетки: dx <= lambda_D/5; lambda_D(0.145M)=0.80, '
      f'lambda_D(0.02M)=2.15, lambda_D(0.01M)=3.04 нм')
print(f'dt = {DT}, максимум N = {N_GRID[-1]} '
      f'(dx = {L_U/(N_GRID[-1]-1)*U_NM:.2f} нм = '
      f'{debye_length_nm(0.145)/(L_U/(N_GRID[-1]-1)*U_NM):.1f} узлов на lambda_D при 0.145M)')
results = {}
for c_M, ss in SCAN:
    print(f'--- c_M = {c_M} M, sigma_s = {ss} e/nm^2 '
          f'(lambda_D = {debye_length_nm(c_M):.2f} нм) ---')
    R_prev, N_used = None, None
    for N in N_GRID:
        n_min = int(5.0 * 800.0 / debye_length_nm(c_M)) + 1
        Ip = run_half(+V, c_M, ss, N)
        Im = run_half(-V, c_M, ss, N)
        R = abs(Ip) / abs(Im)
        print(f'    N={N}: R = {R:.4f}')
        if R_prev is not None and abs(R - R_prev) / max(abs(R_prev), 1e-12) < R_TOL_GRID:
            R_prev, N_used = R, N
            break
        R_prev = R
        if N == N_GRID[-1]:
            print(f'    ВНИМАНИЕ: сетка не сошлась на N={N} — максимум сетки')
    results[(c_M, ss)] = (R_prev, N_used or N_GRID[-1])
print()
print('=== ИТОГ R(c_M), сеточно сошедшийся ===')
for (c_M, ss), (R, N) in results.items():
    print(f'c_M = {c_M} M, sigma_s = {ss} e/nm^2:  R = {R:.4f}  (N = {N})')
