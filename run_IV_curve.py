"""run_IV_curve.py v2 — Ступень 7.2c: ВАХ калиброванной конической поры.

v2: исправлен тёплый старт (в solved хранится КОПИЯ c, а не объект движка),
    чистый вывод времени точки, порядок: предобуславливание -> тёплый c.
Свип V от -40 до +40 (kT/e; 40 ~ 1.03 В).
  - тёплый старт: каждая точка стартует из c ближайшей решённой;
  - адаптив dt: взрыв -> dt /= 2; точка с NaN пропускается, свип живёт;
  - авто-остановка: дрейф I за 500 шагов < 1e-5 от I_ref (масштаб свипа);
  - встроенный якорь: I(0) ~ 0.
Сетка N=2001: сеточная сходимость подтверждена сканом 7.2b (<=0.1%).
"""
import numpy as np
import csv
import time
from sg_scheme import bernoulli
from biological.calibrate import (build_physical_cone, initialize_linear_pb,
                                  sigma_s_model, lambda_graph,
                                  debye_length_nm)
from biological.diffusion import BiologicalDiffusion

U_NM = 12.5
C_REF = 0.145
L_U = 800.0 / U_NM
N = 2001
DX = L_U / (N - 1)
DT_BIG = 100.0        # |V| <= 10
DT_SMALL = 20.0       # |V| > 10
MAX_STEPS = 30000
CHECK = 500
MIN_STEPS = 1000

SWEEP = [0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 40.0]
V_LIST = sorted(set([-v for v in SWEEP] + SWEEP))
SALTS = [(0.01, -0.05), (0.145, -0.05)]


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


def run_point(V, c_M, sigma_s_phys, c_warm=None):
    """Стационарный ток при потенциале V. c_warm — копия c для тёплого старта."""
    IONS = ions_for(c_M)
    g = build_physical_cone(N=N, sigma_s=sigma_s_model(sigma_s_phys, u_nm=U_NM))
    lam = lambda_graph(u_nm=U_NM, c_ref_M=C_REF, A_tip=np.pi, dx=DX)
    dt = DT_BIG if abs(V) <= 10.0 else DT_SMALL
    while True:
        sim = BiologicalDiffusion(g, IONS, dt=dt, self_consistent=True,
                                  poisson_lambda=lam, use_newton=True,
                                  newton_max_iter=40, membrane_potential=V)
        initialize_linear_pb(sim, c_ref=IONS[0]['c0'])
        if c_warm is not None:
            sim.c[:] = c_warm          # тёплый старт ПОСЛЕ предобуславливания
        blown = False
        prev = None
        i_ref = 1e-4
        t0 = time.time()
        try:
            for s in range(1, MAX_STEPS + 1):
                sim.step()
                if not np.isfinite(sim.c).all() or np.abs(sim.c).max() > 1e8:
                    blown = True
                    break
                if s % CHECK == 0:
                    im = float(np.mean(edge_currents(sim)[1:-1]))
                    i_ref = max(i_ref, abs(im))
                    if (prev is not None and s > MIN_STEPS
                            and abs(im - prev) < 1e-5 * i_ref):
                        return sim, im, time.time() - t0
                    prev = im
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            blown = True
        if not blown:
            return sim, float(np.mean(edge_currents(sim)[1:-1])), time.time() - t0
        dt /= 2.0
        print(f'    V={V:+.0f}: взрыв на шаге {s}, dt -> {dt}')
        if dt < 0.5:
            print(f'    V={V:+.0f}: точка пропущена (адаптив исчерпан)')
            return None, np.nan, time.time() - t0


print(f'N = {N}, dx = {DX*U_NM:.2f} нм, lambda = '
      f'{lambda_graph(u_nm=U_NM, c_ref_M=C_REF, A_tip=np.pi, dx=DX):.2f}')
for c_M, ss in SALTS:
    print(f'=== c_M = {c_M} M (lambda_D = {debye_length_nm(c_M):.2f} нм), '
          f'sigma_s = {ss} e/nm^2 ===')
    fname = f'IV_c{str(c_M).replace(".", "_")}_s{str(ss).replace(".", "_")}.csv'
    solved = {}
    rows = {}
    for V in V_LIST:
        c_warm = None
        if solved:
            best = min(solved, key=lambda v: abs(v - V))
            c_warm = solved[best].copy()
        sim, I, el = run_point(V, c_M, ss, c_warm=c_warm)
        rows[V] = I
        if sim is not None:
            solved[V] = sim.c.copy()
            print(f'    V={V:+6.1f}: I = {I:+.6e}  ({el:.0f} с)')
        else:
            print(f'    V={V:+6.1f}: ПРОПУЩЕНА (NaN)')
        with open(fname, 'w', newline='') as f:
            wcsv = csv.writer(f)
            wcsv.writerow(['V_kT_per_e', 'I_model'])
            for v in V_LIST:
                if v in rows and rows[v] == rows[v]:
                    wcsv.writerow([v, rows[v]])
    print('    R(V) = |I(+V)| / |I(-V)|:')
    for v in SWEEP[1:]:
        if (v in rows and -v in rows and rows[v] == rows[v]
                and rows[-v] == rows[-v]):
            R = abs(rows[v]) / abs(rows[-v])
            print(f'      |V| = {v:5.1f}:  R = {R:.4f}')
    if rows.get(0.0, np.nan) == rows.get(0.0, np.nan):
        print(f'    якорь: I(0) = {rows[0.0]:+.2e} (должно быть ~0)')
print()
print('=== ВАХ записана в CSV по каждой соли ===')
