"""run_R_physical.py — Ступень 7.2b: замер R в калиброванной физической точке.

Конус 50 -> 12.5 нм, длина 800 нм, sigma_s = -0.05 e/нм^2, 0.145 M.
Адаптив по dt: если шаг взорвался (NaN/|c|>1e6) — dt режется вдвое,
прогон перезапускается с предобуславливанием.
"""
import numpy as np
import time
from sg_scheme import bernoulli
from biological.calibrate import (build_physical_cone, initialize_linear_pb,
                                  sigma_s_model, lambda_graph)
from biological.diffusion import BiologicalDiffusion

IONS = [{'name': 'Na', 'D': 1e-3, 'z': 1, 'c0': 1.0},
        {'name': 'Cl', 'D': 1e-3, 'z': -1, 'c0': 1.0}]
U_NM = 12.5
C_REF = 0.145
N = 1001


def edge_currents(sim):
    grad = sim.B_unweighted.T @ sim.phi
    w = np.array([e[2] for e in sim.edges])     # веса — в sim.edges
    I = np.zeros(len(w))
    for k in range(sim.n_ions):
        psi = sim.z[k] * sim.F_RT * grad
        flux = w * sim.D[k] * (bernoulli(psi) * sim.c[k][sim._edge_i]
                               - bernoulli(-psi) * sim.c[k][sim._edge_j])
        I += sim.z[k] * flux
    return I


def run_half(V, sigma_s_phys=-0.05, dt_start=2.0, total_time=1000.0):
    g = build_physical_cone(N=N, sigma_s=sigma_s_model(sigma_s_phys, u_nm=U_NM))
    L_u = 800.0 / U_NM
    dx = L_u / (N - 1)
    lam = lambda_graph(u_nm=U_NM, c_ref_M=C_REF, A_tip=np.pi, dx=dx)
    dt = dt_start
    while True:
        sim = BiologicalDiffusion(g, IONS, dt=dt, self_consistent=True,
                                  poisson_lambda=lam, use_newton=True,
                                  newton_max_iter=40, membrane_potential=V)
        initialize_linear_pb(sim)
        n_steps = max(1, int(total_time / dt))
        blown = False
        prev = None
        t0 = time.time()
        for s in range(n_steps):
            sim.step()
            if not np.isfinite(sim.c).all() or np.abs(sim.c).max() > 1e6:
                blown = True
                break
            if s % 100 == 0:
                im = float(np.mean(edge_currents(sim)[1:-1]))
                rel = '' if prev is None else ', dI=%.1e' % (abs(im - prev) / abs(im))
                prev = im
                print(f'  V={V:+.1f} dt={dt} шаг {s}/{n_steps}: I={im:.6f}{rel}')
            if prev is not None and s > 100:
                im = float(np.mean(edge_currents(sim)[1:-1]))
                if abs(im - prev) / abs(im) < 1e-5:
                    break
                prev = im
        if not blown:
            print(f'  V={V:+.1f}: сошлось за {s} шагов ({time.time()-t0:.0f} c)')
            return float(np.mean(edge_currents(sim)[1:-1]))
        dt /= 2.0
        print(f'  V={V:+.1f}: взрыв на шаге {s}, dt -> {dt}')
        if dt < 0.01:
            raise RuntimeError('адаптив исчерпан: сообщите вывод Алисе')


print('N =', N, ', lambda_D = 0.8 нм, dx = 0.8 нм (1 узел на ДЭС)')
Ip = run_half(+10.0)
print('I(+10) =', Ip)
Im = run_half(-10.0)
print('I(-10) =', Im)
print('R_calibrated =', abs(Ip) / abs(Im))
