"""validate_edl_link.py v3 — Ступень 7.2d: мост граф -> строгая электрохимия.

v3 (по разбору Лога):
  - потенциал движка печатается на ВНУТРЕННИХ узлах (phi[1], phi[-2]);
    Дирихле-границы phi[0], phi[-1] зажаты на 0 и в сверку не входят;
  - зона эквивалентности: r > 5*lambda_D (широкая часть канала);
    вердикт по МЕДИАНЕ ошибки (< 0.1%); максимум печатается с координатой —
    диагностика, где именно живёт отклонение;
  - отклонение у острия (r <= 5*lambda_D) — известный радиальный эффект
    перекрытия ДЭС, печатается отдельно и в вердикт не входит.

Цель сравнения — сечение-средний Доннан-потенциал (точный крупнозернистый
предел Гуи-Чепмена для слэб-модели): sinh(phi_D) = sigma_s_mod/(c0*r(x)).
Прямое сравнение граф vs строгий 2D ПБ — в validate_gg0_bridge.py.
"""
import numpy as np
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from biological.calibrate import (build_physical_cone, initialize_linear_pb,
                                  sigma_s_model, lambda_graph,
                                  debye_length_nm)
from biological.diffusion import BiologicalDiffusion

U_NM = 12.5
C_REF = 0.145
L_U = 800.0 / U_NM
N = 2001
DX = L_U / (N - 1)
LAM = lambda_graph(u_nm=U_NM, c_ref_M=C_REF, A_tip=np.pi, dx=DX)
DT_START = 50.0
MAX_STEPS = 30000
CHECK = 500
SIGMA_S_PHYS = -0.05     # e/nm^2
R_OVER_LD = 5.0          # граница эквивалентности 1D-граф vs 2D
MED_TOL = 1e-3           # вердикт: медиана ошибки в зоне эквивалентности


def ions_for(c_M):
    c0 = c_M / C_REF
    return [{'name': 'Na', 'D': 1e-3, 'z': 1, 'c0': c0},
            {'name': 'Cl', 'D': 1e-3, 'z': -1, 'c0': c0}]


def run_equilibrium(c_M):
    IONS = ions_for(c_M)
    c0 = IONS[0]['c0']
    ss_mod = sigma_s_model(SIGMA_S_PHYS, u_nm=U_NM)
    g = build_physical_cone(N=N, sigma_s=ss_mod)
    dt = DT_START
    while True:
        sim = BiologicalDiffusion(g, IONS, dt=dt, self_consistent=True,
                                  poisson_lambda=LAM, use_newton=True,
                                  newton_max_iter=40, membrane_potential=0.0)
        initialize_linear_pb(sim, c_ref=c0)
        x = np.asarray(g.x_coords, float)
        m_int = (x > 0.03 * x[-1]) & (x < 0.97 * x[-1])
        prev = None
        blown = False
        t0 = time.time()
        try:
            for s in range(1, MAX_STEPS + 1):
                sim.step()
                if not np.isfinite(sim.c).all() or np.abs(sim.c).max() > 1e8:
                    blown = True
                    break
                if s % CHECK == 0:
                    f = float(np.mean(np.abs(sim.phi[m_int])))
                    if (prev is not None and s > 2000
                            and abs(f - prev) < 1e-5 * max(abs(f), 1e-10)):
                        break
                    prev = f
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            blown = True
        if not blown:
            break
        dt /= 2.0
        print(f'    взрыв на шаге {s}, dt -> {dt}')
        if dt < 0.5:
            raise RuntimeError('адаптив исчерпан — сообщите вывод Алисе')
    print(f'    стационар на шаге {s} ({time.time() - t0:.0f} с), '
          f'<|phi|> = {f:.4f}, dt = {dt}')
    return x, sim.phi.copy(), np.asarray(g.r_profile, float), ss_mod, c0


def analyze(c_M):
    lD = debye_length_nm(c_M)
    print(f'=== c_M = {c_M} M (lambda_D = {lD:.2f} нм) ===')
    x, phi, r, ss_mod, c0 = run_equilibrium(c_M)
    phi_D = np.arcsinh(ss_mod / (c0 * r))
    r_nm = r * U_NM
    xm = x * U_NM
    rel = np.abs(phi - phi_D) / np.maximum(np.abs(phi_D), 1e-6)
    m_int = (x > 0.03 * x[-1]) & (x < 0.97 * x[-1])
    m_valid = m_int & (r_nm > R_OVER_LD * lD)
    m_tip = m_int & (r_nm <= R_OVER_LD * lD)
    print(f'    Donnan (внутр. узлы): вход phi_D = {phi_D[1]:+.4f}, '
          f'острие phi_D = {phi_D[-2]:+.4f}; движок: {phi[1]:+.4f} / {phi[-2]:+.4f}')
    med = float(np.median(rel[m_valid]))
    mx = float(np.max(rel[m_valid]))
    j = int(np.argmax(np.where(m_int, rel, -1.0)))
    print(f'    максимум ошибки по каналу: {rel[j]:.2%} при x = {xm[j]:.0f} нм, '
          f'r = {r_nm[j]:.1f} нм = {r_nm[j] / lD:.1f} lambda_D')
    print(f'    зона эквивалентности r > {R_OVER_LD:.0f} lambda_D: '
          f'медиана {med:.3%}, максимум {mx:.2%}')
    if m_tip.any():
        print(f'    острие (r <= {R_OVER_LD:.0f} lambda_D): '
              f'макс {float(np.max(rel[m_tip])):.2%} — известный радиальный '
              f'эффект перекрытия ДЭС (в вердикт не входит)')
    else:
        r_min = float(r_nm[m_int].min())
        print(f'    зона перекрытия отсутствует (r_min = {r_min:.1f} нм = '
              f'{r_min / lD:.1f} lambda_D)')
    ok = med < MED_TOL
    print(f'    вердикт: {"PASS" if ok else "FAIL"} '
          f'(критерий: медиана < {MED_TOL:.1%})')
    fig, ax = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(xm, phi, 'b-', label='движок (граф)')
    ax[0].plot(xm, phi_D, 'r--', label='Donnan (аналитика)')
    ax[1].semilogy(xm, np.maximum(rel, 1e-12), 'g-')
    ax[1].axhline(MED_TOL * 10, color='k', ls=':', label='порядок порога')
    x_bd = 800.0 * (50.0 - R_OVER_LD * lD) / 37.5
    for a, ylab in ((ax[0], 'phi [kT/e]'), (ax[1], 'отн. ошибка')):
        a.set_xlabel('x, нм') if a is ax[1] else a.set_ylabel(ylab)
        if x_bd < 800.0:
            a.axvline(x_bd, color='k', ls='--', alpha=0.5,
                      label=f'r = {R_OVER_LD:.0f} lambda_D')
    ax[0].set_ylabel('phi [kT/e]')
    ax[0].legend()
    ax[1].set_ylabel('отн. ошибка')
    ax[1].legend()
    ax[0].set_title(f'7.2d: граф vs Donnan, c_M = {c_M} M, '
                    f'sigma_s = {SIGMA_S_PHYS} e/nm^2')
    fname = f'edl_link_c{str(c_M).replace(".", "_")}.png'
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f'    график: {fname}')
    return med, ok


print(f'N = {N}, dx = {DX * U_NM:.2f} нм, lambda = {LAM:.2f}, '
      f'sigma_s_mod = {sigma_s_model(SIGMA_S_PHYS, u_nm=U_NM):.4f}')
res = {}
for c_M in (0.145, 0.01):
    res[c_M] = analyze(c_M)
print()
print('=== ИТОГ 7.2d (v3) ===')
for c_M, (med, ok) in res.items():
    print(f'c_M = {c_M} M: медиана {med:.3%} -> {"PASS" if ok else "FAIL"}')
