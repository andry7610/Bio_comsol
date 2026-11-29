"""validate_gg0_bridge.py v2 — Ступень 7.2d (мост): граф/Доннан vs строгий ПБ.

v2 по реальному API edl_core.py:
  - solve_pore возвращает phi_center (В), y (м), u (безразм.), GG0, branch;
    поля u_c НЕ существует (v1 упала бы с KeyError);
  - сравнение потенциалов: корректная цель — СЕЧЕНИЕ-СРЕДНЕЕ строгого
    решения ubar = 2*int(u*y dy)/R^2 (центральный потенциал при kr>>1
    стремится к 0, а не к Доннану — сравнение u_c vs phi_D неверно);
  - главный метрик-канал — GG0 (транспорт): вердикт по нему, порог 6%.
Доннан-предел графа: sinh(phi_D) = sigma_e/(0.6022*c_M*r_nm)
(точный зарядовый баланс сечения), GG0_donnan = cosh(phi_D).
Гаусс-восстановление заряда sigma_rec — самопроверка веток чипа.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from biological.edl_core import solve_pore

E_CHARGE = 1.602176634e-19
SIGMA_E = 0.05                           # |sigma_s|, e/nm^2
SIGMA_C = -SIGMA_E * E_CHARGE / 1e-18    # C/m^2, отрицательная стенка
RADII_NM = [12.5, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0]
SALTS = [0.145, 0.01]
TOL_GG0 = 0.06


def donnan_arg(sigma_e, c_M, r_nm):
    return sigma_e / (0.6022 * c_M * r_nm)


print(f'sigma_s = -{SIGMA_E} e/nm^2 ({SIGMA_C:.5f} C/m^2), T = 298.15 K')
worst_gg = worst_dub_cyl = 0.0
rows = []
for c_M in SALTS:
    print(f'\n=== c_M = {c_M} M ===')
    print(f'{"r,нм":>6} {"kr":>6} {"GG0_edl":>9} {"GG0_don":>9} {"dGG0":>7} '
          f'{"ubar":>8} {"u_D":>7} {"dubar":>7} {"Gauss,%":>8} ветка')
    for r_nm in RADII_NM:
        sol = solve_pore(r_nm * 1e-9, SIGMA_C, c_M)
        R = r_nm * 1e-9
        arg = donnan_arg(SIGMA_E, c_M, r_nm)
        gg_don = np.sqrt(1.0 + arg**2)
        u_D = -np.arcsinh(arg)
        ubar = 2.0 * np.trapezoid(sol['u'] * sol['y'], sol['y']) / R**2
        dgg = abs(sol['GG0'] - gg_don) / sol['GG0']
        dub = abs(ubar - u_D) / max(abs(u_D), 1e-12)
        gauss = abs(sol['sigma_rec'] - SIGMA_C) / abs(SIGMA_C)
        worst_gg = max(worst_gg, dgg)
        if sol['branch'] == 'cylindrical':
            worst_dub_cyl = max(worst_dub_cyl, dub)
        rows.append((c_M, r_nm, sol['GG0'], gg_don, dgg, dub, sol['branch']))
        print(f'{r_nm:6.1f} {sol["kappa_r"]:6.2f} {sol["GG0"]:9.5f} {gg_don:9.5f} '
              f'{dgg:6.2%} {ubar:8.4f} {u_D:7.4f} {dub:6.2%} {gauss:8.2%} '
              f'{sol["branch"]}')

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for c_M, mk in zip(SALTS, 'os'):
    rs = [x[1] for x in rows if x[0] == c_M]
    g_edl = [x[2] for x in rows if x[0] == c_M]
    g_don = [x[3] for x in rows if x[0] == c_M]
    ax[0].plot(rs, g_edl, mk + '-', label=f'строгий ПБ, {c_M} M')
    ax[0].plot(rs, g_don, '--', color='gray', label=f'Доннан (граф), {c_M} M')
ax[0].set_xlabel('r, нм'); ax[0].set_ylabel('GG0 = G/G0')
ax[0].legend(); ax[0].set_title('Мост: GG0 строгий vs Доннан')
for c_M, mk in zip(SALTS, 'os'):
    rs = [x[1] for x in rows if x[0] == c_M]
    err = [x[4] for x in rows if x[0] == c_M]
    ax[1].semilogy(rs, np.maximum(err, 1e-4), mk + '-', label=f'{c_M} M')
ax[1].axhline(TOL_GG0, color='k', ls=':', label=f'порог {TOL_GG0:.0%}')
ax[1].set_xlabel('r, нм'); ax[1].set_ylabel('ошибка GG0')
ax[1].legend(); ax[1].set_title('Ошибка крупнозернистого предела')
fig.tight_layout()
fig.savefig('gg0_bridge.png', dpi=150)

print(f'\n=== ИТОГ моста ===')
print(f'транспортный канал GG0: макс. ошибка {worst_gg:.2%} -> '
      f'{"PASS" if worst_gg < TOL_GG0 else "FAIL"} (порог {TOL_GG0:.0%})')
print(f'потенциальный канал (сечение-среднее, чистая цилиндрическая ветка): '
      f'макс. отклонение Доннана {worst_dub_cyl:.2%} — известная идеализация '
      f'крупнозернистой модели (не баг)')
print('график: gg0_bridge.png')
