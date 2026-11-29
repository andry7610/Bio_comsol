"""edl_core.py — двойной электрический слой (Ступень 7.2a).

Гибридный решатель Пуассона-Больцмана для заряженной нанопоры:
  - kappa*r > 12  -> планарный предел: точная аналитика Гуи-Чепмена,
    поправка кривизны O(1/(kappa r)) (видна в Gauss-проверке);
  - kappa*r <= 12 -> точное решение в цилиндре: стрельба от центра
    с бисекцией по u_c (событийная защита от расходимости пробных u_c),
    квадратуры на степенной сетке со сгущением у стенки.

Стрельба наружу устойчива именно в перекрытом режиме: рост решения
I0(kappa r) <= e^12 ~ 1.6e5, а не e^52 — потому прямая стрельба умирает
на высоких концентрациях, а здесь работает.

Константы: CODATA-2022 (источник — Слой Фактов Aletheia-GAK).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# --- CODATA-2022 (Слой Фактов Aletheia-GAK, seed_db.py) ---
F_C = 96485.33212          # C/mol
R_GAS = 8.314462618        # J/(mol*K)
K_B = 1.380649e-23         # J/K
E_CHARGE = 1.602176634e-19 # C
N_A = 6.02214076e23        # 1/mol
EPS0 = 8.8541878128e-12    # F/m
EPS_R_WATER_298 = 78.3553  # вода, 298.15 K

KAPPA_R_SWITCH = 12.0      # граница гибрида
U_DIVERGE = 200.0          # порог события расходимости


def _dielectric(T):
    return EPS_R_WATER_298 * EPS0


def _n0(c_M):
    """Числовая плотность ионов каждого сорта, м^-3 (c_M в моль/л)."""
    return c_M * 1000.0 * N_A


def debye_length(c_M, T=298.15):
    """Дебаевская длина, м. Якоря: 0.304 нм @ 1 М, 9.61 нм @ 1 мМ."""
    return np.sqrt(_dielectric(T) * K_B * T /
                   (2.0 * E_CHARGE**2 * _n0(c_M)))


def kappa(c_M, T=298.15):
    return 1.0 / debye_length(c_M, T)


def _u_s_of(sigma_s, c_M, T):
    """Безразмерный потенциал стенки: sigma = sqrt(8 eps eps0 n0 kT) sinh(u_s/2)."""
    A = np.sqrt(8.0 * _dielectric(T) * _n0(c_M) * K_B * T)
    return 2.0 * np.arcsinh(sigma_s / A)


def surface_potential(sigma_s, c_M, T=298.15):
    """Потенциал стенки, В (планарный Гуи-Чепмен, без линеаризации)."""
    return (K_B * T / E_CHARGE) * _u_s_of(sigma_s, c_M, T)


def _cluster_near_hi(a, b, n, p=6.0):
    """Сетка [a, b], сгущённая к стенке (точке b) — запрос Лога:
    восстановление заряда по Гауссу сразу лучше 0.5%."""
    s = np.linspace(0.0, 1.0, n)
    return b - (b - a) * (1.0 - s) ** p


def _planar_u(y_w, u_s, kap):
    """Точный профиль Гуи-Чепмена; y_w — расстояние от стенки."""
    if u_s == 0.0:
        return np.zeros_like(np.asarray(y_w, dtype=float))
    gamma = np.tanh(u_s / 4.0)
    return 4.0 * np.arctanh(gamma * np.exp(-kap * y_w))


def _planar_solution(sigma_s, c_M, T, R, n=800):
    kap = kappa(c_M, T)
    u_s = _u_s_of(sigma_s, c_M, T)
    y = _cluster_near_hi(0.0, R, n, p=8.0)   # от центра к стенке (y=R)
    u = _planar_u(R - y, u_s, kap)
    S1 = np.trapezoid(np.cosh(u) * y, y)      # int cosh(u) y dy
    S2 = np.trapezoid(np.sinh(u) * y, y)
    return {"kappa": kap, "kappa_r": kap * R, "u_s": u_s,
            "phi_s": (K_B * T / E_CHARGE) * u_s,
            "phi_center": (K_B * T / E_CHARGE) * u[0],
            "y": y, "u": u,
            "GG0": 2.0 * S1 / R**2,
            "sigma_rec": 2.0 * E_CHARGE * _n0(c_M) * S2 / R,
            "branch": "planar"}


def _cyl_shoot(kap, R, u_s, sigma_s, T, n=800):
    kr = kap * R
    target = (E_CHARGE * sigma_s) / (K_B * T * _dielectric(T) * kap)

    def integrate(u_c, dense=False):
        rho0 = 1e-6
        u0 = u_c + 0.25 * np.sinh(u_c) * rho0**2   # ряд у центра
        d0 = 0.5 * np.sinh(u_c) * rho0

        def hit(rho, v):
            return abs(v[0]) - U_DIVERGE
        hit.terminal = True
        hit.direction = 0

        sol = solve_ivp(lambda r, v: [v[1], np.sinh(v[0]) - v[1] / r],
                        (rho0, kr), [u0, d0], events=hit,
                        rtol=1e-9, atol=1e-11, dense_output=dense)
        diverged = len(sol.t_events[0]) > 0
        if dense:
            if diverged:
                raise RuntimeError("diverged")
            return sol.y[1, -1], sol.sol
        if diverged:
            # расходимость пробника: насыщаем невязку со знаком наклона
            return -1e10 if sol.y[1, -1] < 0 else 1e10
        return sol.y[1, -1]

    def resid(u_c):
        return integrate(u_c) - target

    lo, hi = (u_s, 0.0) if sigma_s < 0 else (0.0, u_s)
    r_lo, r_hi = resid(lo), resid(hi)
    if r_lo * r_hi > 0:
        span = max(abs(u_s), 1.0)
        if r_lo * resid(lo - span) < 0:
            lo -= span
        elif r_hi * resid(hi + span) < 0:
            hi += span
        else:
            raise RuntimeError("бисекция: скобка не найдена")
    u_c = brentq(resid, lo, hi, xtol=1e-12, rtol=1e-14, maxiter=100)
    du_kr, dense = integrate(u_c, dense=True)
    rho = _cluster_near_hi(1e-6, kr, n, p=4.0)
    u = dense(rho)[0]
    S1 = np.trapezoid(np.cosh(u) * rho, rho) / kap**2   # int cosh(u) y dy
    S2 = np.trapezoid(np.sinh(u) * rho, rho) / kap**2
    return u_c, rho, u, S1, S2


def _cylindrical_solution(sigma_s, c_M, T, R, n=800):
    kap = kappa(c_M, T)
    u_s = _u_s_of(sigma_s, c_M, T)
    u_c, rho, u, S1, S2 = _cyl_shoot(kap, R, u_s, sigma_s, T, n=n)
    return {"kappa": kap, "kappa_r": kap * R, "u_s": u_s,
            "phi_s": (K_B * T / E_CHARGE) * u_s,
            "phi_center": (K_B * T / E_CHARGE) * u_c,
            "y": rho / kap, "u": u,
            "GG0": 2.0 * S1 / R**2,
            "sigma_rec": 2.0 * E_CHARGE * _n0(c_M) * S2 / R,
            "branch": "cylindrical"}


def solve_pore(r_pore_m, sigma_s, c_M, T=298.15, n=800):
    """Главная точка входа Ступени 7.2a.

    r_pore_m : радиус поры, м
    sigma_s  : поверхностный заряд стенки, Кл/м^2 (со знаком)
    c_M      : объёмная концентрация 1:1 электролита, моль/л
    T        : температура, К

    Возвращает dict: kappa, kappa_r, phi_s, phi_center,
    y (м, от центра), u (= e*phi/kT), GG0 (= G/G0), sigma_rec, branch.
    """
    R = float(r_pore_m)
    if R <= 0:
        raise ValueError("r_pore_m must be positive")
    if sigma_s == 0.0:
        kap = kappa(c_M, T)
        return {"kappa": kap, "kappa_r": kap * R, "u_s": 0.0, "phi_s": 0.0,
                "phi_center": 0.0, "y": np.linspace(0, R, n),
                "u": np.zeros(n), "GG0": 1.0, "sigma_rec": 0.0,
                "branch": "neutral"}
    if kappa(c_M, T) * R > KAPPA_R_SWITCH:
        return _planar_solution(sigma_s, c_M, T, R, n=n)
    return _cylindrical_solution(sigma_s, c_M, T, R, n=n)


def conductance_ratio(r_pore_m, sigma_s, c_M, T=298.15):
    """G/G0 — множитель эффективной проводимости поры от ДЭС."""
    return solve_pore(r_pore_m, sigma_s, c_M, T)["GG0"]
