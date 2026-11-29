
"""biological/rectifier.py — Ступень 7.2a: конусная пора + ДЭС-проводимость.

Наследник Chip2D. Ничего в решателе не трогает: меняются только
геометрическая маска поры (r(x) — линейный конус) и поле проводимости
sigma_eff(x) = sigma_bulk * GG0(r(x)) внутри поры.

Ключевой якорь: омический режим ЛИНЕЕН, поэтому при любой геометрии
и любом заряде R = |I(+V)|/|I(-V)| = 1.0 в точности. Настоящее
выпрямление R > 1 живёт в BiologicalDiffusion (Ступень 7.2b) —
здесь мы доказываем границу применимости омической модели.

Версия: v0.7.1 (фикс: автоматическое решение потенциала в конструкторе)
  - в __init__ после super().__init__(**kwargs) вызывается self.solve_phi():
    pore_current() обязан работать сразу после создания объекта
    (как в test_edl_chip.py). Раньше solve_phi() вызывался только
    в _solve_I/measure_rectification, и прямой вызов pore_current()
    падал с TypeError: 'NoneType' object is not subscriptable.
"""
import numpy as np

try:
    from biological.edl_core import conductance_ratio
except ImportError:
    from edl_core import conductance_ratio

from biological.chip2d import Chip2D


class RectifyingChip2D(Chip2D):
    def __init__(self, r_left_nm=None, r_right_nm=None,
                 sigma_s=0.0, edl=True, **kwargs):
        r0 = kwargs.get("r_pore_nm", 50.0)
        self.r_left_m = float(r0 if r_left_nm is None else r_left_nm) * 1e-9
        self.r_right_m = float(r0 if r_right_nm is None else r_right_nm) * 1e-9
        self.sigma_s = float(sigma_s)
        self.edl = bool(edl)
        self._gg0 = None
        self._r_col = None
        super().__init__(**kwargs)
        # v0.7.1: решаем потенциал сразу — pore_current() обязан работать
        # сразу после создания объекта (как в test_edl_chip.py).
        self.solve_phi()

    # --- геометрия: линейный конус вдоль мембраны ---
    def _r_profile(self):
        x0 = 0.5 * self.Lx * 1e-6 - 0.5 * self.L_pore_m
        x1 = 0.5 * self.Lx * 1e-6 + 0.5 * self.L_pore_m
        t = np.clip((self.X[:, 0] * 1e-6 - x0) / (x1 - x0), 0.0, 1.0)
        return self.r_left_m + (self.r_right_m - self.r_left_m) * t

    def _build_masks(self):
        super()._build_masks()
        if self.r_left_m == self.r_right_m:
            self._r_col = None
            return
        half_um = np.clip(self._r_profile() * 1e6, 1e-12, None)
        cols = np.flatnonzero(self.membrane.any(axis=1))   # x-столбцы
        yc = np.abs(self.Y[0, :] - 0.5 * self.Ly)
        pore = np.zeros_like(self.pore)
        for c in cols:
            pore[c, :] = yc <= half_um[c] + 1e-12
        self.pore = self.membrane & pore
        self.wall = self.membrane & ~self.pore
        self._r_col = self._r_profile()

    # --- ДЭС: GG0(r(x)) кэшируется по столбцам ---
    def _gg0_profile(self):
        if self._gg0 is None:
            cols = np.flatnonzero(self.membrane.any(axis=1))
            if self.edl and self.sigma_s != 0.0:
                r = self._r_profile()[cols]
                gg = np.array([conductance_ratio(ri, self.sigma_s,
                                                 self.c_bulk_M, self.T)
                               for ri in r])
            else:
                gg = np.ones(len(cols))
            self._gg0 = (cols, gg)
        return self._gg0

    def sigma_field(self):
        s = super().sigma_field()
        if self._r_col is None or not (self.edl and self.sigma_s != 0.0):
            return s
        cols, gg = self._gg0_profile()
        for c, g in zip(cols, gg):
            s[c, self.pore[c]] = self.sigma_bulk * g
        return s

    # --- аналитика: R_pore = интеграл 1/(2 r(x) sigma_eff(x)) ---
    def _R_pore_2d(self):
        if self._r_col is None:
            return super()._R_pore_2d()
        cols = np.flatnonzero(self.membrane.any(axis=1))
        r = self._r_col[cols]
        sig_eff = self.sigma_bulk * self._gg0_profile()[1]
        return float(np.sum(self.dx / (2.0 * r * sig_eff)))

    def _R_access_side(self, r):
        H = 0.5 * self.Ly * 1e-6
        Lb = 0.5 * (self.Lx * 1e-6 - self.L_pore_m)
        r_bulk = Lb / (self.Ly * 1e-6 * self.sigma_bulk)
        r_slit = (1.0 / (np.pi * self.sigma_bulk)) * np.log(
            1.0 / np.sin(np.pi * r / (2.0 * H)))
        return r_bulk + r_slit

    def _R_access_2d(self):
        if self._r_col is None:
            return super()._R_access_2d()
        return 0.5 * (self._R_access_side(self.r_left_m)
                      + self._R_access_side(self.r_right_m))

    def analytic_current_2d(self):
        if self._r_col is None:
            return super().analytic_current_2d()
        r_tot = (self._R_pore_2d()
                 + self._R_access_side(self.r_left_m)
                 + self._R_access_side(self.r_right_m))
        return abs(self.phi_left - self.phi_right) / r_tot

    # --- выпрямительная диагностика (в 7.2a обязана давать 1.0) ---
    def _solve_I(self, V):
        self.phi_left = V
        self._A = None          # b зависит от phi_left — пересобрать
        self.solve_phi()
        return self.pore_current()

    def measure_rectification(self, V=1.0):
        I_p = self._solve_I(+V)
        I_m = self._solve_I(-V)
        self.phi_left = +V      # вернуть исходное состояние
        self._A = None
        self.solve_phi()
        return abs(I_p) / abs(I_m), I_p, I_m
