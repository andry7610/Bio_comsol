import numpy as np
import pytest
from biological.rectifier import RectifyingChip2D


def test_R_is_exactly_one_cylinder_edl():
    chip = RectifyingChip2D(r_left_nm=50, r_right_nm=50, sigma_s=-0.01,
                            edl=True, c_bulk_M=0.1, nx=160, ny=80)
    R, _, _ = chip.measure_rectification(1.0)
    assert abs(R - 1.0) < 1e-6          # омический режим линеен

def test_R_is_exactly_one_cone_edl():
    chip = RectifyingChip2D(r_left_nm=50, r_right_nm=20, sigma_s=-0.05,
                            edl=True, c_bulk_M=0.001, nx=160, ny=80)
    R, _, _ = chip.measure_rectification(1.0)
    assert abs(R - 1.0) < 1e-6          # даже перекрытый ДЭС не выпрямляет

def test_edl_boosts_conductance():
    # Access resistance (разбор Лога): при короткой поре 100 нм в камере
    # 2000 нм подводящие ванны съедают ~70% сопротивления, и буст ДЭС
    # внутри поры (GG0 ~ 11-26) даёт лишь 1.44x на общем токе — это точная
    # физика, а не баг. Делаем пору доминирующей: L_pore=800 нм, Lx=1.0,
    # Ly=0.2 — тогда R_pore >> R_access и буст виден целиком
    # (прогноз аналитики 6.11, численный замер 6.18 > 5).
    g0 = RectifyingChip2D(r_left_nm=50, r_right_nm=20, sigma_s=0.0, edl=False,
                          c_bulk_M=0.001, nx=160, ny=80,
                          L_pore_nm=800.0, Lx_um=1.0, Ly_um=0.2).pore_current()
    g1 = RectifyingChip2D(r_left_nm=50, r_right_nm=20, sigma_s=-0.05, edl=True,
                          c_bulk_M=0.001, nx=160, ny=80,
                          L_pore_nm=800.0, Lx_um=1.0, Ly_um=0.2).pore_current()
    assert g1 > 5.0 * g0                # перекрытый ДЭС даёт кратный рост G

def test_cone_slower_than_cylinder():
    g_cyl = RectifyingChip2D(r_left_nm=50, r_right_nm=50, sigma_s=0.0, edl=False,
                             c_bulk_M=0.1, nx=160, ny=80).pore_current()
    g_cone = RectifyingChip2D(r_left_nm=50, r_right_nm=20, sigma_s=0.0, edl=False,
                              c_bulk_M=0.1, nx=160, ny=80).pore_current()
    assert g_cone < g_cyl               # сужение душит ток
