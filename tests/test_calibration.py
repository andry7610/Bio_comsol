import numpy as np
import pytest
from biological.calibrate import (DEBYE_K, debye_length_nm, lambda_graph,
                                  build_physical_cone)
from biological.cone_graph import build_cone_graph
from biological.diffusion import BiologicalDiffusion

IONS = [{'name': 'Na', 'D': 1e-3, 'z': 1, 'c0': 1.0},
        {'name': 'Cl', 'D': 1e-3, 'z': -1, 'c0': 1.0}]


def test_debye_constants():
    assert abs(debye_length_nm(0.145) - 0.7983) < 5e-4
    assert abs(debye_length_nm(0.01) - 3.0400) < 5e-3


def test_lambda_graph_value():
    # Физический конус: u=12.5 нм, c_ref=0.145 M, A_tip=pi, dx=1.0
    assert abs(lambda_graph() - 385.1) < 0.5


def test_engine_screening_matches_debye():
    # v0.9.5b: порог фита 1e-10 забирал хвост глубже phi ~ 1e-11, где отклик
    # подвижных ионов (c_Na - c_Cl ~ 2*phi при c ~ 1) тонет в точности double
    # — там фит мерил численный пол, а не ДЭС (отсюда 0.115 вместо 0.0639).
    # Порог 1e-4 держит окно фита над полом; спайк 0.1 даёт phi0 ~ 0.005 kT —
    # режим глубоко линеен, нелинейность Больцмана не участвует.
    u = 12.5
    N, L, r = 401, 5.0, 2.5
    dx = L / (N - 1)
    A_tip = np.pi * r * r
    lam = lambda_graph(u_nm=u, c_ref_M=0.145, sigma=1.0, A_tip=A_tip, dx=dx)
    g = build_cone_graph(N=N, r_left=r, r_right=r, L=L, sigma=1.0, sigma_s=0.0)
    g.fixed_charge = np.zeros(N)
    g.fixed_charge[N // 2] = 0.1
    sim = BiologicalDiffusion(g, IONS, dt=10.0, self_consistent=True,
                              poisson_lambda=lam, use_newton=True,
                              newton_max_iter=40, membrane_potential=0.0)
    for _ in range(1500):
        sim.step()
    phi = sim.phi
    assert np.all(np.isfinite(phi))
    # якорь 1: стационарный phi движка == линеаризованное Пуассон-Больцман
    M = g.L_dense + 2.0 * lam * IONS[0]['c0'] * np.eye(N)
    for b in (0, N - 1):
        M[b, :] = 0.0
        M[b, b] = 1.0
    rhs = lam * g.fixed_charge.copy()
    rhs[0] = 0.0
    rhs[-1] = 0.0
    phi_lin = np.linalg.solve(M, rhs)
    assert np.max(np.abs(phi - phi_lin)) < 2e-2 * np.max(np.abs(phi_lin))
    # якорь 2: длина экранировки из хвоста == lambda_D/u
    i0 = N // 2
    x = g.x_coords[i0 + 2:-2]
    y = np.abs(phi[i0 + 2:-2])
    m = y > 1e-4 * y.max()
    p = np.polyfit(x[m], np.log(y[m]), 1)
    ell = -1.0 / p[0]
    ell_debye = debye_length_nm(0.145) / u
    assert abs(ell - ell_debye) < 0.20 * ell_debye
