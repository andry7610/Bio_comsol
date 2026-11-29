"""biological/calibrate.py — v0.9.6: калибровка + предобуславливание старта.

v0.9.6: добавлен initialize_linear_pb — лечит NaN на холодном старте.
  Причина (проверено числом): на старте c однородна, подвижного
  экранирования нет, первый Пуассон даёт phi ~ lambda*rho_f*L^2/(8*sigma*A*dx)
  = -8757 при lambda=385, L=64 -> exp Больцмана переполняется.
  Решение: экранирующую добавку psi из линеаризованной самосогласованной
  задачи (в конвенции движка, через его A_poisson):
      (A_poisson + 2*lambda*c0*mask) psi = lambda*rho_f,  psi|Гр = 0,
  затем c_k = c0*exp(-z_k*psi), phi = ramp + psi.
  Рампа в Больцман не входит (локальный отклик квазинейтрален) —
  e^psi ~ O(1), переполнение невозможно по построению.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

DEBYE_K = 0.304  # нм*sqrt(M)


def debye_length_nm(c_M):
    return DEBYE_K / np.sqrt(float(c_M))


def lambda_graph(u_nm=12.5, c_ref_M=0.145, sigma=1.0, A_tip=None, dx=None):
    if A_tip is None:
        A_tip = np.pi * 1.0**2
    if dx is None:
        dx = 1.0
    return sigma * A_tip * dx * u_nm**2 * c_ref_M / (2.0 * DEBYE_K**2)


def sigma_s_model(sigma_s_phys_e_nm2, u_nm=12.5, c_ref_M=0.145):
    n_ref = 0.6022 * c_ref_M
    return sigma_s_phys_e_nm2 / (u_nm * n_ref)


def build_physical_cone(N=1001, r_tip_nm=12.5, r_mouth_nm=50.0, L_nm=800.0,
                        sigma_s=0.0):
    """Конус в физических размерах (острие = 1.0 модельной единицы).
    N=1001: dx = 0.064 ед. = 0.8 нм — узел на дебаевскую длину (0.145 M).
    sigma_s — в МОДЕЛЬНЫХ единицах (см. sigma_s_model)."""
    from biological.cone_graph import build_cone_graph
    u = float(r_tip_nm)
    return build_cone_graph(N=N, r_left=r_mouth_nm / u, r_right=1.0,
                            L=L_nm / u, sigma=1.0, sigma_s=sigma_s)


def initialize_linear_pb(sim, c_ref=1.0):
    """Предобуславливание холодного старта (см. докстринг модуля)."""
    N = sim.N
    lam = sim.poisson_lambda
    mask = np.ones(N)
    for node in sim.boundary_nodes:
        mask[node] = 0.0
    M = (sim.A_poisson + sp.diags(2.0 * lam * c_ref * mask)).tocsr()
    rhs = lam * np.asarray(sim.fixed_charge, float).copy()
    for node in sim.boundary_nodes:
        rhs[node] = 0.0
    psi = spla.spsolve(M, rhs)
    x = np.asarray(sim.graph.x_coords, float)
    ramp = sim.phi_membrane * x / x[-1]
    sim.phi[:] = ramp + psi
    for k in range(sim.n_ions):
        sim.c[k] = c_ref * np.exp(-sim.z[k] * psi)
    return psi
