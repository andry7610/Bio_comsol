import numpy as np
import pytest
from biological.cone_graph import build_cone_graph
from biological.diffusion import BiologicalDiffusion
from sg_scheme import bernoulli


IONS = [{'name': 'Na', 'D': 1e-3, 'z': 1, 'c0': 0.145},
        {'name': 'Cl', 'D': 1e-3, 'z': -1, 'c0': 0.145}]


def _run_steady(sigma_s, V, N=40, dt=10.0, n_steps=2000, poisson_lambda=1.0):
    # Схема Шарфеттера-Гуммеля безусловно устойчива: большой dt не ломает
    # положительность, а стационар от dt не зависит — только путь к нему.
    g = build_cone_graph(N=N, r_left=2.5, r_right=1.0, L=5.0,
                         sigma=1.0, sigma_s=sigma_s)
    sim = BiologicalDiffusion(g, IONS, dt=dt, self_consistent=True,
                              poisson_lambda=poisson_lambda,
                              use_newton=True, newton_max_iter=40,
                              membrane_potential=V)
    for _ in range(n_steps):
        sim.step()
    return sim


def _edge_currents(sim):
    """Полный ток по каждому ребру (модельные единицы):
    I_e = sum_k z_k * (w * D_k * (c_i - c_j) - flux_adv_ke),
    flux_adv — адвективная часть по формуле движка. В стационаре
    полный ток обязан быть постоянен вдоль поры."""
    g = sim.graph
    w = np.array([e[2] for e in g.edges])
    grad_phi = sim.B_unweighted.T @ sim.phi
    I_e = np.zeros(len(g.edges))
    for k in range(sim.n_ions):
        psi = sim.z[k] * sim.F_RT * grad_phi
        b_p, b_m = bernoulli(psi), bernoulli(-psi)
        flux_adv = w * sim.D[k] * ((1.0 - b_p) * sim.c[k, sim._edge_i]
                                   + (b_m - 1.0) * sim.c[k, sim._edge_j])
        I_e += sim.z[k] * (w * sim.D[k] * (sim.c[k, sim._edge_i]
                                           - sim.c[k, sim._edge_j]) - flux_adv)
    return I_e


def _mid_current(sim):
    return float(np.mean(_edge_currents(sim)[1:-1]))


def _rectification(sigma_s, poisson_lambda=1.0, V=1.8):
    sim_p = _run_steady(sigma_s, +V, poisson_lambda=poisson_lambda)
    sim_m = _run_steady(sigma_s, -V, poisson_lambda=poisson_lambda)
    return abs(_mid_current(sim_p)) / abs(_mid_current(sim_m)), sim_p, sim_m


def test_newton_converges_fast_at_steady_state():
    sim = _run_steady(-0.05, 1.8)
    assert sim.last_iters <= 3     # стационар: Ньютон сходится за 1-2 итерации

def test_steady_state_conserves_current():
    sim = _run_steady(-0.05, 1.8)
    I = _edge_currents(sim)
    assert (I.max() - I.min()) < 1e-7   # закон сохранения заряда вдоль поры

def test_charged_cone_rectifies():
    R, _, _ = _rectification(-0.05)
    assert max(R, 1.0 / R) > 1.001     # заряд стенок рождает выпрямление R != 1
