"""Замки Ступени 4 (v0.9.2): sparse-Ньютон.

- sparse-Ньютон == legacy-Ньютон (tolil) до 1e-12;
- sparse-Ньютон и Пикар сходятся к одному решению;
- строки Дирихле якобиана == e_node;
- большой dt остаётся конечным и неотрицательным (SG).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from biological.diffusion import BiologicalDiffusion
from sg_scheme import bernoulli

IONS = [
    {"name": "Na", "z": 1, "D": 0.5, "c0": 0.1, "c_left": 0.15, "c_right": 0.05},
    {"name": "Cl", "z": -1, "D": 0.5, "c0": 0.1, "c_left": 0.15, "c_right": 0.05},
]


class ChainGraph:
    def __init__(self, N):
        self.N = N
        self.edges = [(i, i + 1, 1.0) for i in range(N - 1)]
        L = sp.lil_matrix((N, N))
        for i in range(N - 1):
            L[i, i] += 1
            L[i + 1, i + 1] += 1
            L[i, i + 1] -= 1
            L[i + 1, i] -= 1
        self.laplacian = L.tocsr()


def _run(model, n_steps):
    for _ in range(n_steps):
        model.step()
    return model.c.copy(), model.phi.copy()


def test_sparse_newton_equals_legacy_newton():
    g = ChainGraph(25)
    m = BiologicalDiffusion(g, IONS, dt=0.05, membrane_potential=-0.5,
                            self_consistent=True, use_newton=True)

    # один шаг legacy-методом (как в v0.8.0: tolil + построчная перезапись)
    c_old = m.c.copy()
    c_legacy = c_old.copy()
    for iteration in range(m.newton_max_iter):
        c_prev = c_legacy.copy()
        grad_phi = m.B_unweighted.T @ m.phi
        for k in range(m.n_ions):
            psi_e = m.z[k] * m.F_RT * grad_phi
            b_p = bernoulli(psi_e)
            b_m = bernoulli(-psi_e)
            adv_jac = m.D[k] * (m.B @ (sp.diags(1.0 - b_p) @ m.E_head
                                       + sp.diags(b_m - 1.0) @ m.E_tail))
            J = (m.I + m.dt * m.D[k] * m.L + m.dt * adv_jac).tolil()
            for node in m.boundary_nodes:
                J[node, :] = 0
                J[node, node] = 1.0
            rhs = c_old[k].copy()
            for node in m.boundary_nodes:
                rhs[node] = m._dirichlet_c_value(k, node)
            c_legacy[k] = spla.spsolve(J.tocsr(), rhs)
        m._solve_poisson()
        if np.max(np.abs(c_legacy - c_prev)) < m.newton_tol:
            break

    # один шаг новым sparse-методом из того же состояния
    m2 = BiologicalDiffusion(ChainGraph(25), IONS, dt=0.05,
                             membrane_potential=-0.5,
                             self_consistent=True, use_newton=True)
    m2.c = m.c.copy()
    m2.phi = m.phi.copy()
    m2._step_newton()

    assert np.max(np.abs(c_legacy - m2.c)) < 1e-12


def test_sparse_newton_matches_picard():
    m_new = BiologicalDiffusion(ChainGraph(25), IONS, dt=0.05,
                                membrane_potential=-0.5,
                                self_consistent=True, use_newton=True)
    m_pic = BiologicalDiffusion(ChainGraph(25), IONS, dt=0.05,
                                membrane_potential=-0.5,
                                self_consistent=True, use_newton=False)
    c1, p1 = _run(m_new, 30)
    c2, p2 = _run(m_pic, 30)
    assert np.max(np.abs(c1 - c2)) < 1e-5
    assert np.max(np.abs(p1 - p2)) < 1e-5


def test_newton_jacobian_dirichlet_rows():
    m = BiologicalDiffusion(ChainGraph(25), IONS, dt=0.05, self_consistent=True,
                            use_newton=True)
    grad = m.B_unweighted.T @ m.phi
    J = m._newton_jacobian(0, grad).toarray()
    for node in m.boundary_nodes:
        e = np.zeros(m.N)
        e[node] = 1.0
        assert np.allclose(J[node], e, atol=1e-14)


def test_large_dt_remains_finite():
    m = BiologicalDiffusion(ChainGraph(25), IONS, dt=5.0,
                            membrane_potential=-1.8,
                            self_consistent=True, use_newton=True)
    for _ in range(5):
        m.step()
    assert np.all(np.isfinite(m.c))
    assert m.c.min() >= -1e-12
