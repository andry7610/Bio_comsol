"""biological/cone_graph.py — Ступень 7.2b: конусная пора на графе.

Веса рёбер: w_i = sigma * pi * r_mid^2 / dx (сечение конуса).
Фиксированный заряд стенок: rho_f[n] = 2*sigma_s/r_n — знак согласован
с edl_core: sigma_s < 0 (отрицательная стенка) притягивает катионы.
  v0.9.5: исправлен знак (в v0.9.4 стоял минус — катионы обеднялись,
  против физики ДЭС; численно проверено: после фикса c_Na > c_Cl в поре).
node_type не задаём: движок использует проверенный фолбэк
(границы 0 и N-1, phi 0/phi_membrane, ванна из c_left/c_right).
"""
import numpy as np
from scipy import sparse


def build_cone_graph(N=40, r_left=2.5, r_right=1.0, L=5.0, sigma=1.0,
                     sigma_s=0.0):
    """Конусная пора как цепочный граф с переменными весами рёбер.

    N             : число узлов
    r_left, r_right: радиусы на входе/выходе (условные единицы)
    L             : длина поры (условные единицы)
    sigma         : проводимость среды
    sigma_s       : заряд стенки (знак и величина; 0.0 = без ДЭС)

    Возвращает объект графа с атрибутами:
        N, edges, laplacian, W   — стандартный разъём BiologicalDiffusion
        r_profile, x_coords      — геометрия конуса
        fixed_charge             — заряд стенок по узлам (для v0.9.4+)
    """
    x = np.linspace(0.0, L, N)
    r = r_left + (r_right - r_left) * (x / L)
    dx = L / (N - 1)

    W = np.zeros((N, N))
    for i in range(N - 1):
        rm = 0.5 * (r[i] + r[i + 1])
        W[i, i + 1] = W[i + 1, i] = sigma * np.pi * rm * rm / dx
    Lm = np.diag(W.sum(axis=1)) - W

    class _ConeGraph:
        pass

    g = _ConeGraph()
    g.N = N
    g.edges = [(i, i + 1, float(W[i, i + 1])) for i in range(N - 1)]
    g.laplacian = sparse.csr_matrix(Lm) + 1e-8 * sparse.eye(N)
    g.L_dense = Lm
    g.W = sparse.csr_matrix(W)
    g.r_profile = r
    g.x_coords = x
    # v0.9.5: знак исправлен — sigma_s < 0 => фиксированный заряд < 0
    # => phi стенки < 0 => накопление катионов (согласовано с edl_core)
    g.fixed_charge = (2.0 * sigma_s / r) if sigma_s != 0.0 else np.zeros(N)
    return g
