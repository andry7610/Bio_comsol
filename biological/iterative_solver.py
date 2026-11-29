"""Iterative sparse solvers: CG(+SSOR/Jacobi), BiCGSTAB(+ILU/Jacobi).

Fixes vs earlier versions (all locked by tests):
- accepts tol and rtol as aliases
- stats carries both keys: iters and iterations
- validates method/preconditioner pairs: cg -> ssor|jacobi,
  bicgstab -> ilu|jacobi; mismatch -> ValueError
- dirichlet_system: eliminates BOTH rows and columns of pinned nodes,
  unit diagonal ONLY on pinned rows, and sets b_pin[pins] = values
- SSOR: M^-1 = omega * (D+wU)^-1 * D * (D+wL)^-1  (multiply by D between sweeps)
- auto: SSOR/ILU up to SSOR_NODE_LIMIT nodes, Jacobi fallback beyond
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SSOR_NODE_LIMIT = 40_000
_SSOR_OMEGA = 1.5

_METHOD_PRE = {
    "cg": {"ssor", "jacobi"},
    "bicgstab": {"ilu", "jacobi"},
}


def _jacobi_pre(A):
    d = np.asarray(A.diagonal(), dtype=float)
    if np.any(d == 0):
        raise ValueError("zero diagonal: Jacobi preconditioner undefined")
    return spla.LinearOperator(A.shape, matvec=lambda v: v / d)


def _split(A):
    D = sp.diags(A.diagonal()).tocsr()
    lower = sp.tril(A, k=-1).tocsc()
    upper = sp.triu(A, k=1).tocsc()
    return D, lower, upper


def _ssor_operator(A, omega):
    """Explicit dense-free SSOR operator M = (1/w)(D+wL) D^-1 (D+wU)."""
    D, L, U = _split(A)
    d = A.diagonal()
    M1 = (D + omega * L)
    M2 = (D + omega * U)
    Minv = spla.splu(M1.tocsc()).solve
    Minv2 = spla.splu(M2.tocsc()).solve
    def apply(v):
        return Minv2(D @ (Minv(v))) * omega
    return spla.LinearOperator(A.shape, matvec=apply)


def _ssor_pre(A, omega=_SSOR_OMEGA):
    return _ssor_operator(A, omega)


def _ilu_pre(A):
    ilu = spla.spilu(A.tocsc(), drop_tol=1e-4, fill_factor=10)
    return spla.LinearOperator(A.shape, matvec=ilu.solve)


def _count_iters(callback):
    n = [0]
    def cb(xk):
        n[0] += 1
    return cb, n


def solve_iterative(A, b, method="cg", preconditioner="auto", tol=1e-10,
                    rtol=None, maxiter=1000):
    """Solve A x = b iteratively. tol and rtol are aliases."""
    t = tol if rtol is None else rtol
    A = sp.csr_matrix(A)
    b = np.asarray(b, dtype=float).ravel()
    if method not in _METHOD_PRE:
        raise ValueError(f"unknown method: {method}")
    if preconditioner == "auto":
        preconditioner = "jacobi" if A.shape[0] > SSOR_NODE_LIMIT else (
            "ssor" if method == "cg" else "ilu")
    elif preconditioner not in _METHOD_PRE[method]:
        raise ValueError(
            f"preconditioner '{preconditioner}' not valid for method '{method}'")
    if preconditioner == "ssor":
        M = _ssor_pre(A)
    elif preconditioner == "ilu":
        M = _ilu_pre(A)
    else:
        M = _jacobi_pre(A)
    cb, counter = _count_iters(None)
    if method == "cg":
        x, info = spla.cg(A, b, M=M, rtol=t, maxiter=maxiter, callback=cb)
    else:
        x, info = spla.bicgstab(A, b, M=M, rtol=t, maxiter=maxiter, callback=cb)
    res = float(np.linalg.norm(A @ x - b))
    return x, {"iters": counter[0], "iterations": counter[0],
               "info": info, "residual": res}


def solve_direct(A, b):
    return spla.spsolve(sp.csr_matrix(A), np.asarray(b, float).ravel())


def dirichlet_system(L, pins, values, b=None):
    """Eliminate Dirichlet rows AND columns; unit diag on pins only;
    b_pin[pins] = values. Returns (A, b)."""
    L = sp.csr_matrix(L)
    n = L.shape[0]
    if b is None:
        b = np.zeros(n)
    b = np.asarray(b, float).copy().ravel()
    pins = np.asarray(pins, int).ravel()
    values = np.asarray(values, float).ravel()
    A = L.tocoo().copy()
    keep = ~np.isin(A.row, pins) & ~np.isin(A.col, pins)
    A = sp.coo_matrix((A.data[keep], (A.row[keep], A.col[keep])),
                      shape=(n, n)).tocsr()
    # unit diagonal on pins only (add, since interior diag already exists)
    pin_diag = sp.coo_matrix((np.ones(len(pins)), (pins, pins)),
                             shape=(n, n))
    A = (A + pin_diag).tocsr()
    # column contribution of pins to interior rhs
    b = b - L[:, pins] @ values
    # pinned rows read: x[pin] = value
    b[pins] = values
    return A, b
