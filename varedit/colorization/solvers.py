"""Solvers for A x = b, each recording the relative residual ||b - Ax|| / ||b||
per iteration (index 0 is the starting guess).

Timings include the monitoring cost (one extra matvec per iteration); use
`monitor=False` for clean wall-clock comparisons.
"""
import inspect
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    import pyamg
except ImportError:  # optional dependency
    pyamg = None

SOLVERS = ("direct", "jacobi", "gauss_seidel", "cg", "gmres", "bicgstab",
           "ilu_gmres", "amg", "amg_cg")
# These rely on A being symmetric positive definite.
SPD_ONLY = {"cg", "amg", "amg_cg"}


@dataclass
class SolveResult:
    x: np.ndarray
    method: str
    converged: bool
    residuals: list = field(default_factory=list)
    times: list = field(default_factory=list)  # seconds since start, per residual
    iterates: list = field(default_factory=list)  # (iteration, x) snapshots
    total_time: float = 0.0

    @property
    def iterations(self):
        return max(len(self.residuals) - 1, 0)


class _Monitor:
    def __init__(self, A, b, enabled, keep_every, callback=None):
        self.A, self.b = A, b
        self.bnorm = np.linalg.norm(b) or 1.0
        self.enabled, self.keep_every = enabled, keep_every
        self.callback = callback
        self.t0 = time.perf_counter()
        self.residuals, self.times, self.iterates = [], [], []
        self.count = 0

    def __call__(self, x):
        if self.keep_every and self.count % self.keep_every == 0:
            self.iterates.append((self.count, np.array(x, copy=True)))
        self.count += 1
        if self.enabled:
            self.residuals.append(self.relres(x))
            self.times.append(time.perf_counter() - self.t0)
            if self.callback:
                self.callback(self.count - 1, self.residuals[-1])

    def relres(self, x):
        return np.linalg.norm(self.b - self.A @ x) / self.bnorm


def _tol_kwargs(fn, tol):
    # SciPy renamed `tol` to `rtol` in 1.12.
    params = inspect.signature(fn).parameters
    return {"rtol": tol, "atol": 0.0} if "rtol" in params else {"tol": tol, "atol": 0.0}


def _stationary(A, b, x, tol, maxiter, mon, kind):
    """Jacobi or Gauss-Seidel: x <- x + M^{-1}(b - Ax) with M = D or D + L.

    For the "average" system D = I, so Jacobi is literally "replace every pixel
    by the weighted average of its neighbors" - i.e. color diffusion.
    """
    if kind == "jacobi":
        dinv = 1.0 / A.diagonal()
        step = lambda r: dinv * r
    else:
        # A triangular factorization with no reordering or pivoting has no
        # fill-in, so this is just a fast forward substitution.
        lower = spla.splu(sp.tril(A, format="csc"),
                          permc_spec="NATURAL", diag_pivot_thresh=0.0)
        step = lower.solve
    for _ in range(maxiter):
        r = b - A @ x
        if np.linalg.norm(r) / mon.bnorm < tol:
            return x, True
        x = x + step(r)
        mon(x)
    return x, mon.relres(x) < tol


def solve(A, b, method="direct", tol=1e-6, maxiter=1000, x0=None,
          spd=None, monitor=True, keep_every=0, callback=None):
    """Solve A x = b with the chosen method.

    spd: whether A is symmetric positive definite. If False, SPD-only methods
         raise instead of silently returning garbage.
    keep_every: store every k-th iterate in `result.iterates` (for animations).
    callback: called as callback(iteration, relative_residual) after each
              monitored step (only with monitor=True), e.g. for a progress bar.
    """
    if method not in SOLVERS:
        raise ValueError(f"unknown solver {method!r}, expected one of {SOLVERS}")
    if spd is False and method in SPD_ONLY:
        raise ValueError(f"{method!r} needs a symmetric positive definite system")

    A = sp.csr_matrix(A)
    x = np.zeros_like(b, dtype=float) if x0 is None else np.array(x0, dtype=float)
    mon = _Monitor(A, b, monitor, keep_every, callback)
    mon(x)

    if method == "direct":
        x = spla.spsolve(A.tocsc(), b)
        mon(x)
        converged = True
    elif method in ("jacobi", "gauss_seidel"):
        x, converged = _stationary(A, b, x, tol, maxiter, mon, method)
    elif method in ("cg", "bicgstab"):
        fn = spla.cg if method == "cg" else spla.bicgstab
        x, info = fn(A, b, x0=x, maxiter=maxiter, callback=mon, **_tol_kwargs(fn, tol))
        converged = info == 0
    elif method in ("gmres", "ilu_gmres"):
        M = None
        if method == "ilu_gmres":
            ilu = spla.spilu(A.tocsc(), drop_tol=1e-4, fill_factor=10)
            M = spla.LinearOperator(A.shape, matvec=ilu.solve)
        # With callback_type="x" SciPy calls back once per restart cycle.
        x, info = spla.gmres(A, b, x0=x, M=M, restart=50, maxiter=maxiter,
                             callback=mon, callback_type="x",
                             **_tol_kwargs(spla.gmres, tol))
        converged = info == 0
    else:  # amg, amg_cg
        if pyamg is None:
            raise ImportError("method {!r} needs pyamg (pip install pyamg)".format(method))
        ml = pyamg.smoothed_aggregation_solver(A)
        accel = "cg" if method == "amg_cg" else None
        x = ml.solve(b, x0=x, tol=tol, maxiter=maxiter, accel=accel, callback=mon)
        converged = mon.relres(x) < tol

    total = time.perf_counter() - mon.t0
    return SolveResult(x, method, bool(converged), mon.residuals, mon.times,
                       mon.iterates, total)
