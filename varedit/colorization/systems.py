"""The linear systems behind the three objectives we compare.

Each objective is written with a full (N, N) operator Q:

  "average"        Q = I - W. The square system "every unscribbled pixel equals
                   the weighted average of its neighbors" that the authors'
                   code solves. Not symmetric, and not the gradient of any
                   quadratic, so it has no soft-constraint version.
  "least_squares"  Q = (I - W)^T (I - W). Minimizes the paper's J(x) = ||(I - W)x||^2.
  "laplacian"      Q = D - S, with S = (W + W^T) / 2 and D = diag(S 1). Minimizes
                   x^T Q x = 1/2 Σ S_rs (x_r - x_s)^2, the graph-Laplacian / NCut
                   quadratic (Random Walker, harmonic interpolation).

Hard constraints x_k = u eliminate the known pixels: Q_ff x_f = -Q_fk u.
Soft constraints (lam > 0) keep every pixel unknown and minimize
x^T Q x + lam ||x_k - u||^2:  (Q + lam P) x = lam P u.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

SYSTEMS = ("average", "least_squares", "laplacian")


@dataclass
class ConstrainedSystem:
    A: sp.csr_matrix   # operator on the unknowns
    B: sp.csr_matrix   # coupling of unknowns to known pixels (hard constraints)
    free: np.ndarray   # flat indices of the unknowns
    known: np.ndarray  # flat indices of scribbled pixels
    n: int
    kind: str
    lam: float | None
    symmetric: bool    # A is symmetric positive (semi)definite

    def rhs(self, u):
        """Right-hand side for scribble values u (one per known pixel)."""
        if self.lam is None:
            return -(self.B @ u)
        b = np.zeros(self.n)
        b[self.known] = self.lam * u
        return b

    def assemble(self, x, u):
        """Full-image vector from the solution x and scribble values u."""
        if self.lam is not None:
            return x
        out = np.empty(self.n)
        out[self.free] = x
        out[self.known] = u
        return out


def full_operator(W, kind):
    n = W.shape[0]
    I = sp.identity(n, format="csr")
    if kind == "average":
        return (I - W).tocsr()
    if kind == "least_squares":
        L = (I - W).tocsr()
        return (L.T @ L).tocsr()
    if kind == "laplacian":
        S = 0.5 * (W + W.T)
        return (sp.diags(np.asarray(S.sum(axis=1)).ravel()) - S).tocsr()
    raise ValueError(f"unknown system {kind!r}, expected one of {SYSTEMS}")


def build_system(W, known_mask, kind="average", lam=None):
    """Build the system for affinity matrix W and a boolean scribble mask."""
    known_mask = np.asarray(known_mask, dtype=bool).ravel()
    known = np.flatnonzero(known_mask)
    free = np.flatnonzero(~known_mask)
    if known.size == 0:
        raise ValueError("no scribbled pixels: the solution is not unique")

    Q = full_operator(W, kind)
    n = Q.shape[0]
    symmetric = kind != "average"

    if lam is None:
        A = Q[free][:, free].tocsr()
        B = Q[free][:, known].tocsr()
        return ConstrainedSystem(A, B, free, known, n, kind, None, symmetric)

    if kind == "average":
        raise ValueError("soft constraints need a quadratic objective; "
                         "use 'least_squares' or 'laplacian'")
    A = (Q + lam * sp.diags(known_mask.astype(float))).tocsr()
    return ConstrainedSystem(A, None, np.arange(n), known, n, kind, float(lam), symmetric)
