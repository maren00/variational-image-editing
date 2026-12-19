"""Quadratic energies with pointwise equality constraints.

In-painting and Poisson editing both reduce to

    min_u  1/2 u^T Q u - c^T u    subject to  u_K = f_K,

with Q sparse, symmetric and positive semidefinite. Splitting the variables
into known (K) and unknown (U) and setting the gradient with respect to u_U to
zero leaves the symmetric positive definite system Q_UU u_U = c_U - Q_UK f_K.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def reduced_system(Q, f, known, c=None):
    """Eliminate the known variables. Returns (A, b, U): A = Q_UU, b = c_U - Q_UK f_K
    and the indices U of the unknowns."""
    Q = sp.csr_matrix(Q)
    f = np.asarray(f, dtype=float)
    known = np.asarray(known, dtype=bool)
    unknown_idx, known_idx = np.flatnonzero(~known), np.flatnonzero(known)
    rows = Q[unknown_idx]
    b = -(rows[:, known_idx] @ f[known_idx])
    if c is not None:
        b = b + np.asarray(c, dtype=float)[unknown_idx]
    return rows[:, unknown_idx].tocsr(), b, unknown_idx


def solve_constrained_quadratic(Q, f, known, c=None):
    """Minimize 1/2 u^T Q u - c^T u subject to u[known] = f[known] with a
    sparse direct solver. Entries of f at unknown positions are ignored."""
    A, b, unknown_idx = reduced_system(Q, f, known, c)
    u = np.array(f, dtype=float)
    u[unknown_idx] = spla.spsolve(A.tocsc(), b)
    return u
