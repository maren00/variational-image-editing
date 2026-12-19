"""Discrete differential operators with Neumann (zero-flux) boundaries.

Images are stored in row-major order, so pixel (i, j) of an H x W image has
index i * W + j. The subscript `i` denotes the vertical direction (rows) and
`j` the horizontal one (columns). The array version (`forward_gradient`,
`backward_divergence`) and the sparse-matrix version (`gradient_matrices`)
implement the same operators.
"""
import functools

import numpy as np
import scipy.sparse as sp


def gradient_1d(n):
    """(n-1) x n forward differences: (Gu)_k = u_{k+1} - u_k."""
    return sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csr")


def second_difference_1d(n):
    """(n-2) x n second differences: (Lu)_k = u_{k+2} - 2 u_{k+1} + u_k."""
    return (gradient_1d(n - 1) @ gradient_1d(n)).tocsr()


def _gradient_neumann(n):
    # Square forward-difference matrix whose last row is zero.
    main = -np.ones(n)
    main[-1] = 0.0
    return sp.diags([main, np.ones(n - 1)], [0, 1], shape=(n, n), format="csr")


@functools.lru_cache(maxsize=16)
def gradient_matrices(h, w):
    """Sparse (G_i, G_j) such that G_i @ u.ravel() is the vertical forward
    difference of u and G_j @ u.ravel() the horizontal one."""
    g_i = sp.kron(_gradient_neumann(h), sp.identity(w), format="csr")
    g_j = sp.kron(sp.identity(h), _gradient_neumann(w), format="csr")
    return g_i, g_j


@functools.lru_cache(maxsize=16)
def laplacian(h, w):
    """5-point Laplacian, -(G_i^T G_i + G_j^T G_j)."""
    g_i, g_j = gradient_matrices(h, w)
    return (-(g_i.T @ g_i + g_j.T @ g_j)).tocsr()


def forward_gradient(u):
    """Forward differences (g_i, g_j) of a 2-D array; zero on the last row/column."""
    g_i = np.zeros_like(u, dtype=float)
    g_j = np.zeros_like(u, dtype=float)
    g_i[:-1, :] = u[1:, :] - u[:-1, :]
    g_j[:, :-1] = u[:, 1:] - u[:, :-1]
    return g_i, g_j


def backward_divergence(v_i, v_j):
    """Divergence defined as the negative adjoint of `forward_gradient`:
    <grad u, v> = -<u, div v> for every u and v."""
    d_i = np.zeros_like(v_i, dtype=float)
    d_j = np.zeros_like(v_j, dtype=float)
    d_i[0, :] = v_i[0, :]
    d_i[1:-1, :] = v_i[1:-1, :] - v_i[:-2, :]
    d_i[-1, :] = -v_i[-2, :]
    d_j[:, 0] = v_j[:, 0]
    d_j[:, 1:-1] = v_j[:, 1:-1] - v_j[:, :-2]
    d_j[:, -1] = -v_j[:, -2]
    return d_i + d_j


def total_variation(u, isotropic=True):
    """Isotropic TV (sum of |grad u|) or anisotropic TV (sum of |d_i u| + |d_j u|)."""
    g_i, g_j = forward_gradient(u)
    if isotropic:
        return float(np.sum(np.sqrt(g_i ** 2 + g_j ** 2)))
    return float(np.sum(np.abs(g_i) + np.abs(g_j)))
