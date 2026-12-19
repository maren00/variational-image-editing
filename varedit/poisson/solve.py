"""Solvers for min_u ||grad u - v||^2 with hard or soft boundary constraints."""
import numpy as np
import scipy.sparse.linalg as spla

from ..core.operators import backward_divergence, forward_gradient, gradient_1d, gradient_matrices
from ..core.quadratic import solve_constrained_quadratic


def paste_1d(f, g, inside):
    """Gradient-domain paste of the 1-D signal g into f on the boolean interval `inside`."""
    G = gradient_1d(len(f))
    return solve_constrained_quadratic(G.T @ G, f, ~inside, G.T @ (G @ g))


def poisson_hard(f, v_i, v_j, mask):
    """Solve Delta u = div v inside the mask with u = f outside (one channel)."""
    h, w = f.shape
    G_i, G_j = gradient_matrices(h, w)
    Q = G_i.T @ G_i + G_j.T @ G_j                  # -Delta
    c = G_i.T @ v_i.ravel() + G_j.T @ v_j.ravel()  # -div v
    return solve_constrained_quadratic(Q, f.ravel(), ~mask.ravel(), c).reshape(h, w)


def poisson_soft(f, v_i, v_j, beta, tol=1e-6, maxiter=5000):
    """Replace the constraint by the penalty beta (u - f)^2 and solve
    (-Delta + diag(beta)) u = -div v + beta f with matrix-free conjugate gradient.

    beta is a (H, W) array, usually zero inside the edited region. Returns
    (u, number of iterations).
    """
    h, w = f.shape

    def apply(x):
        u = x.reshape(h, w)
        return (-backward_divergence(*forward_gradient(u)) + beta * u).ravel()

    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    A = spla.LinearOperator((h * w, h * w), matvec=apply, dtype=float)
    b = (-backward_divergence(v_i, v_j) + beta * f).ravel()
    x, _ = spla.cg(A, b, x0=f.ravel().astype(float), rtol=tol, maxiter=maxiter, callback=count)
    return x.reshape(h, w), iterations
