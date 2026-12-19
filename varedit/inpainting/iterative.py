"""Iterative solvers for symmetric positive definite systems A x = b.

Each solver returns (x, history), where history[k] is the relative residual
||b - A x_k|| / ||b|| and history[0] belongs to the starting guess. They stop
when the residual falls below `tol`, after `maxit` iterations, or on divergence.
"""
import numpy as np

_DIVERGED = 1e8


def _start(A, b, x0):
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - A @ x
    b_norm = np.linalg.norm(b)
    return x, r, b_norm, [np.linalg.norm(r) / b_norm]


def gradient_descent(A, b, step, x0=None, tol=1e-8, maxit=10000):
    """Fixed-step descent on 1/2 x^T A x - b^T x. `step` is a scalar, or a vector
    with one step per unknown. A scalar step converges iff 0 < step < 2 / lambda_max(A)."""
    x, r, b_norm, hist = _start(A, b, x0)
    for _ in range(maxit):
        if hist[-1] < tol:
            break
        x = x + step * r
        r = b - A @ x
        hist.append(np.linalg.norm(r) / b_norm)
        if not np.isfinite(hist[-1]) or hist[-1] > _DIVERGED:
            break
    return x, np.array(hist)


def jacobi(A, b, x0=None, tol=1e-8, maxit=10000):
    """Jacobi iteration: gradient descent with step 1 / diag(A)."""
    return gradient_descent(A, b, 1.0 / A.diagonal(), x0, tol, maxit)


def steepest_descent(A, b, x0=None, tol=1e-8, maxit=10000):
    """Gradient descent with exact line search, alpha_k = r^T r / r^T A r."""
    x, r, b_norm, hist = _start(A, b, x0)
    for _ in range(maxit):
        if hist[-1] < tol:
            break
        Ar = A @ r
        alpha = (r @ r) / (r @ Ar)
        x = x + alpha * r
        r = r - alpha * Ar
        hist.append(np.linalg.norm(r) / b_norm)
        if not np.isfinite(hist[-1]) or hist[-1] > _DIVERGED:
            break
    return x, np.array(hist)


def conjugate_gradient(A, b, x0=None, tol=1e-8, maxit=10000):
    """Conjugate gradient with one matrix-vector product per iteration."""
    x, r, b_norm, hist = _start(A, b, x0)
    p = r.copy()
    rr = r @ r
    for _ in range(maxit):
        if hist[-1] < tol:
            break
        Ap = A @ p
        alpha = rr / (p @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rr_new = r @ r
        p = r + (rr_new / rr) * p
        rr = rr_new
        hist.append(np.linalg.norm(r) / b_norm)
    return x, np.array(hist)
