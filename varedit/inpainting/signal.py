"""Filling gaps in 1-D signals."""
import numpy as np

from ..core.operators import gradient_1d, second_difference_1d
from ..core.quadratic import solve_constrained_quadratic


def inpaint_harmonic_1d(f, known):
    """Minimize 1/2 ||grad u||^2: straight-line interpolation across each gap."""
    G = gradient_1d(len(f))
    return solve_constrained_quadratic(G.T @ G, f, known)


def inpaint_biharmonic_1d(f, known):
    """Minimize 1/2 ||Delta u||^2: cubic interpolation, matching values and slopes."""
    L = second_difference_1d(len(f))
    return solve_constrained_quadratic(L.T @ L, f, known)


def _fit_autoregressive(x, order):
    """Least-squares coefficients a with x[n] ~ sum_k a[k-1] x[n-k]."""
    T = len(x)
    X = np.column_stack([x[order - k:T - k] for k in range(1, order + 1)])
    a, *_ = np.linalg.lstsq(X, x[order:], rcond=None)
    return a


def _extrapolate(history, a, length):
    buf = list(history[-len(a):])
    out = np.empty(length)
    for m in range(length):
        out[m] = np.dot(a, buf[::-1])
        buf = buf[1:] + [out[m]]
    return out


def inpaint_linear_prediction_1d(f, start, length, order=64, context=1000):
    """Baseline: forward and backward autoregressive extrapolation, cross-faded
    over the gap [start, start + length)."""
    left = f[start - context:start]
    right = f[start + length:start + length + context][::-1]
    fwd = _extrapolate(left, _fit_autoregressive(left, order), length)
    bwd = _extrapolate(right, _fit_autoregressive(right, order), length)[::-1]
    w = np.arange(1, length + 1) / (length + 1)
    u = np.array(f, dtype=float)
    u[start:start + length] = (1 - w) * fwd + w * bwd
    return u
