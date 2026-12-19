"""Chan-Vese segmentation by gradient descent on a level set function.

    E(c1, c2, phi) = mu Length{phi = 0} + nu Area{phi > 0}
                     + lam1 sum_inside (f - c1)^2 + lam2 sum_outside (f - c2)^2

The curve is the zero level set of phi. Each iteration updates the region
statistics, then takes one step of the flow

    phi_t = delta_eps(phi) [ mu div(grad phi / |grad phi|) - nu - r1 + r2 ],

where r1 and r2 are the per-pixel data costs. The semi-implicit scheme
(Getreuer, IPOL 2012) evaluates the center pixel at the new time step, which
makes the curvature part stable for any step size.
"""
import numpy as np

from ..core.operators import total_variation
from .data_terms import mean_fit


def heaviside(t, eps=1.0):
    """Regularized Heaviside function 1/2 (1 + 2/pi arctan(t / eps))."""
    return 0.5 * (1.0 + (2.0 / np.pi) * np.arctan(np.asarray(t, dtype=float) / eps))


def dirac(t, eps=1.0):
    """Derivative of `heaviside`."""
    t = np.asarray(t, dtype=float)
    return eps / (np.pi * (eps ** 2 + t ** 2))


def level_set_length(phi, eps=1.0):
    """Regularized length of {phi = 0}; accurate when |grad phi| is close to 1."""
    g_i, g_j = np.gradient(phi)
    return float(np.sum(dirac(phi, eps) * np.sqrt(g_i ** 2 + g_j ** 2)))


def level_set_energy(f, phi, mu=0.2, nu=0.0, lam1=1.0, lam2=1.0, eps=1.0):
    """Regularized Chan-Vese energy with the optimal c1 and c2 for this phi."""
    H = heaviside(phi, eps)
    weight = H[..., None] if f.ndim == 3 else H
    c1 = np.sum(f * weight, axis=(0, 1)) / np.sum(weight, axis=(0, 1))
    c2 = np.sum(f * (1 - weight), axis=(0, 1)) / np.sum(1 - weight, axis=(0, 1))
    e1, e2 = (f - c1) ** 2, (f - c2) ** 2
    if f.ndim == 3:
        e1, e2 = e1.sum(axis=-1), e2.sum(axis=-1)
    return float(mu * level_set_length(phi, eps) + nu * np.sum(H)
                 + lam1 * np.sum(e1 * H) + lam2 * np.sum(e2 * (1 - H)))


def binary_energy(f, seg, mu, nu=0.0, lam1=1.0, lam2=1.0, means=None, isotropic=True):
    """Chan-Vese energy of a binary segmentation, with the length measured as the
    TV of the indicator. `means` fixes (c1, c2); by default they are the region means."""
    c1, c2 = (f[seg].mean(), f[~seg].mean()) if means is None else means
    return float(mu * total_variation(seg.astype(float), isotropic) + nu * seg.sum()
                 + lam1 * np.sum((f[seg] - c1) ** 2) + lam2 * np.sum((f[~seg] - c2) ** 2))


def checkerboard(shape):
    """Initial level set with zero crossings all over the image."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.sin(np.pi / 5 * xx) * np.sin(np.pi / 5 * yy)


def _neighbors(phi):
    # phi at (i+1, j), (i-1, j), (i, j+1), (i, j-1) with replicated borders
    p = np.pad(phi, 1, mode="edge")
    return p[2:, 1:-1], p[:-2, 1:-1], p[1:-1, 2:], p[1:-1, :-2]


def _curvature_coefficients(phi, mu, eta):
    """Weights of the four neighbors in the discretized curvature term."""
    down, up, right, left = _neighbors(phi)
    A = mu / np.sqrt(eta ** 2 + (down - phi) ** 2 + ((right - left) / 2) ** 2)
    B = mu / np.sqrt(eta ** 2 + ((down - up) / 2) ** 2 + (right - phi) ** 2)
    A[-1, :] = 0.0  # no flux across the image border
    B[:, -1] = 0.0
    A_up = np.zeros_like(A)
    A_up[1:, :] = A[:-1, :]
    B_left = np.zeros_like(B)
    B_left[:, 1:] = B[:, :-1]
    return A, A_up, B, B_left


def _explicit_step(phi, force, coeffs, dt, eps):
    down, up, right, left = _neighbors(phi)
    A, A_up, B, B_left = coeffs
    curvature = A * down + A_up * up + B * right + B_left * left - (A + A_up + B + B_left) * phi
    return phi + dt * dirac(phi, eps) * (curvature + force)


def _semi_implicit_step(phi, force, coeffs, dt, eps):
    down, up, right, left = _neighbors(phi)
    A, A_up, B, B_left = coeffs
    d = dirac(phi, eps)
    num = phi + dt * d * (A * down + A_up * up + B * right + B_left * left + force)
    return num / (1.0 + dt * d * (A + A_up + B + B_left))


def chan_vese(f, mu=0.2, nu=0.0, lam1=1.0, lam2=1.0, dt=0.5, scheme="semi-implicit",
              phi0=None, max_iter=2000, patience=100, fit=None, eps=1.0, eta=1e-8):
    """Segment f into {phi >= 0} and its complement.

    fit(f, inside) -> (r1, r2) gives the per-pixel data costs; the default is
    `mean_fit` with weights lam1 and lam2. Stops when no pixel has changed label
    for `patience` iterations. Returns (phi, iterations, label changes per iteration).
    """
    steps = {"semi-implicit": _semi_implicit_step, "explicit": _explicit_step}
    if scheme not in steps:
        raise ValueError(f"unknown scheme {scheme!r}, expected one of {tuple(steps)}")
    step = steps[scheme]
    if fit is None:
        def fit(g, inside):
            return mean_fit(g, inside, lam1, lam2)

    phi = checkerboard(f.shape[:2]) if phi0 is None else np.array(phi0, dtype=float)
    changes, last_change = [], 0
    for n in range(1, max_iter + 1):
        inside = phi >= 0
        r1, r2 = fit(f, inside)
        phi = step(phi, -nu - r1 + r2, _curvature_coefficients(phi, mu, eta), dt, eps)
        changes.append(int(np.sum((phi >= 0) != inside)))
        if changes[-1] > 0:
            last_change = n
        if n - last_change >= patience:
            break
    return phi, n, changes
