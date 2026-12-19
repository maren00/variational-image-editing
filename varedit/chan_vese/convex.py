"""Convex relaxation of the Chan-Vese model, solved with Chambolle-Pock.

For fixed means, the binary problem  min_{u in {0,1}} mu TV(u) + <r, u>  with
r = lam1 (f - c1)^2 - lam2 (f - c2)^2 + nu  is relaxed to u in [0, 1]. The
relaxed problem is convex, so its minimum does not depend on the
initialization, and thresholding u gives a segmentation (Chan, Esedoglu and
Nikolova, 2006). The duality gap certifies how close an iterate is to optimal.
"""
import numpy as np

from ..core.operators import backward_divergence, forward_gradient, total_variation


def chambolle_pock(r, mu, u=None, p=None, iters=300, isotropic=True, tau=0.35, sigma=0.35):
    """Solve min_{0 <= u <= 1} mu TV(u) + <r, u>.

    (u, p) warm-start the primal and dual variables. Returns (u, p, duality gaps).
    """
    u = np.zeros_like(r) if u is None else u.copy()
    p_i, p_j = (np.zeros_like(r), np.zeros_like(r)) if p is None else (p[0].copy(), p[1].copy())
    u_bar = u.copy()
    gaps = []
    for _ in range(iters):
        # Dual ascent, then projection onto the constraint set of p.
        g_i, g_j = forward_gradient(u_bar)
        p_i, p_j = p_i + sigma * g_i, p_j + sigma * g_j
        if isotropic:
            scale = np.maximum(1.0, np.sqrt(p_i ** 2 + p_j ** 2) / mu)
            p_i, p_j = p_i / scale, p_j / scale
        else:
            p_i, p_j = np.clip(p_i, -mu, mu), np.clip(p_j, -mu, mu)
        # Primal descent, projection onto [0, 1], extrapolation.
        div_p = backward_divergence(p_i, p_j)
        u_new = np.clip(u + tau * (div_p - r), 0.0, 1.0)
        u_bar = 2 * u_new - u
        u = u_new
        primal = mu * total_variation(u, isotropic) + float(np.sum(r * u))
        dual = float(np.sum(np.minimum(0.0, r - div_p)))
        gaps.append(primal - dual)
    return u, (p_i, p_j), gaps


def chan_vese_convex(f, mu, nu=0.0, lam1=1.0, lam2=1.0, outer=15, inner=300, isotropic=True):
    """Alternate the relaxed problem for fixed means with the update of the means.
    Returns (u, (c1, c2), duality gaps of all inner iterations)."""
    c1, c2 = f.max(), f.min()
    u, p, all_gaps = None, None, []
    for _ in range(outer):
        r = lam1 * (f - c1) ** 2 - lam2 * (f - c2) ** 2 + nu
        u, p, gaps = chambolle_pock(r, mu, u, p, inner, isotropic)
        all_gaps += gaps
        seg = u > 0.5
        c1, c2 = f[seg].mean(), f[~seg].mean()
    return u, (c1, c2), all_gaps
