"""End-to-end colorization: gray image + scribbles -> color image."""
import numpy as np

from . import progress
from .affinity import build_weights
from .color import luminance, rgb_to, to_rgb
from .scribbles import extract_scribbles
from .solvers import solve
from .systems import build_system
from .tv import tv_solve

MODELS = ("quadratic", "tv")


def colorize(gray, marked, mask=None, *, radius=1, affinity="gaussian",
             sigma=None, system="average", lam=None, solver="direct",
             color_space="yiq", tol=1e-6, maxiter=2000, keep_every=0,
             model="quadratic", huber=0.02, tv_tol=1e-5, tv_maxiter=3000,
             return_info=False, verbose=False):
    """Colorize a grayscale image from color scribbles.

    gray:   (H, W) intensities or (H, W, 3) gray RGB, floats in [0, 1].
    marked: (H, W, 3) RGB image with the scribbles drawn on it.
    mask:   boolean scribble mask; detected from gray vs marked if omitted.

    The defaults (Gaussian affinity, 3x3 window, "average" system, direct
    solve, YIQ) reproduce the authors' MATLAB code. See affinity.py,
    systems.py and solvers.py for the other options.

    model="tv" goes beyond the paper: the same affinities, but a (Huber-)Total
    Variation penalty solved with Chambolle-Pock (see tv.py), warm-started from
    the quadratic solution. huber=0 gives pure TV; huber > 0 keeps small chroma
    differences quadratic (smooth gradients) and large ones linear (sharp edges).
    TV always uses hard scribble constraints.

    verbose prints the time of each step and a progress bar per chroma
    channel to stderr (see progress.py).

    Returns the RGB result, plus a dict with the system and per-channel
    SolveResults if return_info is True.
    """
    Y = luminance(gray)
    if mask is None:
        mask = extract_scribbles(gray, marked)
    chroma = rgb_to(marked, color_space)[..., 1:]

    with progress.stage("affinities", verbose):
        W = build_weights(Y, radius=radius, kind=affinity, sigma=sigma)
    with progress.stage("system", verbose):
        sys = build_system(W, mask, kind=system, lam=lam)
    if verbose:
        progress.info(f"{sys.A.shape[0]} unknowns, {int(np.count_nonzero(mask))} "
                      f"scribbled pixels")

    out = np.empty(Y.shape + (3,))
    out[..., 0] = Y
    results = []
    estimate = None
    for c, name in enumerate(color_space[1:].upper()):
        u = chroma[..., c].ravel()[sys.known]
        with progress.solve_bar(f"{name} ({solver})", solver, tol, maxiter, estimate,
                                verbose) as callback:
            res = solve(sys.A, sys.rhs(u), method=solver, tol=tol, maxiter=maxiter,
                        spd=sys.symmetric, keep_every=keep_every, callback=callback)
        x = sys.assemble(res.x, u)
        if model == "tv":
            with progress.solve_bar(f"{name} (TV, Chambolle-Pock)", "tv", tv_tol, tv_maxiter,
                                    None, verbose) as callback:
                res = tv_solve(W, mask, u, x0=x,
                               huber=huber, tol=tv_tol, maxiter=tv_maxiter,
                               keep_every=keep_every, callback=callback)
            x = res.x
        elif model != "quadratic":
            raise ValueError(f"unknown model {model!r}, expected one of {MODELS}")
        out[..., 1 + c] = x.reshape(Y.shape)
        results.append(res)
        estimate = res.total_time

    rgb = np.clip(to_rgb(out, color_space), 0.0, 1.0)
    if return_info:
        return rgb, {"W": W, "system": sys, "results": results, "yc": out}
    return rgb
