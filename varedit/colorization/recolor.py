"""Recoloring a color photo (paper, Sec. 3 / Fig. 4).

Two groups of constraints:
  keep      pixels outside a rough mask keep their ORIGINAL chroma
  scribbles pixels painted by the user take the NEW chroma
The chroma of every other pixel comes from the same optimization as
colorization. As in the paper, the affinities compare the original colors too
(not only the intensity), so the new color stays on the object.

Solving the same system for a scalar that is 1 on the scribbles and 0 on the
kept pixels gives a soft matte alpha of the recolored region (in [0, 1] because
the weights are positive and sum to one).
"""
import numpy as np
import scipy.sparse as sp

from .affinity import neighbor_offsets, _shift_stack
from .color import rgb_to, to_rgb
from .solvers import solve
from .systems import build_system


def color_weights(yiq, radius=1, beta=1.0):
    """Row-normalized affinities on (Y, beta*I, beta*Q) with the authors'
    adaptive sigma (computed on Y)."""
    h, w, _ = yiq.shape
    n = h * w
    offsets = neighbor_offsets(radius)
    idx = np.arange(n).reshape(h, w)
    nb_idx = _shift_stack(idx, offsets, radius, -1)
    valid = nb_idx >= 0
    feats = [yiq[..., 0], beta * yiq[..., 1], beta * yiq[..., 2]]
    d2 = sum((_shift_stack(f, offsets, radius, 0.0) - f) ** 2 for f in feats)
    Y = yiq[..., 0]
    nbY = _shift_stack(Y, offsets, radius, 0.0)
    cnt = valid.sum(0) + 1
    mean = (np.where(valid, nbY, 0).sum(0) + Y) / cnt
    var = (np.where(valid, (nbY - mean) ** 2, 0).sum(0) + (Y - mean) ** 2) / cnt
    min_d2 = np.where(valid, d2, np.inf).min(0)
    two_sigma2 = np.maximum(np.maximum(0.6 * var, min_d2 / np.log(100)), 2e-6)
    wv = np.where(valid, np.exp(-d2 / two_sigma2), 0.0)
    wv /= wv.sum(0, keepdims=True)
    rows = np.broadcast_to(idx, nb_idx.shape)[valid]
    return sp.csr_matrix((wv[valid], (rows, nb_idx[valid])), shape=(n, n))


def recolor(rgb, scribble_rgb, scribble_mask, keep_mask, beta=1.0, space="yiq"):
    """Return (recolored RGB, alpha). Intensity is unchanged, as in the paper."""
    yiq = rgb_to(rgb, space)
    new = rgb_to(scribble_rgb, space)
    scribble_mask = np.asarray(scribble_mask, bool)
    keep_mask = np.asarray(keep_mask, bool) & ~scribble_mask
    known = scribble_mask | keep_mask
    W = color_weights(yiq, beta=beta)
    sys = build_system(W, known, "average")
    out = yiq.copy()
    for c in (1, 2):
        target = np.where(scribble_mask, new[..., c], yiq[..., c]).ravel()[sys.known]
        out[..., c] = sys.assemble(solve(sys.A, sys.rhs(target)).x, target).reshape(yiq.shape[:2])
    a_known = scribble_mask.ravel()[sys.known].astype(float)
    alpha = np.clip(sys.assemble(solve(sys.A, sys.rhs(a_known)).x, a_known).reshape(yiq.shape[:2]), 0, 1)
    return np.clip(to_rgb(out, space), 0, 1), alpha
