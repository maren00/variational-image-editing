"""Pixel affinities w_rs (paper, Eqs. 2-3) as a sparse, row-normalized matrix W.

W[r, s] is the weight of neighbor s in pixel r's weighted average. Rows sum
to one, the diagonal is zero, and W is generally *not* symmetric because each
row is normalized on its own.
"""
import numpy as np
import scipy.sparse as sp

AFFINITIES = ("gaussian", "correlation")


def neighbor_offsets(radius):
    """(dy, dx) offsets of a (2r+1)x(2r+1) window, excluding the center."""
    return [(dy, dx)
            for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if (dy, dx) != (0, 0)]


def _shift_stack(a, offsets, radius, fill):
    """Stack of a shifted by each offset: out[k, y, x] = a[y+dy_k, x+dx_k]."""
    h, w = a.shape
    p = np.pad(a, radius, constant_values=fill)
    return np.stack([p[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
                     for dy, dx in offsets])


def build_weights(Y, radius=1, kind="gaussian", sigma=None, eps=1e-6):
    """Build the (N, N) sparse affinity matrix for intensity image Y.

    kind="gaussian":    w_rs ∝ exp(-(Y(r) - Y(s))^2 / 2σ_r^2).
        With sigma=None, σ_r adapts to the local window variance like the
        authors' code: 2σ_r^2 = max(0.6·var_r, min_s (Y(r)-Y(s))^2 / ln 100,
        2e-6), so the closest neighbor always keeps weight >= 0.01.
        With a number, a single global σ is used.
    kind="correlation": w_rs ∝ 1 + (Y(r) - μ_r)(Y(s) - μ_r) / σ_r^2.
        μ_r, σ_r^2 are the plain (unweighted) window mean and variance; the
        paper weights them by intensity similarity. Negative values are
        clipped to zero.
    """
    Y = np.asarray(Y, dtype=float)
    h, w = Y.shape
    n = h * w
    offsets = neighbor_offsets(radius)
    nbr = _shift_stack(Y, offsets, radius, np.nan)
    cols = _shift_stack(np.arange(n).reshape(h, w), offsets, radius, -1)
    valid = cols >= 0

    window = np.concatenate([Y[None], nbr])
    mu = np.nanmean(window, axis=0)
    var = np.nanvar(window, axis=0)
    diff2 = (nbr - Y) ** 2

    if kind == "gaussian":
        if sigma is None:
            min_diff2 = np.where(valid, diff2, np.inf).min(axis=0)
            two_sigma2 = np.maximum(0.6 * var, min_diff2 / np.log(100))
            two_sigma2 = np.maximum(two_sigma2, 2e-6)
        else:
            two_sigma2 = np.full_like(Y, 2 * sigma ** 2)
        wts = np.exp(-diff2 / two_sigma2)
    elif kind == "correlation":
        wts = np.maximum(1 + (Y - mu) * (nbr - mu) / (var + eps), 0)
    else:
        raise ValueError(f"unknown affinity {kind!r}, expected one of {AFFINITIES}")

    wts = np.where(valid, wts, 0.0)
    total = wts.sum(axis=0)
    wts = wts / np.where(total > 0, total, 1.0)

    rows = np.broadcast_to(np.arange(n).reshape(h, w), wts.shape)
    keep = valid & (wts > 0)
    return sp.csr_matrix((wts[keep], (rows[keep], cols[keep])), shape=(n, n))
