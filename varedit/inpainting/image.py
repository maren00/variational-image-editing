"""In-painting of grayscale images.

Every method minimizes 1/2 ||E u||^2 with the known pixels fixed, and only the
operator E changes:

  harmonic            E = grad      membrane; Delta u = 0 in the hole
  biharmonic          E = Delta     thin plate; Delta^2 u = 0 in the hole
  linear prediction   E = I - A     A predicts each pixel from its neighbors with
                                    coefficients learned around the hole
"""
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import binary_dilation

from ..core.operators import laplacian
from ..core.quadratic import solve_constrained_quadratic


def inpaint_harmonic(f, known):
    """Harmonic (Laplace) in-painting. `known` is True where f can be trusted."""
    h, w = f.shape
    return solve_constrained_quadratic(-laplacian(h, w), f.ravel(), known.ravel()).reshape(h, w)


def inpaint_biharmonic(f, known, clip=True):
    """Biharmonic (thin-plate) in-painting. The solution can overshoot the range
    of the data, so it is clipped to [0, 1] unless clip=False."""
    h, w = f.shape
    L = laplacian(h, w)
    u = solve_constrained_quadratic(L.T @ L, f.ravel(), known.ravel()).reshape(h, w)
    return np.clip(u, 0, 1) if clip else u


def inpaint_linear_prediction(f, known, radius=2, band=10, clip=True):
    """In-painting with a learned, non-causal linear predictor.

    Each pixel is modelled as a linear combination of the other pixels of its
    (2 radius + 1)^2 window. The coefficients are fitted by least squares on
    pixels whose whole window is known and that lie within `band` pixels of the
    hole (band=None: everywhere). The hole is then filled by minimizing the
    energy of the prediction error.
    """
    h, w = f.shape
    r = radius
    offsets = [(di, dj) for di in range(-r, r + 1) for dj in range(-r, r + 1) if (di, dj) != (0, 0)]

    # Training pixels: known, with a fully known window inside the image.
    pad_known = np.pad(known, r, constant_values=False)
    train = known.copy()
    for di, dj in offsets:
        train &= pad_known[r + di:r + di + h, r + dj:r + dj + w]
    if band is not None:
        train &= binary_dilation(~known, iterations=band)

    ii, jj = np.nonzero(train)
    X = np.column_stack([f[ii + di, jj + dj] for di, dj in offsets])
    coef, *_ = np.linalg.lstsq(X, f[ii, jj], rcond=None)

    # Sparse prediction-error operator E = I - A (neighbors outside the image are skipped).
    idx = np.arange(h * w).reshape(h, w)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [np.ones(h * w)]
    for (di, dj), a in zip(offsets, coef):
        i0, i1 = max(0, -di), min(h, h - di)
        j0, j1 = max(0, -dj), min(w, w - dj)
        p = idx[i0:i1, j0:j1].ravel()
        q = idx[i0 + di:i1 + di, j0 + dj:j1 + dj].ravel()
        rows.append(p)
        cols.append(q)
        vals.append(np.full(p.size, -a))
    E = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(h * w, h * w))

    u = solve_constrained_quadratic(E.T @ E, f.ravel(), known.ravel()).reshape(h, w)
    return np.clip(u, 0, 1) if clip else u
