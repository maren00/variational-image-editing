"""Scribble extraction and synthetic scribble generation."""
import numpy as np
from scipy import ndimage

from .color import gray_to_rgb, luminance


def extract_scribbles(gray, marked, tol=0.01):
    """Scribbled pixels are where the marked image differs from the gray one
    (same rule as the authors' MATLAB code)."""
    gray = np.asarray(gray, dtype=float)
    if gray.ndim == 2:
        gray = gray_to_rgb(gray)
    return np.abs(gray - np.asarray(marked, dtype=float)).sum(axis=-1) > tol


def synthetic_scribbles(rgb, n_strokes=20, length=30, width=3,
                        placement="random", edge_threshold=0.2, rng=None):
    """Draw random strokes on the grayscale version of a ground-truth image.

    Each stroke takes a single color: the ground-truth color at its start
    point, as a user picking one color per stroke would.

    placement:
      "random"   strokes go anywhere, including across object boundaries.
      "interior" strokes stay away from color edges: pixels whose RGB gradient
                 magnitude (summed over channels) exceeds `edge_threshold`,
                 dilated by the brush radius so a stroke never crosses one.

    Returns (marked, mask): the gray image with colored strokes, and the
    boolean scribble mask. Pass the mask to `colorize` explicitly, because a
    stroke on a neutral gray pixel is invisible to `extract_scribbles`.
    """
    rng = np.random.default_rng(rng)
    rgb = np.asarray(rgb, dtype=float)
    h, w = rgb.shape[:2]
    marked = gray_to_rgb(luminance(rgb))
    mask = np.zeros((h, w), dtype=bool)

    r = width // 2
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    brush = dy ** 2 + dx ** 2 <= r ** 2

    if placement == "random":
        allowed = np.ones((h, w), dtype=bool)
    elif placement == "interior":
        gy, gx = np.gradient(rgb, axis=(0, 1))
        edges = np.sqrt(gx ** 2 + gy ** 2).sum(axis=-1) > edge_threshold
        allowed = ~ndimage.binary_dilation(edges, structure=brush)
    else:
        raise ValueError(f"unknown placement {placement!r}")

    starts = np.flatnonzero(allowed)
    if starts.size == 0:
        raise ValueError("no pixels allowed for scribbles")

    dy, dx = dy[brush], dx[brush]

    for _ in range(n_strokes):
        y, x = np.unravel_index(rng.choice(starts), (h, w))
        color = rgb[y, x]
        angle = rng.uniform(0, 2 * np.pi)
        py, px = float(y), float(x)
        for _ in range(length):
            iy, ix = int(round(py)), int(round(px))
            if not (0 <= iy < h and 0 <= ix < w) or not allowed[iy, ix]:
                break
            ys, xs = iy + dy, ix + dx
            ok = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
            ys, xs = ys[ok], xs[ok]
            ok = allowed[ys, xs]
            marked[ys[ok], xs[ok]] = color
            mask[ys[ok], xs[ok]] = True
            angle += rng.normal(scale=0.2)
            py += np.sin(angle)
            px += np.cos(angle)
    return marked, mask
