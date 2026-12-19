"""Hand-like scribbles.

`smooth_polyline` turns a few control points into a smooth, slightly wobbly
curve (Catmull-Rom spline + low-frequency noise), so strokes do not look like
straight computer lines.

`hand_scribbles` simulates a user on a COLOR photo (to test colorization on
images where we know the true colors): the photo is over-segmented (SLIC), and
inside each large enough segment we draw one or two curvy strokes that stay
away from the segment border and from strong edges, as a careful user would.
Each stroke gets ONE color (the median color of the photo under it), like a
real brush.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def catmull_rom(pts, samples=12):
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return pts
    P = np.vstack([pts[0], pts, pts[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, samples, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return np.array(out)


def smooth_polyline(pts, wobble=1.2, rng=None):
    """Smooth curve through the control points with a gentle hand tremor."""
    rng = np.random.default_rng(rng)
    c = catmull_rom(pts)
    if wobble and len(c) > 3:
        d = np.gradient(c, axis=0)
        n = np.stack([-d[:, 1], d[:, 0]], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        noise = ndimage.gaussian_filter1d(rng.normal(size=len(c)), sigma=max(2, len(c) / 12), mode="nearest")
        noise *= wobble / (np.abs(noise).max() + 1e-9)
        c = c + n * noise[:, None]
    return c


def draw_strokes(shape, curves, width):
    """Binary mask (h, w) with the curves drawn at the given width."""
    m = Image.new("L", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(m)
    for c in curves:
        d.line([tuple(p) for p in np.asarray(c)], fill=255, width=int(width), joint="curve")
        r = width / 2
        for p in (c[0], c[-1]):  # round caps
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=255)
    return np.asarray(m) > 0


def _walk(free, dist, start, length, rng, step=1.5):
    """Random walk with momentum inside `free`, both directions from start."""
    h, w = free.shape
    theta0 = rng.uniform(0, np.pi)
    halves = []
    for sgn in (1, -1):
        p, th, path = np.array(start, float), theta0 + (0 if sgn > 0 else np.pi), []
        turn, bend = 0.0, sgn * rng.normal(0, 0.0015)
        for _ in range(int(length / 2 / step)):
            turn = 0.95 * turn + rng.normal(0, 0.010) + bend
            th += turn
            q = p + step * np.array([np.cos(th), np.sin(th)])
            x, y = int(round(q[0])), int(round(q[1]))
            if not (0 <= x < w and 0 <= y < h) or not free[y, x]:
                # try to bend along the border instead of stopping at once
                ok = False
                for dth in (0.4, -0.4, 0.8, -0.8):
                    q2 = p + step * np.array([np.cos(th + dth), np.sin(th + dth)])
                    x2, y2 = int(round(q2[0])), int(round(q2[1]))
                    if 0 <= x2 < w and 0 <= y2 < h and free[y2, x2]:
                        th += dth; q = q2; ok = True; break
                if not ok:
                    break
            p = q
            path.append(p.copy())
        halves.append(path)
    pts = halves[1][::-1] + [np.array(start, float)] + halves[0]
    return np.array(pts)


def hand_scribbles(rgb, n_segments=60, width=5, margin=None, min_area=0.003, edge_q=0.90, rng=0):
    """Simulated user scribbles on a color photo.

    Returns (marked_rgb, mask, curves). marked_rgb is the gray image with the
    strokes painted on it (for display); mask marks the stroke pixels.
    """
    from skimage.color import rgb2gray
    from skimage.filters import sobel
    from skimage.segmentation import slic

    rng = np.random.default_rng(rng)
    h, w, _ = rgb.shape
    margin = width + 3 if margin is None else margin
    seg = slic(rgb, n_segments=n_segments, compactness=12, start_label=1)
    grad = np.max([sobel(rgb[..., c]) for c in range(3)], axis=0)
    strong = grad > np.quantile(grad, edge_q)
    strong = ndimage.binary_dilation(strong, iterations=max(1, width // 2 + 1))
    curves, colors = [], []
    for lab in range(1, seg.max() + 1):
        reg = seg == lab
        area = reg.sum()
        if area < min_area * h * w:
            continue
        inner = ndimage.binary_erosion(reg, iterations=margin, border_value=0) & ~strong
        if inner.sum() < 20:
            continue
        dist = ndimage.distance_transform_edt(inner)
        n_str = 1 if area < 0.03 * h * w else (2 if area < 0.08 * h * w else 3)
        for _ in range(n_str):
            cand = np.argwhere(dist >= max(1, 0.5 * dist.max()))
            y, x = cand[rng.integers(len(cand))]
            L = np.clip(1.3 * np.sqrt(area), 30, 0.45 * max(h, w))
            path = _walk(inner, dist, (x, y), L, rng)
            if len(path) < 8:
                continue
            idx = np.linspace(0, len(path) - 1, max(4, len(path) // 10)).astype(int)
            curve = smooth_polyline(path[idx], wobble=0.8, rng=rng)
            m = draw_strokes((h, w), [curve], width)
            col = np.median(rgb[m], axis=0)
            curves.append(curve); colors.append(col)
    gray = rgb2gray(rgb)
    marked = np.repeat(gray[..., None], 3, axis=2)
    mask = np.zeros((h, w), bool)
    for c, col in zip(curves, colors):
        m = draw_strokes((h, w), [c], width)
        marked[m] = col; mask |= m
    return marked, mask, curves
