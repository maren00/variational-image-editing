"""Image loading and simple masks. Images are float arrays in [0, 1]."""
import numpy as np
from PIL import Image, ImageDraw

LUMA = np.array([0.299, 0.587, 0.114])


def load_image(path):
    """Load an image file as (H, W, 3) float RGB."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=float) / 255


def save_image(path, img):
    arr = np.clip(np.asarray(img, dtype=float), 0, 1)
    Image.fromarray(np.round(arr * 255).astype(np.uint8)).save(path)


def luminance(rgb):
    """BT.601 luma of an RGB image (2-D input is returned unchanged)."""
    rgb = np.asarray(rgb, dtype=float)
    return rgb if rgb.ndim == 2 else rgb[..., :3] @ LUMA


def sample_image(name):
    """One of the images bundled with scikit-image, as floats in [0, 1]."""
    from skimage import data
    return getattr(data, name)().astype(float) / 255


def square_gray(img, size):
    """Center-crop to a square, resize to size x size and convert to luminance."""
    h, w = img.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    crop = np.round(img[top:top + s, left:left + s] * 255).astype(np.uint8)
    small = np.asarray(Image.fromarray(crop).resize((size, size), Image.LANCZOS), dtype=float) / 255
    return np.clip(luminance(small), 0, 1)


def ellipse_mask(shape, center, axes):
    """Boolean mask of a filled ellipse; center = (x, y), axes = half-axes in pixels."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return ((xx - center[0]) / axes[0]) ** 2 + ((yy - center[1]) / axes[1]) ** 2 <= 1.0


def scratch_mask(shape, rng, n_strokes=5, width=(3, 7), n_blobs=2, radius=(6, 12)):
    """Random damage (True = missing): thick polylines plus filled ellipses."""
    h, w = shape
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    for _ in range(n_strokes):
        pts = [(float(rng.uniform(0.1 * w, 0.9 * w)), float(rng.uniform(0.1 * h, 0.9 * h)))
               for _ in range(3)]
        draw.line(pts, fill=255, width=int(rng.integers(width[0], width[1] + 1)), joint="curve")
    for _ in range(n_blobs):
        cx, cy = rng.uniform(0.15 * w, 0.85 * w), rng.uniform(0.15 * h, 0.85 * h)
        rx, ry = rng.uniform(radius[0], radius[1], size=2)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
    return np.asarray(canvas) > 127
