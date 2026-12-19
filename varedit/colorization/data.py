"""Synthetic test images, so tests and demos run without downloading data."""
import numpy as np

from .color import luminance


def synthetic_image(size=128, seed=0):
    """Shaded background with a few colored shapes that differ in luminance."""
    rng = np.random.default_rng(seed)
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w] / size
    shade = 0.75 + 0.25 * yy[..., None]
    img = np.array([0.55, 0.7, 0.9]) * shade  # sky-blue background

    shapes = [
        (lambda: (xx - 0.3) ** 2 + (yy - 0.35) ** 2 < 0.15 ** 2, [0.85, 0.2, 0.15]),
        (lambda: (abs(xx - 0.7) < 0.15) & (abs(yy - 0.3) < 0.12), [0.95, 0.85, 0.2]),
        (lambda: ((xx - 0.55) / 0.3) ** 2 + ((yy - 0.75) / 0.12) ** 2 < 1, [0.15, 0.45, 0.15]),
    ]
    for inside, color in shapes:
        m = inside()
        jitter = 1 + 0.03 * rng.standard_normal((h, w, 1))
        img[m] = (np.array(color) * (0.8 + 0.2 * (1 - yy[..., None])) * jitter)[m]
    return np.clip(img, 0, 1)


def isoluminant_image(size=128):
    """Red left half, green right half, both with the same luminance.

    The method only sees intensity edges, so it cannot separate the two halves:
    a scribble on one side leaks into the other. Useful as a failure case.
    """
    red = np.array([0.8, 0.2, 0.2])
    target = luminance(red)
    # Solve for the green channel giving the same luma as `red`.
    g = (target - 0.299 * 0.2 - 0.114 * 0.2) / 0.587
    green = np.array([0.2, g, 0.2])
    img = np.empty((size, size, 3))
    img[:, : size // 2] = red
    img[:, size // 2:] = green
    return img
