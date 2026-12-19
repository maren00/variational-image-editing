"""Luminance/chrominance color spaces.

Both spaces share the same luma row (BT.601), so they only differ by a linear
map on the two chroma channels. Because the colorization operator acts on each
chroma channel independently and linearly, YIQ and YUV give *identical* RGB
results with hard constraints (see tests/test_color.py).
"""
import numpy as np

_RGB_TO = {
    # Used by the authors' MATLAB code (rgb2ntsc).
    "yiq": np.array([[0.299, 0.587, 0.114],
                     [0.596, -0.274, -0.322],
                     [0.211, -0.523, 0.312]]),
    # The space named in the paper.
    "yuv": np.array([[0.299, 0.587, 0.114],
                     [-0.14713, -0.28886, 0.436],
                     [0.615, -0.51499, -0.10001]]),
}
_TO_RGB = {k: np.linalg.inv(m) for k, m in _RGB_TO.items()}

SPACES = tuple(_RGB_TO)


def rgb_to(rgb, space="yiq"):
    """(H, W, 3) RGB in [0, 1] -> (H, W, 3) luma + 2 chroma channels."""
    return np.asarray(rgb, dtype=float) @ _RGB_TO[space].T


def to_rgb(ych, space="yiq"):
    """Inverse of rgb_to. Not clipped."""
    return np.asarray(ych, dtype=float) @ _TO_RGB[space].T


def luminance(img):
    """Luma of an RGB image, or the image itself if it is already 2-D."""
    img = np.asarray(img, dtype=float)
    if img.ndim == 2:
        return img
    return img @ _RGB_TO["yiq"][0]


def gray_to_rgb(y):
    """Stack a 2-D intensity image into a 3-channel gray RGB image."""
    return np.repeat(np.asarray(y, dtype=float)[..., None], 3, axis=-1)
