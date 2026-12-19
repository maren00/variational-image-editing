import numpy as np

from varedit.colorization import colorize, luminance, rgb_to, synthetic_scribbles, to_rgb
from varedit.colorization.data import synthetic_image


def test_roundtrip():
    rgb = np.random.default_rng(0).random((5, 7, 3))
    for space in ("yiq", "yuv"):
        np.testing.assert_allclose(to_rgb(rgb_to(rgb, space), space), rgb, atol=1e-12)


def test_linear_chroma_spaces_give_identical_results():
    rgb = synthetic_image(32)
    marked, mask = synthetic_scribbles(rgb, n_strokes=8, length=10, rng=0)
    gray = luminance(rgb)
    a = colorize(gray, marked, mask, color_space="yiq")
    b = colorize(gray, marked, mask, color_space="yuv")
    np.testing.assert_allclose(a, b, atol=1e-4)  # equal up to round-off
