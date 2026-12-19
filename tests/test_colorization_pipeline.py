import numpy as np
import pytest

from varedit.colorization import (chroma_rmse, colorize, extract_scribbles, luminance, rgb_to,
                      synthetic_scribbles)
from varedit.colorization.data import isoluminant_image, synthetic_image


@pytest.mark.parametrize("affinity", ["gaussian", "correlation"])
@pytest.mark.parametrize("system", ["average", "least_squares", "laplacian"])
def test_recovers_synthetic_image(affinity, system):
    rgb = synthetic_image(48)
    gray = luminance(rgb)
    marked, mask = synthetic_scribbles(rgb, n_strokes=25, length=15,
                                       placement="interior", rng=1)
    out, info = colorize(gray, marked, mask, affinity=affinity, system=system,
                         return_info=True)
    # Luminance comes from the gray image, chroma at scribbles from the marks.
    np.testing.assert_allclose(info["yc"][..., 0], gray)
    np.testing.assert_allclose(info["yc"][mask, 1:], rgb_to(marked)[mask, 1:], atol=1e-8)
    assert chroma_rmse(rgb, out) < 0.05


def test_extract_scribbles_from_marked_image():
    rgb = synthetic_image(32)
    marked, mask = synthetic_scribbles(rgb, n_strokes=5, length=10, rng=0)
    found = extract_scribbles(luminance(rgb), marked)
    assert found.sum() > 0
    assert np.all(mask[found])  # anything detected really is a scribble


def test_isoluminant_boundary_leaks():
    """Known failure case: no intensity edge, so colors cross the boundary."""
    rgb = isoluminant_image(32)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[16, 4] = True  # one red scribble on the left only
    out = colorize(luminance(rgb), rgb, mask)
    assert out[16, 28, 0] > out[16, 28, 1]  # right half turned red, not green
