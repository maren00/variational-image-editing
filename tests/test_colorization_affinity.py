import numpy as np
import pytest

from varedit.colorization import build_weights


@pytest.mark.parametrize("kind", ["gaussian", "correlation"])
@pytest.mark.parametrize("radius", [1, 2])
def test_rows_are_normalized_local_averages(kind, radius):
    Y = np.random.default_rng(0).random((9, 11))
    W = build_weights(Y, radius=radius, kind=kind)
    np.testing.assert_allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0)
    assert W.min() >= 0
    assert np.all(W.diagonal() == 0)

    rows, cols = W.nonzero()
    ry, rx = np.unravel_index(rows, Y.shape)
    cy, cx = np.unravel_index(cols, Y.shape)
    assert np.all(np.abs(ry - cy) <= radius) and np.all(np.abs(rx - cx) <= radius)


def test_gaussian_weights_drop_across_an_edge():
    Y = np.zeros((6, 6))
    Y[:, 3:] = 1.0
    W = build_weights(Y, kind="gaussian")
    r = np.ravel_multi_index((2, 2), Y.shape)  # left of the edge
    same = W[r, np.ravel_multi_index((2, 1), Y.shape)]
    across = W[r, np.ravel_multi_index((2, 3), Y.shape)]
    assert across < 1e-3 * same
