import numpy as np

from varedit.colorization import build_system, build_weights, chroma_rmse, colorize, luminance, solve, synthetic_scribbles
from varedit.colorization.data import synthetic_image
from varedit.colorization.tv import tv_solve


def weak_edge_row(n=60, lo=0.47, hi=0.53):
    """A 1 x n image with a weak intensity edge in the middle and two scribbles."""
    Y = np.where(np.arange(n) < n // 2, lo, hi)[None, :]
    mask = np.zeros((1, n), dtype=bool)
    mask[0, 5] = mask[0, n - 6] = True
    return Y, mask, np.array([-1.0, 1.0])


def test_tv_puts_the_jump_on_a_weak_edge():
    """The quadratic model smears color across a weak edge; TV makes a sharp jump there."""
    Y, mask, u = weak_edge_row()
    W = build_weights(Y, sigma=0.05)
    sys = build_system(W, mask, "average")
    quad = sys.assemble(solve(sys.A, sys.rhs(u)).x, u)
    tv = tv_solve(W, mask, u, x0=quad, tol=1e-8, maxiter=20000).x
    mid = Y.shape[1] // 2
    assert abs(quad[mid - 3]) < 0.3 and abs(quad[mid + 2]) < 0.3       # ramp: near 0 at the edge
    assert tv[mid - 3] < -0.9 and tv[mid + 2] > 0.9                      # jump: full colors
    assert np.abs(np.diff(tv)).argmax() == mid - 1                       # ... exactly at the edge


def test_tv_keeps_constraints_and_lowers_energy():
    Y, mask, u = weak_edge_row()
    W = build_weights(Y, sigma=0.05)
    res = tv_solve(W, mask, u, tol=1e-6, maxiter=5000)
    np.testing.assert_allclose(res.x[mask.ravel()], u)
    assert res.energies[-1] <= res.energies[0] + 1e-9


def test_pipeline_tv_recovers_synthetic_image():
    rgb = synthetic_image(48)
    marked, mask = synthetic_scribbles(rgb, n_strokes=25, length=15, placement="interior", rng=1)
    for huber in (0.0, 0.02):
        out, info = colorize(luminance(rgb), marked, mask, model="tv", huber=huber,
                             tv_maxiter=2000, return_info=True)
        assert chroma_rmse(rgb, out) < 0.06
        assert info["results"][0].method == "tv_chambolle_pock"
