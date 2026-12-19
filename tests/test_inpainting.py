import numpy as np
import pytest

from varedit.core import laplacian, psnr, reduced_system
from varedit.inpainting import (conjugate_gradient, gradient_descent, inpaint_biharmonic,
                                inpaint_biharmonic_1d, inpaint_harmonic, inpaint_harmonic_1d,
                                inpaint_linear_prediction, jacobi, steepest_descent)

YY, XX = np.mgrid[0:40, 0:40] / 40
HOLE = np.zeros((40, 40), dtype=bool)
HOLE[12:25, 15:30] = True


def test_harmonic_1d_is_linear_and_biharmonic_1d_is_cubic():
    known = np.ones(30, dtype=bool)
    known[10:20] = False
    t = np.arange(30.0)
    np.testing.assert_allclose(inpaint_harmonic_1d(2 * t + 1, known), 2 * t + 1)
    cubic = (t / 10) ** 3 - (t / 10) ** 2
    np.testing.assert_allclose(inpaint_biharmonic_1d(cubic, known), cubic, atol=1e-8)


def test_harmonic_fill_reproduces_planes_and_obeys_the_maximum_principle():
    plane = 0.2 + 0.3 * XX + 0.4 * YY
    np.testing.assert_allclose(inpaint_harmonic(plane, ~HOLE), plane, atol=1e-10)
    noisy = np.random.default_rng(0).random((40, 40))
    u = inpaint_harmonic(noisy, ~HOLE)
    assert noisy[~HOLE].min() <= u[HOLE].min() and u[HOLE].max() <= noisy[~HOLE].max()


def test_known_pixels_are_untouched():
    f = np.random.default_rng(0).random((40, 40))
    for method in (inpaint_harmonic, inpaint_biharmonic, inpaint_linear_prediction):
        np.testing.assert_allclose(method(f, ~HOLE)[~HOLE], f[~HOLE])


def test_smooth_and_blocky_images():
    """Reference PSNR values inside the hole for two synthetic images."""
    yy, xx = np.mgrid[0:128, 0:128]
    smooth = 0.5 + 0.3 * np.sin(xx / 11.0) * np.cos(yy / 15.0)
    disk = (yy - 64) ** 2 + (xx - 64) ** 2 < 22 ** 2
    blocks = np.full((128, 128), 0.1)
    blocks[20:60, :], blocks[:, 70:100], blocks[80:110, 10:50] = 0.8, 0.3, 0.9
    strips = np.zeros((128, 128), dtype=bool)
    strips[:, 55:62] = strips[64:70, :] = True
    for img, hole, harmonic, biharmonic in ((smooth, disk, 26.04, 37.22), (blocks, strips, 25.93, 29.15)):
        assert psnr(inpaint_harmonic(img, ~hole), img, hole) == pytest.approx(harmonic, abs=0.01)
        assert psnr(inpaint_biharmonic(img, ~hole), img, hole) == pytest.approx(biharmonic, abs=0.01)


def test_iterative_solvers_match_the_direct_solution():
    f = np.random.default_rng(0).random((40, 40))
    A, b, _ = reduced_system(-laplacian(40, 40), f.ravel(), ~HOLE.ravel())
    exact = np.linalg.solve(A.toarray(), b)
    iterations = {}
    for solver in (jacobi, steepest_descent, conjugate_gradient):
        x, hist = solver(A, b, tol=1e-10)
        np.testing.assert_allclose(x, exact, atol=1e-7)
        iterations[solver] = len(hist) - 1
    assert iterations[conjugate_gradient] < iterations[jacobi] / 5


def test_gradient_descent_diverges_beyond_the_stability_limit():
    f = np.random.default_rng(0).random((40, 40))
    A, b, _ = reduced_system(-laplacian(40, 40), f.ravel(), ~HOLE.ravel())
    limit = 2 / np.linalg.eigvalsh(A.toarray())[-1]
    assert gradient_descent(A, b, 0.95 * limit)[1][-1] < 1e-8
    assert gradient_descent(A, b, 1.05 * limit)[1][-1] > 1e3
