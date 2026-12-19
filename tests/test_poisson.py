import numpy as np
import pytest

from varedit.core import ellipse_mask, forward_gradient
from varedit.poisson import (clone, discrete_curl, fit_similarity, import_gradients, paste_1d,
                             poisson_hard, poisson_soft, seam_jump, seamless_tile)
from varedit.poisson.alignment import apply_similarity

RNG = np.random.default_rng(0)
IMG = RNG.random((32, 36))
MASK = ellipse_mask(IMG.shape, (18, 15), (9, 8))


def test_cloning_removes_harmonic_differences():
    """An offset plus a linear ramp is harmonic, so pasting the altered image gives the original."""
    ramp = 0.3 + 0.01 * np.arange(36)[None, :] + 0.02 * np.arange(32)[:, None]
    v = import_gradients(IMG + ramp, IMG + ramp, MASK)
    np.testing.assert_allclose(poisson_hard(IMG, *v, MASK), IMG, atol=1e-10)
    offset = import_gradients(IMG + 0.3, IMG, MASK)
    np.testing.assert_allclose(poisson_hard(IMG, *offset, MASK), IMG, atol=1e-10)


def test_1d_correction_is_a_straight_line():
    t = np.arange(100)
    f, g = np.sin(t / 15), 0.2 * np.cos(t / 3)
    inside = (t >= 30) & (t < 70)
    correction = (paste_1d(f, g, inside) - g)[inside]
    np.testing.assert_allclose(np.diff(correction, 2), 0, atol=1e-10)


def test_soft_constraint_approaches_the_hard_one():
    v = import_gradients(RNG.random(IMG.shape), IMG, MASK)
    hard = poisson_hard(IMG, *v, MASK)
    errors = [np.abs(poisson_soft(IMG, *v, b * ~MASK, tol=1e-12)[0] - hard).max() for b in (1, 100, 1e4)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-2


def test_curl_of_a_gradient_field_vanishes():
    assert np.abs(discrete_curl(*forward_gradient(IMG))).max() < 1e-12


def test_similarity_is_recovered():
    th = np.deg2rad(20)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    P = RNG.uniform(0, 100, (6, 2))
    s, R_fit, t = fit_similarity(P, apply_similarity(P, 1.5, R, np.array([10.0, -5.0])))
    assert s == pytest.approx(1.5)
    np.testing.assert_allclose(R_fit, R, atol=1e-12)
    np.testing.assert_allclose(t, [10, -5], atol=1e-9)


def test_clone_hides_the_seam_and_keeps_the_outside():
    dst = np.full((32, 36, 3), 0.3)
    src = np.full((32, 36, 3), 0.8)
    out = clone(src, dst, MASK)
    np.testing.assert_allclose(out, dst, atol=1e-10)
    assert seam_jump(np.where(MASK[..., None], src, dst), MASK) == pytest.approx(0.5)


def test_tile_borders_match():
    tile = seamless_tile(IMG)
    np.testing.assert_allclose(tile[0], tile[-1])
    np.testing.assert_allclose(tile[:, 0], tile[:, -1])
