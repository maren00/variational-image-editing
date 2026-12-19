import itertools

import numpy as np
import pytest

from varedit.chan_vese import (accuracy, binary_energy, chan_vese, chan_vese_convex, disks_image,
                               gaussian_fit, noisy_phantom, viterbi_two_phase, wave_mask)
from varedit.chan_vese.level_set import dirac, heaviside, level_set_energy, level_set_length

MASK = wave_mask(96)


def test_regularized_dirac_is_the_derivative_of_heaviside():
    t = np.linspace(-3, 3, 13)
    h = 1e-5
    np.testing.assert_allclose((heaviside(t + h) - heaviside(t - h)) / (2 * h), dirac(t), atol=1e-8)


def test_length_of_a_circle():
    yy, xx = np.mgrid[0:256, 0:256]
    phi = 60.0 - np.hypot(xx - 128.0, yy - 128.0)
    assert level_set_length(phi) == pytest.approx(2 * np.pi * 60, rel=0.01)


def test_energy_is_symmetric_without_an_area_term():
    f = noisy_phantom(MASK, 0.6, 0.4, 0.1, 0.1, np.random.default_rng(0))
    phi = np.where(MASK, 1.0, -1.0)
    assert level_set_energy(f, phi) == pytest.approx(level_set_energy(f, -phi))
    assert level_set_energy(f, phi, nu=0.1) != pytest.approx(level_set_energy(f, -phi, nu=0.1), rel=1e-6)


def test_segments_different_means():
    f = noisy_phantom(MASK, 0.6, 0.4, 0.1, 0.1, np.random.default_rng(0))
    phi, _, _ = chan_vese(f, mu=0.2, max_iter=1000)
    assert accuracy(phi >= 0, MASK) > 0.98


def test_variances_need_the_gaussian_data_term():
    f = noisy_phantom(MASK, 0.5, 0.5, 0.03, 0.10, np.random.default_rng(0))
    by_mean, _, _ = chan_vese(f, mu=0.1, max_iter=800)
    by_gauss, _, _ = chan_vese(f, mu=0.1, max_iter=800, fit=gaussian_fit)
    assert accuracy(by_mean >= 0, MASK) < 0.7
    assert accuracy(by_gauss >= 0, MASK) > 0.95


def test_convex_relaxation_is_certified_and_finds_the_disks():
    f, truth = disks_image(np.random.default_rng(3))
    u, _, gaps = chan_vese_convex(f, 0.3, outer=5)
    assert 0 <= gaps[-1] < 1e-2 * gaps[0]
    assert accuracy(u > 0.5, truth) > 0.98


def test_anisotropic_relaxation_is_exact():
    """With anisotropic TV, thresholding the relaxed solution keeps its energy."""
    f, _ = disks_image(np.random.default_rng(3))
    u, means, _ = chan_vese_convex(f, 0.3, outer=8, isotropic=False)
    energies = [binary_energy(f, u > t, 0.3, means=means, isotropic=False) for t in (0.25, 0.5, 0.75)]
    assert np.ptp(energies) < 1e-2


def test_viterbi_matches_brute_force():
    f = np.random.default_rng(0).random(9)
    labels, energy = viterbi_two_phase(f, 0.8, 0.2, gamma=0.1)
    costs = {l: sum((v - (0.8 if b else 0.2)) ** 2 for v, b in zip(f, l))
             + 0.1 * sum(a != b for a, b in zip(l, l[1:])) for l in itertools.product((False, True), repeat=9)}
    best = min(costs, key=costs.get)
    assert energy == pytest.approx(costs[best])
    assert tuple(labels) == best
