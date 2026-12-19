import numpy as np
import pytest

from varedit.core import (backward_divergence, forward_gradient, gradient_matrices, laplacian,
                          solve_constrained_quadratic)


def test_divergence_is_the_negative_adjoint_of_the_gradient():
    rng = np.random.default_rng(0)
    u = rng.standard_normal((17, 23))
    v_i, v_j = rng.standard_normal((2, 17, 23))
    g_i, g_j = forward_gradient(u)
    lhs = np.sum(g_i * v_i + g_j * v_j)
    assert lhs == pytest.approx(-np.sum(u * backward_divergence(v_i, v_j)), rel=1e-12)


def test_matrix_and_array_operators_agree():
    u = np.random.default_rng(1).standard_normal((9, 12))
    for G, g in zip(gradient_matrices(9, 12), forward_gradient(u)):
        np.testing.assert_allclose(G @ u.ravel(), g.ravel())
    np.testing.assert_allclose(laplacian(9, 12) @ u.ravel(),
                               backward_divergence(*forward_gradient(u)).ravel(), atol=1e-12)


def test_constrained_minimizer_matches_dense_kkt():
    rng = np.random.default_rng(2)
    Q = -laplacian(5, 6).toarray()
    f, c = rng.random(30), rng.standard_normal(30)
    known = rng.random(30) < 0.3
    k = np.flatnonzero(known)
    C = np.eye(30)[k]
    kkt = np.block([[Q, C.T], [C, np.zeros((k.size, k.size))]])
    expected = np.linalg.solve(kkt, np.concatenate([c, f[k]]))[:30]
    np.testing.assert_allclose(solve_constrained_quadratic(Q, f, known, c), expected, atol=1e-10)
