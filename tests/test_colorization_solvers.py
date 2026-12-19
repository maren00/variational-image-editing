import numpy as np
import pytest

from varedit.colorization import build_system, build_weights, solve
from varedit.colorization.solvers import pyamg
from varedit.colorization.systems import full_operator


def _problem(kind, lam=None, seed=0):
    rng = np.random.default_rng(seed)
    Y = rng.random((8, 8))
    mask = np.zeros(Y.shape, dtype=bool)
    mask[1, 1] = mask[6, 5] = mask[3, 6] = True
    W = build_weights(Y)
    sys = build_system(W, mask, kind=kind, lam=lam)
    u = rng.uniform(-0.3, 0.3, sys.known.size)
    return W, mask, sys, u


@pytest.mark.parametrize("kind", ["least_squares", "laplacian"])
def test_elimination_matches_dense_kkt(kind):
    W, mask, sys, u = _problem(kind)
    Q = full_operator(W, kind).toarray()
    n, k = Q.shape[0], sys.known
    # min x^T Q x  s.t.  C x = u   ->   [[2Q, C^T], [C, 0]] [x; mu] = [0; u]
    C = np.zeros((k.size, n))
    C[np.arange(k.size), k] = 1
    K = np.block([[2 * Q, C.T], [C, np.zeros((k.size, k.size))]])
    x_kkt = np.linalg.solve(K, np.concatenate([np.zeros(n), u]))[:n]

    x = sys.assemble(solve(sys.A, sys.rhs(u)).x, u)
    np.testing.assert_allclose(x, x_kkt, atol=1e-8)


def test_average_system_satisfies_averaging_rows():
    W, mask, sys, u = _problem("average")
    x = sys.assemble(solve(sys.A, sys.rhs(u)).x, u)
    free = sys.free
    np.testing.assert_allclose(x[free], (W @ x)[free], atol=1e-10)
    np.testing.assert_allclose(x[sys.known], u)


@pytest.mark.parametrize("kind", ["average", "least_squares", "laplacian"])
def test_constant_scribbles_give_constant_image(kind):
    _, _, sys, u = _problem(kind)
    u[:] = 0.2
    x = sys.assemble(solve(sys.A, sys.rhs(u)).x, u)
    np.testing.assert_allclose(x, 0.2, atol=1e-8)


@pytest.mark.parametrize("kind", ["least_squares", "laplacian"])
def test_large_lambda_soft_constraints_approach_hard(kind):
    _, _, hard, u = _problem(kind)
    _, _, soft, _ = _problem(kind, lam=1e6)
    x_hard = hard.assemble(solve(hard.A, hard.rhs(u)).x, u)
    x_soft = soft.assemble(solve(soft.A, soft.rhs(u)).x, u)
    np.testing.assert_allclose(x_soft, x_hard, atol=1e-4)


def test_soft_constraints_rejected_for_average():
    with pytest.raises(ValueError):
        _problem("average", lam=10.0)


ITERATIVE = ["jacobi", "gauss_seidel", "cg", "gmres", "bicgstab", "ilu_gmres", "amg", "amg_cg"]


@pytest.mark.parametrize("method", ITERATIVE)
@pytest.mark.parametrize("kind", ["average", "laplacian"])
def test_iterative_solvers_match_direct(method, kind):
    if method.startswith("amg") and pyamg is None:
        pytest.skip("pyamg not installed")
    _, _, sys, u = _problem(kind)
    b = sys.rhs(u)
    if kind == "average" and method in ("cg", "amg", "amg_cg"):
        with pytest.raises(ValueError):
            solve(sys.A, b, method=method, spd=sys.symmetric)
        return
    ref = solve(sys.A, b).x
    res = solve(sys.A, b, method=method, tol=1e-10, maxiter=20000, spd=sys.symmetric)
    assert res.converged
    assert res.residuals[0] == pytest.approx(1.0)
    np.testing.assert_allclose(res.x, ref, atol=1e-6)


def test_keep_every_stores_snapshots():
    _, _, sys, u = _problem("average")
    res = solve(sys.A, sys.rhs(u), method="jacobi", tol=1e-12, maxiter=20, keep_every=5)
    assert [i for i, _ in res.iterates] == [0, 5, 10, 15, 20]
