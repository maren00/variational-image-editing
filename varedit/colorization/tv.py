"""Total Variation colorization (an extension of the paper), solved with Chambolle-Pock.

The paper's quadratic cost penalizes *squared* differences between neighbors,
so spreading a color jump over many pixels is cheaper than one sharp jump:
across weak intensity edges the color bleeds. We keep the paper's affinities
but penalize *absolute* differences (a weighted, graph Total Variation):

    min_u  sum_{(r,s) in E} g_rs * phi(u_r - u_s)    s.t.  u = scribble color on S

  E     pairs of neighbors in the (2r+1)x(2r+1) window, each pair once
  g_rs  symmetrized paper affinity (W_rs + W_sr) / 2: small across intensity edges
  phi   |t| (TV), or the Huber function with parameter `huber` > 0:
        t^2 / (2 huber) for |t| <= huber, |t| - huber / 2 otherwise
        (quadratic for small differences, so smooth color gradients survive,
         linear for large ones, so edges stay sharp)

With TV a jump costs the same however it is spread, so the minimizer puts each
color boundary where g is smallest: on the intensity edge, even a weak one.

The problem is convex but not differentiable, so it is not a linear system.
Write it as min_u F(Ku) + G(u) with K = diag(g) D (D = edge difference
operator), F = sum phi, G = indicator of the constraint set C. Its saddle-point
form is

    min_u max_{|p_e| <= 1}  <K u, p> - (huber / 2) ||p||^2 + G(u)

and the Chambolle-Pock iterations (same scheme as TV denoising) are

    p     <- clip( (p + sigma K u_bar) / (1 + sigma huber), -1, 1 )   dual ascent + prox of F*
    u_new <- Proj_C( u - tau K^T p )                                  primal descent + prox of G
    u_bar <- 2 u_new - u                                              extrapolation

with diagonal step sizes (Pock & Chambolle, ICCV 2011): sigma_e = 1 / (2 g_e)
and tau_j = 1 / sum_{e touching j} g_e, which converge without having to
estimate ||K|| and cope with weights that span many orders of magnitude.

References: A. Chambolle, T. Pock, "A first-order primal-dual algorithm for
convex problems with applications to imaging", JMIV 2011; T. Pock,
A. Chambolle, "Diagonal preconditioning for first order primal-dual algorithms
in convex optimization", ICCV 2011.
"""
import time

import numpy as np
import scipy.sparse as sp

from .solvers import SolveResult


def edge_operator(W):
    """Weighted difference operator K (|E| x N) from a row-normalized affinity
    matrix W: (K u)_e = g_e (u_s - u_r) for each neighbor pair r < s."""
    S = sp.triu(0.5 * (W + W.T), k=1).tocoo()
    g = S.data
    m, n = g.size, W.shape[0]
    rows = np.repeat(np.arange(m), 2)
    cols = np.column_stack([S.row, S.col]).ravel()
    vals = np.column_stack([-g, g]).ravel()
    K = sp.csr_matrix((vals, (rows, cols)), shape=(m, n))
    return K, g


def _energy(Kd, g, u, huber):
    """Primal objective sum_e g_e phi(u_s - u_r)."""
    d = np.abs(Kd @ u)  # unweighted differences |u_s - u_r|
    if huber > 0:
        phi = np.where(d <= huber, d ** 2 / (2 * huber), d - huber / 2)
    else:
        phi = d
    return float(g @ phi)


def tv_solve(W, known_mask, u_known, x0=None, huber=0.0, tol=1e-5, maxiter=3000,
             check_every=10, keep_every=0, callback=None):
    """Solve the constrained (Huber-)TV problem for one chroma channel.

    W:          (N, N) affinity matrix from build_weights (the paper's weights)
    known_mask: boolean scribble mask (flat or 2-D)
    u_known:    scribble values, one per True entry of known_mask (flat order)
    x0:         starting image (flat), e.g. the quadratic solution; zeros if None
    huber:      0 for pure TV, > 0 for Huber-TV (in chroma units)
    tol:        stop when ||u_k - u_{k-check_every}|| / ||u_k|| < tol

    Returns a SolveResult: `residuals` holds the relative change at each check
    (so progress.solve_bar works unchanged), `energies` the primal objective.
    """
    known = np.asarray(known_mask, dtype=bool).ravel()
    n = W.shape[0]
    K, g = edge_operator(W)
    Kd = sp.csr_matrix((np.sign(K.data), K.indices, K.indptr), shape=K.shape)  # unweighted D
    KT = K.T.tocsr()

    # Diagonal preconditioning: sigma_e = 1/sum_j |K_ej|, tau_j = 1/sum_e |K_ej|.
    gs = np.maximum(g, 1e-12)
    sigma = 1.0 / (2.0 * gs)
    deg = np.asarray(abs(K).sum(axis=0)).ravel()
    tau = 1.0 / np.maximum(deg, 1e-12)
    # Huber in the dual: with z_e = g_e d_e, g_e * huber_h(d_e) = huber_{g_e h}(z_e),
    # whose conjugate is (g_e h / 2) p_e^2 on |p_e| <= 1.
    hdual = huber * g if huber > 0 else None

    u = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    u[known] = u_known
    ubar = u.copy()
    p = np.zeros(K.shape[0])

    t0 = time.perf_counter()
    res = SolveResult(u, "tv_chambolle_pock", False)
    res.energies = [_energy(Kd, g, u, huber)]
    res.residuals.append(1.0)
    res.times.append(0.0)
    if keep_every:
        res.iterates.append((0, u.copy()))
    u_check = u.copy()

    for it in range(1, maxiter + 1):
        q = p + sigma * (K @ ubar)
        if hdual is not None:
            q /= 1.0 + sigma * hdual
        p = np.clip(q, -1.0, 1.0)
        u_new = u - tau * (KT @ p)
        u_new[known] = u_known
        ubar = 2.0 * u_new - u
        u = u_new
        if keep_every and it % keep_every == 0:
            res.iterates.append((it, u.copy()))
        if it % check_every == 0:
            change = np.linalg.norm(u - u_check) / max(np.linalg.norm(u), 1e-12)
            u_check = u.copy()
            res.residuals.append(change)
            res.times.append(time.perf_counter() - t0)
            res.energies.append(_energy(Kd, g, u, huber))
            if callback:
                callback(it, change)
            if change < tol:
                res.converged = True
                break

    res.x = u
    res.total_time = time.perf_counter() - t0
    return res
