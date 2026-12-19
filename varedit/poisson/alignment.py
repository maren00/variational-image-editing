"""Least-squares similarity alignment from point correspondences (points are (x, y))."""
import numpy as np
import scipy.ndimage as ndi


def fit_similarity(P, Q):
    """Scale s, rotation R and translation t minimizing sum ||s R p_k + t - q_k||^2
    (orthogonal Procrustes problem, solved with an SVD; reflections are excluded)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    n = len(P)
    p_bar, q_bar = P.mean(axis=0), Q.mean(axis=0)
    Pc, Qc = P - p_bar, Q - q_bar
    U, D, Vt = np.linalg.svd(Qc.T @ Pc / n)
    S = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / (np.sum(Pc ** 2) / n)
    return s, R, q_bar - s * R @ p_bar


def apply_similarity(P, s, R, t):
    return s * np.asarray(P, float) @ R.T + t


def warp_similarity(src, s, R, t, shape):
    """Resample src (H x W x C) in the destination frame by inverse mapping and
    bilinear interpolation."""
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    X = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(float)
    P = (X - t) @ R / s
    coords = [P[:, 1].reshape(h, w), P[:, 0].reshape(h, w)]
    return np.stack([ndi.map_coordinates(src[..., c], coords, order=1, mode="nearest")
                     for c in range(src.shape[2])], axis=-1)


def flip_horizontal(img, pts, order=(1, 0, 3, 2)):
    """Mirror an image and its landmarks; `order` swaps left and right landmarks."""
    q = np.asarray(pts, float).copy()
    q[:, 0] = img.shape[1] - 1 - q[:, 0]
    return img[:, ::-1].copy(), q[list(order)]
