"""Guidance vector fields v = (v_i, v_j), one channel at a time."""
import numpy as np

from ..core.operators import forward_gradient


def import_gradients(src, dst, mask):
    """Seamless cloning: gradient of the source in the mask, of the destination elsewhere."""
    s_i, s_j = forward_gradient(src)
    d_i, d_j = forward_gradient(dst)
    return np.where(mask, s_i, d_i), np.where(mask, s_j, d_j)


def mixed_gradients(src, dst, mask):
    """At each masked pixel keep whichever gradient, source or destination, is stronger."""
    s_i, s_j = forward_gradient(src)
    d_i, d_j = forward_gradient(dst)
    use_src = mask & (np.hypot(s_i, s_j) > np.hypot(d_i, d_j))
    return np.where(use_src, s_i, d_i), np.where(use_src, s_j, d_j)


def flattening_field(f, edges):
    """Texture flattening: keep the gradient only on a boolean edge map."""
    g_i, g_j = forward_gradient(f)
    return edges * g_i, edges * g_j


def illumination_field(log_f, mask, beta=0.2, alpha_factor=0.2):
    """Local illumination change: compress the gradients of a log image,
    v = alpha^beta |grad|^(-beta) grad, with alpha proportional to the mean
    gradient magnitude in the mask."""
    g_i, g_j = forward_gradient(log_f)
    mag = np.hypot(g_i, g_j)
    alpha = alpha_factor * mag[mask].mean()
    scale = np.zeros_like(mag)
    nonzero = mag > 0
    scale[nonzero] = (alpha / mag[nonzero]) ** beta
    return scale * g_i, scale * g_j


def discrete_curl(v_i, v_j):
    """Forward-difference curl on the (H-1) x (W-1) cells; zero for a gradient field."""
    return (v_j[1:, :-1] - v_j[:-1, :-1]) - (v_i[:-1, 1:] - v_i[:-1, :-1])
