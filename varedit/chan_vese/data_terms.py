"""Per-pixel data costs (inside, outside) given the current segmentation.

They are passed to `chan_vese(..., fit=...)` and re-estimated at each iteration.
"""
import numpy as np


def mean_fit(f, inside, lam1=1.0, lam2=1.0):
    """Squared distance to the region means of a grayscale image."""
    c1 = f[inside].mean() if inside.any() else 0.0
    c2 = f[~inside].mean() if (~inside).any() else 0.0
    return lam1 * (f - c1) ** 2, lam2 * (f - c2) ** 2


def mean_fit_vector(f, inside, lam1=1.0, lam2=1.0):
    """Squared Euclidean distance to the region means of a multichannel image."""
    n_channels = f.shape[-1]
    c1 = f[inside].mean(axis=0) if inside.any() else np.zeros(n_channels)
    c2 = f[~inside].mean(axis=0) if (~inside).any() else np.zeros(n_channels)
    return lam1 * np.sum((f - c1) ** 2, axis=-1), lam2 * np.sum((f - c2) ** 2, axis=-1)


def gaussian_fit(f, inside, weight=0.02):
    """Gaussian negative log-likelihood with the mean and variance of each region,
    so regions with equal means but different variances can be separated."""
    costs = []
    for region in (inside, ~inside):
        if region.sum() < 2:  # nearly empty region: make it very unattractive
            costs.append(np.full(f.shape, 1e3))
            continue
        mean, var = f[region].mean(), f[region].var() + 1e-8
        costs.append(weight * ((f - mean) ** 2 / (2 * var) + 0.5 * np.log(var)))
    return costs[0], costs[1]
