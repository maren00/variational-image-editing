"""Error metrics for images and signals with peak value 1."""
import numpy as np


def rmse(u, ref, region=None):
    """Root-mean-square error, optionally restricted to a boolean region."""
    d = np.asarray(u, dtype=float) - np.asarray(ref, dtype=float)
    if region is not None:
        d = d[region]
    return float(np.sqrt(np.mean(d ** 2)))


def psnr(u, ref, region=None):
    """Peak signal-to-noise ratio in dB, optionally inside a boolean region."""
    e = rmse(u, ref, region)
    return float("inf") if e == 0 else float(20 * np.log10(1.0 / e))
