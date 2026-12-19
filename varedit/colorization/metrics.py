"""Quality metrics against a ground-truth color image."""
import numpy as np

from .color import rgb_to


def psnr(a, b, peak=1.0):
    mse = np.mean((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) ** 2)
    return np.inf if mse == 0 else 10 * np.log10(peak ** 2 / mse)


def chroma_rmse(truth_rgb, pred_rgb, space="yiq", mask=None):
    """RMSE over the two chroma channels only. Luminance is given to the
    algorithm, so this isolates the error the method is responsible for."""
    d = rgb_to(truth_rgb, space)[..., 1:] - rgb_to(pred_rgb, space)[..., 1:]
    if mask is not None:
        d = d[np.asarray(mask, dtype=bool)]
    return float(np.sqrt(np.mean(d ** 2)))
