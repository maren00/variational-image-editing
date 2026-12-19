"""Synthetic segmentation problems with a known answer."""
import numpy as np
import scipy.ndimage as ndi


def wave_mask(n=256):
    """Two regions of similar area separated by a smooth oblique curve."""
    yy, xx = np.mgrid[0:n, 0:n] / n
    return yy > 0.15 + 0.7 * xx + 0.12 * np.sin(2 * np.pi * xx)


def noisy_phantom(mask, mean_in, mean_out, std_in, std_out, rng):
    """Gaussian noise with different means and/or deviations on the mask and outside."""
    f = np.where(mask, mean_in, mean_out).astype(float)
    return f + np.where(mask, std_in, std_out) * rng.standard_normal(mask.shape)


def disks_image(rng, n=192, r=9, ring=24):
    """Two clusters of dark disks (5 and 6) on a bright background. Returns (image, mask)."""
    yy, xx = np.mgrid[0:n, 0:n]
    seg = np.zeros((n, n), dtype=bool)
    for (cx, cy), center in [((55, 55), False), ((135, 135), True)]:
        pts = [(cx + ring * np.cos(2 * np.pi * k / 5 + 0.3), cy + ring * np.sin(2 * np.pi * k / 5 + 0.3))
               for k in range(5)]
        if center:
            pts.append((cx, cy))
        for x0, y0 in pts:
            seg |= (xx - x0) ** 2 + (yy - y0) ** 2 < r ** 2
    f = ndi.gaussian_filter(np.where(seg, 0.45, 0.85), 1.0) + 0.02 * rng.standard_normal((n, n))
    return f, seg


def accuracy(seg, truth):
    """Fraction of correct pixels, up to swapping the two labels."""
    a = float(np.mean(seg == truth))
    return max(a, 1.0 - a)
