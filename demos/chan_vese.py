"""Chan-Vese segmentation: noise, data terms, time stepping and the convex relaxation.

    python demos/chan_vese.py      writes assets/chan_vese*.png and results/chan_vese.json
"""
from common import BLUE, np, plt, save_figure, save_results, show

import scipy.ndimage as ndi
from PIL import Image
from skimage.filters import threshold_otsu

from varedit.chan_vese import (accuracy, binary_energy, chan_vese, chan_vese_convex, disks_image,
                               gaussian_fit, noisy_phantom, wave_mask)
from varedit.core import sample_image


def count_components(img, seg, bright, min_area=1):
    """Connected components of the brighter (or darker) phase."""
    if (img[seg].mean() > img[~seg].mean()) != bright:
        seg = ~seg
    labels, n = ndi.label(seg)
    return int(np.sum(ndi.sum(seg, labels, np.arange(1, n + 1)) >= min_area))


def data_terms(results):
    """Region means against thresholding, then region variances against means."""
    mask = wave_mask()
    by_mean = noisy_phantom(mask, 0.6, 0.4, 0.25, 0.25, np.random.default_rng(2))
    by_var = noisy_phantom(mask, 0.5, 0.5, 0.03, 0.10, np.random.default_rng(4))
    otsu = by_mean > threshold_otsu(by_mean)
    phi_mean, _, _ = chan_vese(by_mean, mu=0.2)
    phi_blind, _, _ = chan_vese(by_var, mu=0.1, max_iter=1500)
    phi_gauss, _, _ = chan_vese(by_var, mu=0.1, max_iter=1500, fit=gaussian_fit)
    acc = {"otsu": accuracy(otsu, mask), "chan_vese_means": accuracy(phi_mean >= 0, mask)}
    acc_var = {"chan_vese_means": accuracy(phi_blind >= 0, mask),
               "chan_vese_gaussian": accuracy(phi_gauss >= 0, mask)}
    results["different_means"], results["different_variances"] = acc, acc_var

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    show(axes[0, 0], by_mean, "means 0.6 / 0.4, noise std 0.25")
    show(axes[0, 1], otsu.astype(float), f"Otsu threshold: {100 * acc['otsu']:.1f}%")
    show(axes[0, 2], by_mean, f"Chan-Vese: {100 * acc['chan_vese_means']:.1f}%", phi_mean)
    show(axes[1, 0], by_var, "equal means, std 0.03 / 0.10", vmin=0.2, vmax=0.8)
    show(axes[1, 1], (phi_blind >= 0).astype(float), f"mean data term: {100 * acc_var['chan_vese_means']:.1f}%")
    show(axes[1, 2], by_var, f"Gaussian data term: {100 * acc_var['chan_vese_gaussian']:.1f}%", phi_gauss,
         vmin=0.2, vmax=0.8)
    fig.tight_layout()
    save_figure(fig, "chan_vese.png")

    results["time_step_accuracy"] = {}
    for scheme in ("explicit", "semi-implicit"):
        for dt in (0.5, 5.0, 50.0):
            phi, _, changes = chan_vese(by_mean, mu=1.0, dt=dt, scheme=scheme, max_iter=800)
            results["time_step_accuracy"][f"{scheme}, dt={dt:g}"] = {
                "accuracy": accuracy(phi >= 0, mask), "label_changes_last_20_it": int(sum(changes[-20:]))}


def coins(results):
    """A real image whose background breaks the two-constant model."""
    raw = sample_image("coins")
    h, w = raw.shape
    img = np.asarray(Image.fromarray((raw * 255).astype(np.uint8)).resize((w // 2, h // 2), Image.LANCZOS),
                     dtype=float) / 255
    flat = np.clip(img - ndi.gaussian_filter(img, 15) + 0.5, 0, 1)
    out = {}
    for name, f in {"raw": img, "flattened": flat}.items():
        phi, _, _ = chan_vese(f, mu=0.2, max_iter=600)
        out[name] = (phi, count_components(f, phi >= 0, bright=True, min_area=30))
    results["coins_found_of_24"] = {k: v[1] for k, v in out.items()}
    return img, out


def local_minima(results):
    """Level sets depend on the initial curve; the convex relaxation does not."""
    disks, _ = disks_image(np.random.default_rng(3))
    mu = 0.3
    yy, xx = np.mgrid[0:disks.shape[0], 0:disks.shape[1]]
    circle = 30.0 - np.hypot(xx - 55.0, yy - 55.0)
    phi_circle, _, _ = chan_vese(disks, mu=mu, phi0=circle, max_iter=3000)
    phi_checker, _, _ = chan_vese(disks, mu=mu, max_iter=3000)
    u, _, gaps = chan_vese_convex(disks, mu)
    segs = {"level set, circle": phi_circle >= 0, "level set, checkerboard": phi_checker >= 0,
            "convex relaxation": u > 0.5}
    results["disks"] = {k: {"energy": binary_energy(disks, s, mu),
                            "components": count_components(disks, s, bright=False)} for k, s in segs.items()}
    results["disks"]["final_duality_gap"] = gaps[-1]
    return disks, phi_circle, u, gaps


def main():
    results = {}
    data_terms(results)
    img, found = coins(results)
    disks, phi_circle, u, gaps = local_minima(results)

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.4), gridspec_kw={"width_ratios": [1.27, 1.27, 1, 1, 1.25]})
    n = results["coins_found_of_24"]
    show(axes[0], img, f"raw image: {n['raw']} components (24 coins)", found["raw"][0], color="#ffd400")
    show(axes[1], img, f"illumination removed: {n['flattened']}", found["flattened"][0], color="#ffd400")
    e = results["disks"]
    show(axes[2], disks, f"level set from a circle: E = {e['level set, circle']['energy']:.0f}", phi_circle)
    show(axes[3], disks, f"convex relaxation: E = {e['convex relaxation']['energy']:.0f}", u - 0.5)
    axes[4].semilogy(gaps, color=BLUE, lw=1)
    axes[4].set(title="duality gap", xlabel="primal-dual iteration")
    axes[4].grid(True)
    fig.tight_layout()
    save_figure(fig, "chan_vese_convex.png")
    save_results("chan_vese", results)


if __name__ == "__main__":
    main()
