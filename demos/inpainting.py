"""In-painting: harmonic, biharmonic and learned-predictor fills, plus a solver study.

    python demos/inpainting.py      writes assets/inpainting*.png and results/inpainting.json
"""
from common import BLUE, GREEN, ORANGE, np, paint_hole, plt, save_figure, save_results, show

import scipy.sparse.linalg as spla

from varedit.core import laplacian, psnr, reduced_system, sample_image
from varedit.core.images import scratch_mask, square_gray
from varedit.inpainting import (conjugate_gradient, inpaint_biharmonic, inpaint_harmonic,
                                inpaint_linear_prediction, jacobi, steepest_descent)

METHODS = {"harmonic": inpaint_harmonic, "biharmonic": inpaint_biharmonic,
           "linear prediction": inpaint_linear_prediction}


def compare_fills(results):
    """The three priors on a photo and on a periodic texture."""
    cat = square_gray(sample_image("chelsea"), 256)
    yy, xx = np.mgrid[0:128, 0:128]
    texture = (0.5 + 0.2 * np.sin(2 * np.pi * (xx + 0.6 * yy) / 9)
               + 0.15 * np.sin(2 * np.pi * (yy - 0.3 * xx) / 13))
    cases = {"photo": (cat, scratch_mask(cat.shape, np.random.default_rng(2))),
             "texture": (texture, scratch_mask(texture.shape, np.random.default_rng(7)))}
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))
    for row, (name, (img, hole)) in zip(axes, cases.items()):
        results[name] = {"missing_fraction": float(hole.mean())}
        show(row[0], paint_hole(img, hole), f"damaged {name} ({100 * hole.mean():.1f}% missing)")
        for ax, (label, method) in zip(row[1:], METHODS.items()):
            u = method(img, ~hole)
            results[name][label] = psnr(u, img, hole)
            db = results[name][label]
            show(ax, u, f"{label}: " + (f"{db:.2f} dB" if db < 100 else "exact up to round-off"))
    fig.tight_layout()
    save_figure(fig, "inpainting.png")
    return cases["photo"]


def sparse_samples(img, results):
    """Reconstruction from a few random pixels."""
    rng = np.random.default_rng(3)
    results["random_samples"] = {}
    for rho in (0.01, 0.03, 0.10, 0.30):
        kept = rng.random(img.shape) < rho
        results["random_samples"][f"{rho:.2f}"] = {
            "harmonic": psnr(inpaint_harmonic(img, kept), img),
            "biharmonic": psnr(inpaint_biharmonic(img, kept), img)}


def solver_study(img, hole, results):
    """Convergence on the harmonic system, and iterations versus hole size."""
    Q = -laplacian(*img.shape)
    A, b, _ = reduced_system(Q, img.ravel(), ~hole.ravel())
    runs = {"Jacobi": jacobi(A, b, tol=1e-8, maxit=50000)[1],
            "steepest descent": steepest_descent(A, b, tol=1e-8, maxit=50000)[1],
            "conjugate gradient": conjugate_gradient(A, b, tol=1e-8, maxit=50000)[1]}
    results["iterations_to_1e-8"] = {"unknowns": A.shape[0],
                                     **{k: len(h) - 1 for k, h in runs.items()}}

    widths = [8, 16, 32, 64]
    iters, kappas = {"Jacobi": [], "conjugate gradient": []}, []
    h, w = img.shape
    for s in widths:
        square = np.zeros(img.shape, dtype=bool)
        square[h // 2 - s // 2:h // 2 + s // 2, w // 2 - s // 2:w // 2 + s // 2] = True
        A_s, b_s, _ = reduced_system(Q, img.ravel(), ~square.ravel())
        iters["Jacobi"].append(len(jacobi(A_s, b_s, tol=1e-6, maxit=100000)[1]) - 1)
        iters["conjugate gradient"].append(len(conjugate_gradient(A_s, b_s, tol=1e-6, maxit=100000)[1]) - 1)
        low = spla.eigsh(A_s, k=1, sigma=0, which="LM", return_eigenvectors=False)[0]
        high = spla.eigsh(A_s, k=1, which="LA", return_eigenvectors=False)[0]
        kappas.append(high / low)
    slopes = {k: np.polyfit(np.log(widths), np.log(v), 1)[0] for k, v in iters.items()}
    results["hole_scaling"] = {"widths": widths, "iterations_to_1e-6": iters,
                               "condition_number": kappas, "log_log_slope": slopes}

    colors = {"Jacobi": BLUE, "steepest descent": ORANGE, "conjugate gradient": GREEN}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, hist in runs.items():
        left.loglog(np.arange(1, len(hist) + 1), hist, color=colors[k], label=f"{k} ({len(hist) - 1} it.)")
    left.set(xlabel="iteration", ylabel="relative residual", title=f"Scratched photo, {A.shape[0]} unknowns")
    for k, v in iters.items():
        right.loglog(widths, v, "o-", color=colors[k], label=f"{k} (slope {slopes[k]:.2f})")
    right.set(xlabel="side of a square hole (pixels)", ylabel="iterations to 1e-6", title="Cost versus hole size")
    right.set_xticks(widths, [str(s) for s in widths])
    right.minorticks_off()
    for ax in (left, right):
        ax.grid(True)
        ax.legend()
    fig.tight_layout()
    save_figure(fig, "inpainting_solvers.png")


def main():
    results = {}
    img, hole = compare_fills(results)
    sparse_samples(img, results)
    solver_study(img, hole, results)
    save_results("inpainting", results)


if __name__ == "__main__":
    main()
