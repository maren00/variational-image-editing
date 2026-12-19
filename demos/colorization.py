"""Colorization from scribbles: quadratic model, Huber-TV, and solver convergence.

The strokes are simulated: a color photo is converted to gray, and each stroke
takes the true color of the region it is drawn in, so the result can be scored.

    python demos/colorization.py     writes assets/colorization*.png and results/colorization.json
"""
import time
from concurrent.futures import ProcessPoolExecutor

from common import BLUE, GREEN, ORANGE, PURPLE, RED, np, plt, save_figure, save_results, show

from varedit.colorization import (SYSTEMS, build_system, build_weights, chroma_rmse, colorize, luminance,
                                  psnr, rgb_to, solve, synthetic_scribbles, to_rgb, tv_solve)
from varedit.colorization.data import isoluminant_image, synthetic_image
from varedit.colorization.solvers import pyamg
from varedit.colorization.strokes import hand_scribbles
from varedit.core import sample_image

MODELS = {"quadratic": dict(model="quadratic"),
          "pure TV": dict(model="tv", huber=0.0),
          "Huber-TV": dict(model="tv", huber=0.02)}


def score(truth, rgb):
    return {"psnr": psnr(truth, rgb), "chroma_rmse": chroma_rmse(truth, rgb)}


def load_photo(name):
    """(original, gray image with strokes, stroke mask); the strokes are the same on every run."""
    truth = sample_image(name)
    marked, mask, _ = hand_scribbles(truth, rng=0)
    return truth, marked, mask


def run_model(name, model):
    truth, marked, mask = load_photo(name)
    return colorize(luminance(truth), marked, mask, **MODELS[model])


def photos(results, workers=6):
    """Quadratic model and TV variants on three photos, with the same strokes."""
    names = ("coffee", "chelsea", "rocket")
    with ProcessPoolExecutor(workers) as pool:
        jobs = {(n, m): pool.submit(run_model, n, m) for m in reversed(MODELS) for n in names}
        out = {key: job.result() for key, job in jobs.items()}
    runs, results["photos"] = {}, {}
    for name in names:
        truth, marked, mask = load_photo(name)
        gray = np.repeat(luminance(truth)[..., None], 3, axis=2)
        runs[name] = (truth, marked, {m: out[name, m] for m in MODELS})
        results["photos"][name] = {"scribbled_fraction": float(mask.mean()), "gray input": score(truth, gray),
                                   **{m: score(truth, out[name, m]) for m in MODELS}}
        print(name, results["photos"][name], flush=True)
    return runs


def systems(results):
    """The three quadratic objectives on the same strokes."""
    truth, marked, mask = load_photo("coffee")
    results["systems_coffee"] = {s: score(truth, colorize(luminance(truth), marked, mask, system=s))
                                 for s in SYSTEMS}


def weak_edge(results):
    """One-dimensional picture of why TV helps: a color step at a faint intensity edge."""
    n = 60
    Y = np.where(np.arange(n) < n // 2, 0.47, 0.53)[None, :]
    mask = np.zeros((1, n), dtype=bool)
    mask[0, 5] = mask[0, n - 6] = True
    W = build_weights(Y, sigma=0.05)
    u = np.array([-1.0, 1.0])
    sys_ = build_system(W, mask, "average")
    quad = sys_.assemble(solve(sys_.A, sys_.rhs(u)).x, u)
    return Y[0], quad, {h: tv_solve(W, mask, u, x0=quad, huber=h, tol=1e-8, maxiter=20000).x for h in (0.0, 0.02)}


def convergence(results):
    """Relative residual per iteration for the symmetric (graph Laplacian) system."""
    rgb = synthetic_image(128)
    marked, mask = synthetic_scribbles(rgb, n_strokes=30, length=32, placement="interior", rng=0)
    Y = luminance(rgb)
    sys_ = build_system(build_weights(Y), mask, "laplacian")
    chroma = rgb_to(marked)[..., 1:]
    b = [sys_.rhs(chroma[..., c].ravel()[sys_.known]) for c in range(2)]
    methods = {"jacobi": BLUE, "gauss_seidel": ORANGE, "cg": GREEN}
    if pyamg is not None:
        methods["amg_cg"] = RED
    runs, iters = {}, {}
    for m in methods:
        runs[m] = solve(sys_.A, b[0], method=m, tol=1e-6, maxiter=2000, spd=True)
        iters[m] = {"iterations": runs[m].iterations, "converged": runs[m].converged,
                    "final_residual": runs[m].residuals[-1]}
    results["solvers"] = {"unknowns": sys_.A.shape[0], "tolerance": 1e-6, "max_iterations": 2000, **iters}

    shown = [m for m in ("jacobi", "cg", "amg_cg") if m in methods]
    steps = (5, 20, 100)
    fig = plt.figure(figsize=(12.5, 1.9 * len(shown) + 0.4))
    grid = fig.add_gridspec(len(shown), 6, width_ratios=[1, 1, 1, 1, 0.6, 2.6], wspace=0.06, hspace=0.12)
    for r, m in enumerate(shown):
        res = [solve(sys_.A, b_c, method=m, tol=1e-12, maxiter=max(steps), spd=True, keep_every=1) for b_c in b]
        ax = fig.add_subplot(grid[r, 0])
        ax.imshow(np.clip(marked, 0, 1))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(m.replace("_", "-").upper() if m != "jacobi" else "Jacobi")
        ax.spines[:].set_visible(False)
        if r == 0:
            ax.set_title("scribbles")
        for c, k in enumerate(steps):
            ch = [sys_.assemble(s.iterates[min(k, len(s.iterates) - 1)][1],
                                chroma[..., i].ravel()[sys_.known]).reshape(Y.shape) for i, s in enumerate(res)]
            show(fig.add_subplot(grid[r, 1 + c]), to_rgb(np.dstack([Y, *ch])), f"iteration {k}" if r == 0 else None)
    ax = fig.add_subplot(grid[:, 5])
    for m, color in methods.items():
        ax.loglog(np.arange(1, len(runs[m].residuals) + 1), runs[m].residuals, color=color,
                  label=m.replace("_", "-"))
    ax.set(xlabel="iteration", ylabel="relative residual", title=f"{sys_.A.shape[0]} unknowns")
    ax.grid(True)
    ax.legend()
    save_figure(fig, "colorization_solvers.png")


def main():
    t0 = time.perf_counter()
    results = {}
    runs = photos(results)

    truth, marked, out = runs["coffee"]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.1))
    for ax, im, t in zip(axes, (marked, out["quadratic"], truth),
                         ("grayscale photo with color scribbles", "colorized", "original photo")):
        show(ax, im, t)
    fig.tight_layout()
    save_figure(fig, "hero.png")

    systems(results)
    Y, quad, tv = weak_edge(results)
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.6))
    for row, name in zip(axes, ("chelsea", "rocket")):
        truth, marked, out = runs[name]
        r = results["photos"][name]
        show(row[0], marked, f"scribbles ({100 * r['scribbled_fraction']:.1f}% of pixels)")
        for ax, k in zip(row[1:], ("quadratic", "Huber-TV")):
            show(ax, out[k], f"{k}: {r[k]['psnr']:.2f} dB")
        show(row[3], truth, "original")
    fig.tight_layout()
    save_figure(fig, "colorization_photos.png")

    iso = isoluminant_image(64)
    mask = np.zeros(iso.shape[:2], dtype=bool)
    mask[20:44, 12:15] = mask[20:44, 50:53] = True
    leak = colorize(luminance(iso), iso, mask)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.5, 3), gridspec_kw={"width_ratios": [2.4, 1, 1]})
    a.plot(quad, color=BLUE, label="quadratic")
    a.plot(tv[0.0], color=RED, label="pure TV")
    a.plot(tv[0.02], color=PURPLE, ls="--", label="Huber-TV")
    a.axvline(29.5, color="#999999", lw=1, ls=":")
    a.set(xlabel="pixel", ylabel="chroma", title="one image row: faint intensity edge (0.47 to 0.53) at the dotted line")
    a.legend()
    show(b, iso, "two colors, same luminance")
    show(c, leak, "colorized from one stroke per side")
    fig.tight_layout()
    save_figure(fig, "colorization_tv.png")

    convergence(results)
    save_results("colorization", results)
    print(f"{time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
