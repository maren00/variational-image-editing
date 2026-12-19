"""Command line: python -m varedit.colorization gray.png marked.png -o out.png"""
import argparse
import sys
import time

from . import AFFINITIES, MODELS, SOLVERS, SPACES, SYSTEMS, colorize
from .io import load_image, load_mask, save_image


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m varedit.colorization", description=__doc__)
    p.add_argument("gray", help="grayscale input image")
    p.add_argument("marked", help="same image with color scribbles (PNG/BMP)")
    p.add_argument("-o", "--out", default="colorized.png")
    p.add_argument("--mask", help="scribble mask image (default: detect from gray vs marked)")
    p.add_argument("--affinity", choices=AFFINITIES, default="gaussian")
    p.add_argument("--radius", type=int, default=1, help="window radius (1 -> 3x3)")
    p.add_argument("--sigma", type=float, help="fixed Gaussian sigma (default: adaptive)")
    p.add_argument("--system", choices=SYSTEMS, default="average")
    p.add_argument("--lam", type=float, help="soft-constraint weight (default: hard constraints)")
    p.add_argument("--solver", choices=SOLVERS, default="direct")
    p.add_argument("--space", choices=SPACES, default="yiq")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--maxiter", type=int, default=2000)
    p.add_argument("--max-size", type=int, help="downscale inputs to this longest side")
    p.add_argument("--model", choices=MODELS, default="quadratic",
                   help="quadratic (paper) or tv (Huber-TV, Chambolle-Pock)")
    p.add_argument("--huber", type=float, default=0.02, help="Huber parameter for --model tv (0: pure TV)")
    p.add_argument("--tv-tol", type=float, default=1e-5)
    p.add_argument("--tv-maxiter", type=int, default=3000)
    args = p.parse_args(argv)

    gray = load_image(args.gray, args.max_size)
    marked = load_image(args.marked, args.max_size)
    mask = load_mask(args.mask, args.max_size) if args.mask else None
    h, w = gray.shape[:2]
    print(f"{args.gray}: {w}x{h}", file=sys.stderr)
    if args.solver == "direct" and h * w > 500_000:
        print("large image for the direct solver; --max-size 600 gives a quick preview",
              file=sys.stderr)

    t0 = time.perf_counter()
    rgb, info = colorize(gray, marked, mask, radius=args.radius, affinity=args.affinity,
                         sigma=args.sigma, system=args.system, lam=args.lam,
                         solver=args.solver, color_space=args.space, tol=args.tol,
                         maxiter=args.maxiter, model=args.model, huber=args.huber,
                         tv_tol=args.tv_tol, tv_maxiter=args.tv_maxiter,
                         return_info=True, verbose=True)
    elapsed = time.perf_counter() - t0

    save_image(args.out, rgb)
    for name, res in zip("IQ" if args.space == "yiq" else "UV", info["results"]):
        print(f"{name}: {res.method}, {res.iterations} it, "
              f"residual {res.residuals[-1]:.2e}, converged={res.converged}")
    print(f"{info['system'].A.shape[0]} unknowns, {elapsed:.2f}s -> {args.out}")


if __name__ == "__main__":
    main()
