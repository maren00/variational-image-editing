"""Gradient-domain editing: aligned cloning, mixed gradients, relighting, tiling.

    python demos/poisson.py      writes assets/poisson*.png and results/poisson.json
"""
from common import DATA, np, plt, save_figure, save_results, show

from PIL import Image

from varedit.core import ellipse_mask, load_image, luminance, rmse, sample_image
from varedit.poisson import (aligned_clone, clone, flip_horizontal, import_gradients,
                             mixed_gradients, poisson_hard, relight, seam_jump, seamless_tile)

# Outer eyebrow corners and lip corners (x, y) in the 300 x 300 crops.
PTS_MONA = np.array([[60.0, 85.8], [202.5, 85.0], [157.5, 187.8], [98.2, 190.0]])
PTS_GINEVRA = np.array([[102.5, 61.0], [233.0, 64.0], [194.0, 198.2], [140.8, 195.2]])


def resize(img, box, size=300):
    pil = Image.fromarray(np.round(img * 255).astype(np.uint8)).crop(box)
    return np.asarray(pil.resize((size, size), Image.LANCZOS), dtype=float) / 255


def portrait_swap(results):
    """Align two Leonardo portraits and blend one face into the other."""
    mona = load_image(DATA / "mona_lisa_gray.jpg")[98:398, 45:345]
    ginevra, pts = flip_horizontal(load_image(DATA / "ginevra_gray.jpg")[98:398, 89:389], PTS_GINEVRA)
    swap = aligned_clone(ginevra, mona, pts, PTS_MONA)
    results["seam_jump"] = {k: seam_jump(swap[k], swap["mask"]) for k in ("naive", "feathered", "poisson")}
    results["seam_jump"]["destination"] = seam_jump(mona, swap["mask"])
    return ginevra, mona, swap


def painted_wall():
    """Clone a painting onto bricks with imported and with mixed gradients."""
    brick = sample_image("brick")
    wall = resize(np.repeat(brick[..., None], 3, axis=2), (0, 0, *brick.shape[::-1]))
    wall = 0.25 + 0.7 * wall * np.array([1.0, 0.85, 0.75])
    face = resize(load_image(DATA / "mona_lisa_color.jpg"), (100, 40, 300, 240))
    mask = ellipse_mask(wall.shape, (130, 175), (80, 105))
    return {"naive paste": np.where(mask[..., None], face, wall),
            "imported gradients": clone(face, wall, mask, import_gradients),
            "mixed gradients": clone(face, wall, mask, mixed_gradients)}


def illumination_test(results):
    """Paste a copy of an image with altered lighting back into itself."""
    cat = luminance(sample_image("chelsea"))[22:278, 100:356]
    mask = ellipse_mask(cat.shape, (128, 120), (70, 55))
    ramp = 0.3 * np.arange(256)[None, :] / 256 * np.ones((256, 1))
    results["relit_copy_rmse"] = {}
    for name, src in {"offset and ramp": cat + 0.2 + ramp, "gain 0.7, offset and ramp": 0.7 * cat + 0.2 + ramp}.items():
        out = poisson_hard(cat, *import_gradients(src, cat, mask), mask)
        results["relit_copy_rmse"][name] = {"naive": rmse(src, cat, mask), "poisson": rmse(out, cat, mask)}


def tile_jump(tiled, h, w):
    """Mean |jump| across tile borders, and between all other neighbors."""
    d_i, d_j = np.abs(np.diff(tiled, axis=0)), np.abs(np.diff(tiled, axis=1))
    rows = np.arange(1, tiled.shape[0]) % h == 0
    cols = np.arange(1, tiled.shape[1]) % w == 0
    seam = np.concatenate([d_i[rows].ravel(), d_j[:, cols].ravel()]).mean()
    rest = np.concatenate([d_i[~rows].ravel(), d_j[:, ~cols].ravel()]).mean()
    return float(seam), float(rest)


def main():
    results = {}
    ginevra, mona, swap = portrait_swap(results)
    walls = painted_wall()
    illumination_test(results)

    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.6))
    jump = results["seam_jump"]
    show(axes[0, 0], ginevra, "source (mirrored)")
    show(axes[0, 1], mona, "destination")
    show(axes[0, 2], swap["naive"], f"aligned paste (seam jump {jump['naive']:.3f})")
    show(axes[0, 3], swap["poisson"], f"Poisson (seam jump {jump['poisson']:.3f})")
    for ax, (k, im) in zip(axes[1], walls.items()):
        show(ax, im, k)
    z = (slice(85, 235), slice(55, 205))
    show(axes[1, 3], walls["mixed gradients"][z], "mixed gradients (zoom)")
    fig.tight_layout()
    save_figure(fig, "poisson.png")

    coffee = sample_image("coffee")
    mask = ellipse_mask(coffee.shape, (225, 262), (45, 48)) | ellipse_mask(coffee.shape, (150, 205), (45, 30))
    relit = relight(coffee, mask)
    before, after = luminance(coffee)[mask], luminance(relit)[mask]
    results["highlights_p99"] = {"before": np.percentile(before, 99), "after": np.percentile(after, 99)}

    patch = coffee[10:140, 450:590]
    h, w = patch.shape[0] - 1, patch.shape[1] - 1
    tiles = {"naive": np.tile(patch[:-1, :-1], (3, 3, 1)),
             "seamless": np.tile(seamless_tile(patch)[:-1, :-1], (3, 3, 1))}
    results["tile_border_jump"] = {k: dict(zip(("border", "elsewhere"), tile_jump(t, h, w)))
                                   for k, t in tiles.items()}

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), gridspec_kw={"width_ratios": [1.3, 1.3, 1, 1]})
    show(axes[0], coffee, "original")
    show(axes[1], relit, "highlights reduced on cup and saucer")
    show(axes[2], tiles["naive"], "3 x 3 tiling of a wood patch")
    show(axes[3], tiles["seamless"], "seamless tiling")
    fig.tight_layout()
    save_figure(fig, "poisson_edits.png")
    save_results("poisson", results)


if __name__ == "__main__":
    main()
