"""Shared helpers for the demo scripts: paths, plotting style and result files."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ASSETS = ROOT / "assets"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = (
    "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#6250d6", "#777777")

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "grid.color": "#e5e5e5",
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 130,
})


def show(ax, img, title=None, contour=None, color="#ff3030", **kw):
    """Draw one image panel, optionally with the zero level set of `contour`."""
    if img.ndim == 2:
        kw = {"cmap": "gray", "vmin": 0, "vmax": 1, **kw}
    else:
        img = np.clip(img, 0, 1)
    ax.imshow(img, **kw)
    if contour is not None:
        ax.contour(contour, levels=[0], colors=color, linewidths=1.3)
    if title:
        ax.set_title(title)
    ax.axis("off")


def paint_hole(img, hole, color=(0.9, 0.15, 0.15)):
    """RGB view of a grayscale image with the missing pixels in color."""
    rgb = np.repeat(img[..., None], 3, axis=2)
    rgb[hole] = color
    return rgb


def save_figure(fig, name):
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / name)
    plt.close(fig)
    print(f"saved assets/{name}")


def save_results(name, values):
    """Write the measured numbers next to the figures they belong to."""
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(values, indent=2, default=float)
    (RESULTS / f"{name}.json").write_text(text + "\n", encoding="utf8")
    print(text)
