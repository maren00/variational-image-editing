"""Pixel-wise comparison with the output of another colorization code.

Used to validate the quadratic model against the MATLAB code published with
Levin et al. (2004). That code and its images are not part of this repository;
get them from the authors' project page and pass the three image files:

    python demos/compare_reference.py gray.bmp marked.bmp reference.png
"""
import argparse

from common import np

from varedit.colorization import chroma_rmse, colorize, extract_scribbles, luminance, psnr
from varedit.colorization.io import load_image


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gray")
    p.add_argument("marked", help="the gray image with color scribbles")
    p.add_argument("reference", help="result of the other implementation")
    args = p.parse_args()
    gray, marked, ref = (load_image(f) for f in (args.gray, args.marked, args.reference))
    out = colorize(luminance(gray), marked, extract_scribbles(gray, marked))
    max_diff = np.abs(np.round(out * 255) - np.round(ref * 255)).max()
    print(f"PSNR {psnr(ref, out):.2f} dB, chroma RMSE {chroma_rmse(ref, out):.4f}, max difference {max_diff:.0f}/255")


if __name__ == "__main__":
    main()
