"""Image loading and saving. Images are float arrays in [0, 1]."""
import numpy as np
from PIL import Image


def load_image(path, max_size=None):
    """Load an image as (H, W, 3) float RGB, optionally downscaled so that
    its longest side is at most `max_size` pixels."""
    img = Image.open(path).convert("RGB")
    if max_size is not None and max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    return np.asarray(img, dtype=float) / 255.0


def save_image(path, img):
    """Save a 2-D or (H, W, 3) float image in [0, 1]. Use PNG/BMP for
    scribble images: lossy formats smear the scribble colors."""
    arr = np.clip(np.asarray(img, dtype=float), 0.0, 1.0)
    Image.fromarray(np.round(arr * 255).astype(np.uint8)).save(path)


def load_mask(path, max_size=None):
    """Load a binary mask (any non-black pixel is True), optionally downscaled
    like `load_image` so it stays aligned with the images."""
    img = Image.open(path).convert("L")
    if max_size is not None and max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.NEAREST)
    return np.asarray(img) > 0
