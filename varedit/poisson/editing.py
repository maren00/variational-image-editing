"""Editing operations built on the Poisson solver. Images are (H, W, 3) in [0, 1]."""
import numpy as np
import scipy.ndimage as ndi
from PIL import Image, ImageDraw

from ..core.images import luminance
from ..core.operators import forward_gradient
from .alignment import fit_similarity, warp_similarity
from .guidance import flattening_field, illumination_field, import_gradients
from .solve import poisson_hard


def clone(src, dst, mask, guidance=import_gradients, clip=True):
    """Poisson cloning of src into dst inside the mask, channel by channel."""
    out = np.stack([poisson_hard(dst[..., c], *guidance(src[..., c], dst[..., c], mask), mask)
                    for c in range(dst.shape[2])], axis=-1)
    return np.clip(out, 0, 1) if clip else out


def quad_mask(points, shape, margin=10):
    """Filled quadrilateral through 4 ordered points, dilated by `margin` pixels."""
    canvas = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in np.asarray(points, float)], fill=255)
    yy, xx = np.mgrid[-margin:margin + 1, -margin:margin + 1]
    return ndi.binary_dilation(np.asarray(canvas) > 127, structure=xx ** 2 + yy ** 2 <= margin ** 2)


def aligned_clone(src, dst, pts_src, pts_dst, margin=10, feather_sigma=3.0):
    """Align src to dst with a similarity fitted on 4 landmarks, then blend the
    quadrilateral they span in three ways. Returns a dict with the mask, the
    warped source and the naive, feathered and Poisson composites."""
    warped = warp_similarity(src, *fit_similarity(pts_src, pts_dst), dst.shape)
    mask = quad_mask(pts_dst, dst.shape, margin)
    alpha = ndi.gaussian_filter(mask.astype(float), feather_sigma)[..., None]
    return {"mask": mask, "warped": warped,
            "naive": np.where(mask[..., None], warped, dst),
            "feathered": alpha * warped + (1 - alpha) * dst,
            "poisson": clone(warped, dst, mask)}


def seam_jump(u, mask):
    """Mean absolute difference between neighbors on opposite sides of the mask boundary."""
    u = u if u.ndim == 3 else u[..., None]
    d_i = mask[1:, :] != mask[:-1, :]
    d_j = mask[:, 1:] != mask[:, :-1]
    jumps = np.concatenate([np.abs(u[1:] - u[:-1])[d_i].ravel(),
                            np.abs(u[:, 1:] - u[:, :-1])[d_j].ravel()])
    return float(jumps.mean())


def flatten_texture(img, mask, keep=0.15, sigma=1.0):
    """Keep only the strongest fraction `keep` of the (smoothed) gradients in the mask.
    Returns (image, edge map)."""
    mag = np.hypot(*forward_gradient(ndi.gaussian_filter(luminance(img), sigma)))
    edges = mag > np.percentile(mag[mask], 100 * (1 - keep))
    out = np.stack([poisson_hard(img[..., c], *flattening_field(img[..., c], edges), mask)
                    for c in range(img.shape[2])], axis=-1)
    return np.clip(out, 0, 1), edges


def relight(img, mask, beta=0.2, alpha_factor=0.2, offset=1e-2):
    """Reduce highlights in the mask by compressing the gradients of the log image."""
    logs = np.log(img + offset)
    out = np.stack([poisson_hard(logs[..., c],
                                 *illumination_field(logs[..., c], mask, beta, alpha_factor), mask)
                    for c in range(img.shape[2])], axis=-1)
    return np.clip(np.exp(out) - offset, 0, 1)


def seamless_tile(img):
    """Make a patch tileable: keep its gradients and impose equal opposite borders."""
    f = img if img.ndim == 3 else img[..., None]
    inside = np.zeros(f.shape[:2], dtype=bool)
    inside[1:-1, 1:-1] = True
    out = np.empty(f.shape, dtype=float)
    for c in range(f.shape[2]):
        ch = f[..., c]
        b = np.array(ch, dtype=float)
        b[0, :] = b[-1, :] = (ch[0, :] + ch[-1, :]) / 2
        b[:, 0] = b[:, -1] = (ch[:, 0] + ch[:, -1]) / 2
        b[0, 0] = b[0, -1] = b[-1, 0] = b[-1, -1] = (ch[0, 0] + ch[0, -1] + ch[-1, 0] + ch[-1, -1]) / 4
        out[..., c] = poisson_hard(b, *forward_gradient(ch), inside)
    return out if img.ndim == 3 else out[..., 0]


def monochrome_transfer(src, dst, mask):
    """Clone the luminance detail of src; all the color comes from dst's boundary."""
    gray = np.repeat(luminance(src)[..., None], dst.shape[2], axis=2)
    return clone(gray, dst, mask)
