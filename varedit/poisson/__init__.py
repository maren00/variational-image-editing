"""Gradient-domain image editing (Perez, Gangnet and Blake, 2003)."""
from .alignment import fit_similarity, flip_horizontal, warp_similarity
from .editing import (aligned_clone, clone, flatten_texture, monochrome_transfer,
                      relight, seam_jump, seamless_tile)
from .guidance import (discrete_curl, flattening_field, illumination_field,
                       import_gradients, mixed_gradients)
from .solve import paste_1d, poisson_hard, poisson_soft

__all__ = [
    "aligned_clone", "clone", "discrete_curl", "fit_similarity", "flatten_texture",
    "flattening_field", "flip_horizontal", "illumination_field", "import_gradients",
    "mixed_gradients", "monochrome_transfer", "paste_1d", "poisson_hard", "poisson_soft",
    "relight", "seam_jump", "seamless_tile", "warp_similarity",
]
