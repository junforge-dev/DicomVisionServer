"""Cache identities for transient numeric images without a registration token."""
import hashlib

import numpy as np


def pixel_content_token(pixels: np.ndarray) -> str:
    # A temporary plane can be freed before the next preview. Its Python id
    # can then be reused, and even a live writable array can change in place.
    digest = hashlib.sha256()
    if pixels.flags.c_contiguous or pixels.ndim <= 2:
        digest.update(np.ascontiguousarray(pixels))
    else:
        # Do not duplicate a whole non-contiguous volume for its cache key.
        for plane in pixels:
            digest.update(np.ascontiguousarray(plane))
    return f"pixels:{pixels.dtype.str}:{pixels.shape}:{digest.hexdigest()}"
