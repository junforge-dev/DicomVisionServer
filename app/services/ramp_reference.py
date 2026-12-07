"""Full source-plane reference thumbnails, without viewport state or patient overlays."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image

from app.services.pseudocolor import apply_pseudocolor, normalize_pseudocolor_preset
from app.services.viewer_fusion import window_to_uint8


def reference_png(pixels, width, center, monochrome1, preset) -> str:
    valid = np.isfinite(pixels)
    if not valid.any():
        raise ValueError("No valid reference pixels.")
    low = float(np.min(pixels, where=valid, initial=np.inf)) if pixels.dtype.kind == "f" else float(pixels.min())
    if width is None or width <= 0 or center is None:
        high = float(np.max(pixels, where=valid, initial=-np.inf)) if pixels.dtype.kind == "f" else float(pixels.max())
        width, center = high-low or 1., (high+low)/2
    gray = window_to_uint8(pixels if valid.all() else np.where(valid, pixels, low), width, center)
    if monochrome1:
        gray = 255 - gray
    gray[~valid] = 0
    image = Image.fromarray(gray)
    image.thumbnail((512, 512), Image.Resampling.BILINEAR)
    if normalize_pseudocolor_preset(preset) != "bw":
        image = Image.fromarray(apply_pseudocolor(np.asarray(image), preset))
    out = BytesIO()
    image.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")
