"""Full source-plane reference thumbnails, without viewport state or patient overlays."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image
from isotome_core.dicom_loader import DicomLoader
from isotome_core.model import WindowLevel

from app.services.pseudocolor import apply_pseudocolor, normalize_pseudocolor_preset
from app.services.mr_display import active_voi_function


def reference_png(pixels, width, center, monochrome1, preset, *, dataset=None, voi_lut=None) -> str:
    valid = np.isfinite(pixels)
    if not valid.any():
        raise ValueError("No valid reference pixels.")
    if width is None or width <= 0 or center is None:
        low = float(np.min(pixels, where=valid, initial=np.inf)) if pixels.dtype.kind == "f" else float(pixels.min())
        high = float(np.max(pixels, where=valid, initial=-np.inf)) if pixels.dtype.kind == "f" else float(pixels.max())
        width, center = high-low or 1., (high+low)/2
    gray = DicomLoader.apply_window(
        pixels, WindowLevel(center, width), monochrome1, minimum_width=width,
        voi_lut_function=active_voi_function(dataset, width, center), voi_lut=voi_lut,
    )
    image = Image.fromarray(gray)
    image.thumbnail((512, 512), Image.Resampling.BILINEAR)
    if normalize_pseudocolor_preset(preset) != "bw":
        image = Image.fromarray(apply_pseudocolor(np.asarray(image), preset))
    out = BytesIO()
    image.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")
