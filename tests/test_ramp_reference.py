import base64
from io import BytesIO

import numpy as np
from PIL import Image

from app.services.ramp_reference import reference_png


def picture(pixels, width=None, center=None, *, inverse=False, preset="bw"):
    png = reference_png(np.array(pixels), width, center, inverse, preset)
    return np.asarray(Image.open(BytesIO(base64.b64decode(png))))


def test_fractional_window_uses_modality_values_and_preserves_invalid_background():
    samples = [[np.nan, .125, .1875, .25]]
    assert picture(samples).tolist() == [[0, 0, 127, 255]]
    assert picture(samples, inverse=True).tolist() == [[0, 255, 128, 0]]


def test_reference_bounds_raster_size_without_changing_source_axes():
    result = picture(np.zeros((2048, 512)), 100., 50., preset="hotiron")
    assert result.shape == (512, 128, 3)
