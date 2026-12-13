"""Classic MR intensity policy; display settings never change source values."""

import numpy as np
from pydicom.multival import MultiValue
from isotome_core.color_image import is_color
from isotome_core.ct import classic_ct_value_meta, ct_dataset_supports_hu
from isotome_core.dicom_loader import source_voi, stored_padding_mask
from isotome_core.mr import automatic_mr_window as _automatic_mr_window
from app.services.pixel_codecs import decode_pixels


def is_mr(dataset) -> bool:
    return str(getattr(dataset, "Modality", "")).upper() == "MR"


def ct_hu_supported(dataset) -> bool | None:
    if str(getattr(dataset, "Modality", "")).strip().upper() != "CT":
        return None
    return ct_dataset_supports_hu(dataset)


def scalar_unit(dataset) -> str | None:
    if is_color(dataset):
        return None
    if str(getattr(dataset, "Modality", "")).strip().upper() == "CT":
        return classic_ct_value_meta(dataset).unit
    lut = getattr(dataset, "ModalityLUTSequence", None)
    unit = str(getattr(lut[0], "ModalityLUTType", "") if lut else
               getattr(dataset, "RescaleType", "") or getattr(dataset, "Units", "")).strip()
    return "a.u." if is_mr(dataset) and unit.upper() in {"", "US", "UNSPECIFIED"} else unit or None


def active_voi_function(dataset, width, center):
    if (getattr(dataset, "WindowWidth", None) is not None and getattr(dataset, "WindowCenter", None) is not None
            and str(getattr(dataset, "Modality", "")).upper() not in {"PT", "PET"}):
        window, function = source_voi(dataset)
        if window is not None and width == window.width and center == window.center:
            return function
    return "LINEAR_EXACT"


def without_padding(pixels, dataset, *, stored_mask=None) -> np.ndarray:
    values = np.asarray(pixels, dtype=np.float32).copy()
    if stored_mask is None and hasattr(dataset, "PixelPaddingValue"):
        stored_mask = stored_padding_mask(decode_pixels(dataset), dataset)
    if stored_mask is not None:
        values[stored_mask] = np.nan
    values[~np.isfinite(values)] = np.nan
    return values


def finite_pixel_range(pixels: np.ndarray) -> tuple[float, float]:
    finite = np.isfinite(pixels)
    values = pixels if finite.all() else pixels[finite]
    if not values.size:
        return 0.0, 1.0
    return float(values.min()), float(values.max())


def automatic_mr_window(pixels) -> tuple[float, float]:
    window = _automatic_mr_window(pixels)
    return window.width, window.center


def mr_image_error(dataset) -> str | None:
    if not is_mr(dataset):
        return None
    if "MOSAIC" in getattr(dataset, "ImageType", ()):
        return "MR Mosaic requires unpacking and is not supported."
    if (str(getattr(dataset, "PhotometricInterpretation", "")) not in {"MONOCHROME1", "MONOCHROME2"}
            or int(getattr(dataset, "SamplesPerPixel", 1)) != 1):
        return "MR requires single-sample monochrome pixels."
    return None


def mr_volume_signature(dataset) -> tuple[str, ...] | None:
    if not is_mr(dataset):
        return None
    diffusion = next(iter(getattr(dataset, "MRDiffusionSequence", ())), dataset)
    direction = next(iter(getattr(diffusion, "DiffusionGradientDirectionSequence", ())), diffusion)
    def normalized(value):
        if isinstance(value, (list, tuple, MultiValue)):
            return "\\".join(normalized(item) for item in value)
        try:
            return format(float(value), ".12g")
        except (TypeError, ValueError):
            return str(value).strip()

    numeric = tuple(normalized(getattr(dataset, key, "")) for key in (
        "RepetitionTime", "EchoTime", "EchoNumbers", "InversionTime", "FlipAngle",
        "TemporalPositionIdentifier",
    ))
    return numeric + tuple(str(getattr(dataset, key, "")) for key in (
        "ComplexImageComponent", "ImageType", "FrameOfReferenceUID",
        "PhotometricInterpretation", "RescaleType",
    )) + (normalized(getattr(diffusion, "DiffusionBValue", "")),
          normalized(getattr(direction, "DiffusionGradientOrientation", "")))
