"""Classic MR intensity policy; display settings never change source values."""

from math import isfinite

import numpy as np
from pydicom.multival import MultiValue
from isotome_core.color_image import is_color
from isotome_core.ct import classic_ct_value_meta, ct_dataset_supports_hu
from isotome_core.dicom_loader import DicomLoader, source_voi, stored_padding_mask
from isotome_core.model import WindowLevel
from isotome_core.pixel_calibration import FallbackCalibration, fallback_calibration
from isotome_core.mr import automatic_mr_window as _automatic_mr_window
from app.services.pixel_codecs import decode_pixels


def is_mr(dataset) -> bool:
    return str(getattr(dataset, "Modality", "")).upper() == "MR"


def ct_hu_supported(dataset) -> bool | None:
    if str(getattr(dataset, "Modality", "")).strip().upper() != "CT":
        return None
    return ct_dataset_supports_hu(dataset)


def scalar_calibration(dataset) -> FallbackCalibration | None:
    """Only CT and PET can use the separate quantitative paths."""
    modality = str(getattr(dataset, "Modality", "") or "").strip().upper()
    if modality in {"CT", "PT", "PET"} or is_color(dataset):
        return None
    return fallback_calibration(dataset)


def scalar_unit(dataset) -> str | None:
    modality = str(getattr(dataset, "Modality", "") or "").strip().upper()
    if not modality or is_color(dataset):
        return None
    if modality == "CT":
        return classic_ct_value_meta(dataset).unit
    calibration = scalar_calibration(dataset)
    if calibration is not None:
        if not calibration.valid:
            return "a.u."
        unit = calibration.unit
        if not getattr(dataset, "ModalityLUTSequence", None) and not getattr(dataset, "RescaleType", None):
            unit = calibration.native_units
        return unit or ("a.u." if is_mr(dataset) else None)

    lut = getattr(dataset, "ModalityLUTSequence", None)
    unit = str(getattr(lut[0], "ModalityLUTType", "") if lut else
               getattr(dataset, "RescaleType", "") or getattr(dataset, "Units", "")).strip()
    return unit or None


def _declared_window(dataset):
    if (getattr(dataset, "WindowWidth", None) is not None and getattr(dataset, "WindowCenter", None) is not None
            and str(getattr(dataset, "Modality", "")).upper() not in {"PT", "PET"}):
        return source_voi(dataset)
    return None, "LINEAR_EXACT"


def active_voi_function(dataset, width, center):
    window, function = _declared_window(dataset)
    if window is not None and width == window.width and center == window.center:
        return function
    return "LINEAR_EXACT"


def source_window_metadata(dataset, source_window: tuple[float, float] | None) -> dict:
    """Describe scalar reset independently of a manual window or an active LUT."""
    if source_window is None:
        return {}
    width, center = source_window
    if not (isfinite(width) and width > 0 and isfinite(center)):
        return {}
    declared, function = _declared_window(dataset)
    matches = declared is not None and (declared.width, declared.center) == source_window
    result = {"sourceWindow": {"ww": width, "wl": center,
                               "windowFunction": function if matches else "LINEAR_EXACT"}}
    # Reconstructed MR resets to a volume-derived window. Explicitly matching
    # the reference instance's distinct WW/WL still selects its DICOM function.
    if declared is not None and not matches and function != "LINEAR_EXACT":
        result["declaredWindow"] = {"ww": declared.width, "wl": declared.center, "windowFunction": function}
    return result


def scalar_resample_dtype(pixels: np.ndarray, order: int, width: float, center: float):
    # Preserve sub-voxel contrast when a display interval is narrower
    # than one float32 step. Keep the usual 32-bit resampling/cache path.
    if pixels.dtype == np.float64 or (
        order and (width <= 1 or width <= 255 * np.finfo(np.float32).eps * abs(center))
    ):
        return np.float64
    return np.float32


def apply_scalar_window(
    pixels: np.ndarray, dataset, width: float, center: float, *, is_pet: bool = False,
) -> np.ndarray:
    """Match the numeric frame's VOI and invert *before* byte quantization."""
    inverted = str(getattr(dataset, "PhotometricInterpretation", "")).upper() == "MONOCHROME1"
    function = active_voi_function(dataset, width, center)
    gray = DicomLoader.apply_window(
        pixels, WindowLevel(center, width), inverted,
        minimum_width=width, voi_lut_function=function,
    )
    if is_pet and function == "LINEAR_EXACT" and width > 0:
        # Check the endpoint through the core's subtract, shift, clip and
        # scale steps. Either the shift or the quotient can round it down.
        edge = np.float64(center - width / 2 if inverted else center + width / 2)
        distance = min(width, abs(edge - center) + width / 2)
        if 255. * distance / width < 255.:
            saturated = pixels <= edge if inverted else pixels >= edge
            # Padding and non-finite samples have already been set to zero.
            gray[saturated & (gray == 254)] = 255
    return gray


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
