"""Classic MR intensity policy; display settings never change source values."""

import numpy as np
from pydicom.multival import MultiValue
from pydicom.uid import CTImageStorage
from app.services.pixel_codecs import decode_pixels

MR_MIN_WINDOW = 0.001
MR_WINDOW_SAMPLE_LIMIT = 262144


def is_mr(dataset) -> bool:
    return str(getattr(dataset, "Modality", "")).upper() == "MR"


def ct_hu_supported(dataset) -> bool | None:
    if str(getattr(dataset, "Modality", "")).strip().upper() != "CT":
        return None
    return (getattr(dataset, "SOPClassUID", "") == CTImageStorage
            and str(getattr(dataset, "SamplesPerPixel", "")) == "1"
            and getattr(dataset, "PhotometricInterpretation", "") in {"MONOCHROME1", "MONOCHROME2"}
            and scalar_unit(dataset) == "HU")


def scalar_unit(dataset) -> str | None:
    if str(getattr(dataset, "Modality", "")).upper() == "CT":
        lut = getattr(dataset, "ModalityLUTSequence", None)
        source = str(getattr(lut[0], "ModalityLUTType", "") if lut else getattr(dataset, "RescaleType", "")).strip()
        if source:
            return {"HU": "HU", "MGML": "mg/mL", "US": "a.u.", "UNSPECIFIED": "a.u."}.get(source.upper(), source)
        image_type = getattr(dataset, "ImageType", ())
        terms = tuple(str(v).strip().upper() for v in (image_type.split("\\") if isinstance(image_type, str) else image_type))
        if (getattr(dataset, "SOPClassUID", "") != CTImageStorage
                or str(getattr(dataset, "MultienergyCTAcquisition", "NO")).upper() != "NO"):
            return "a.u."
        if terms:
            return "HU" if len(terms) >= 3 and terms[0] == "ORIGINAL" and terms[2] not in {"", "LOCALIZER", "SCOUT"} else "a.u."
        if (any(hasattr(dataset, k) for k in ("DerivationDescription", "DerivationCodeSequence", "SourceImageSequence"))
                or str(getattr(dataset, "NumberOfFrames", 1)) != "1" or str(getattr(dataset, "SamplesPerPixel", "")) != "1"
                or getattr(dataset, "PhotometricInterpretation", "") not in {"MONOCHROME1", "MONOCHROME2"}):
            return "a.u."
        try:
            slope, intercept = float(dataset.RescaleSlope), float(dataset.RescaleIntercept)
        except (TypeError, ValueError, AttributeError):
            return "a.u."
        return "HU" if slope != 0 and np.isfinite(slope) and np.isfinite(intercept) else "a.u."
    lut = getattr(dataset, "ModalityLUTSequence", None)
    unit = str(getattr(lut[0], "ModalityLUTType", "") if lut else
               getattr(dataset, "RescaleType", "") or getattr(dataset, "Units", "")).strip()
    return "a.u." if is_mr(dataset) and unit.upper() in {"", "US", "UNSPECIFIED"} else unit or None


def without_padding(pixels, dataset) -> np.ndarray:
    values = np.asarray(pixels, dtype=np.float32).copy()
    if hasattr(dataset, "PixelPaddingValue"):
        lower, upper = sorted((float(dataset.PixelPaddingValue),
                               float(getattr(dataset, "PixelPaddingRangeLimit", dataset.PixelPaddingValue))))
        if getattr(dataset, "ModalityLUTSequence", None):
            # LUTs need not be injective: mask padding in stored-value space.
            stored = decode_pixels(dataset)
            values[(stored >= lower) & (stored <= upper)] = np.nan
        else:
            slope = float(getattr(dataset, "RescaleSlope", 1))
            offset = float(getattr(dataset, "RescaleIntercept", 0))
            lower, upper = sorted((lower * slope + offset, upper * slope + offset))
            values[(values >= lower) & (values <= upper)] = np.nan
    values[~np.isfinite(values)] = np.nan
    return values


def automatic_mr_window(pixels) -> tuple[float, float]:
    flat = np.asarray(pixels).reshape(-1)
    samples = flat[::max(1, int(np.ceil(flat.size / MR_WINDOW_SAMPLE_LIMIT)))]
    samples = samples[np.isfinite(samples)]
    if not samples.size:
        return 1.0, 0.5
    low, high = np.percentile(samples, (1, 99))
    if high <= low:
        low, high = float(samples.min()), float(samples.max())
    return max(MR_MIN_WINDOW, float(high - low)), float((high + low) / 2)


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
