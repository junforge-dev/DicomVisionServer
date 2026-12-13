"""Single axis-aligned wire-ramp profile backed by isotome_core.ramp_fwhm."""
import math

import numpy as np
from isotome_core.errors import error_code
from isotome_core.ramp_fwhm import compute_ramp_fwhm, ramp_slice_thickness

from app.schemas.ramp import RampDirection, RampMethod, RampProfile, RampWarning

_RAMP_ERROR_MESSAGES = {
    "ramp.shortProfile": "The selected profile must contain at least eight source pixel centers along its axis.",
    "ramp.noPeak": "No positive wire-ramp peak above the end background.",
    "ramp.invalidSamples": "The ramp selection includes padding or invalid samples.",
    "text.0243": "Gaussian profile fit did not converge.",
}

_RAMP_WARNING_MAP: dict[str, RampWarning] = {
    "ramp.lowSignal": "low-signal",
    "ramp.truncated": "truncated",
    "ramp.multipleCrossings": "multiple-lobes",
    "ramp.noCrossing": "missing-crossing",
    "ramp.poorFit": "poor-fit",
    "ramp.negativeFit": "negative-lobe",
}


def measure_ramp(
    roi: np.ndarray,
    spacing_xy: tuple[float, float],
    direction: RampDirection,
    method: RampMethod,
    angle: float,
) -> RampProfile:
    if direction not in ("x", "y") or method not in ("half_height", "gaussian"):
        raise ValueError("Unknown wire-ramp direction or method.")
    if not (0 < angle < 90 and all(math.isfinite(s) and s > 0 for s in spacing_xy)):
        raise ValueError("Positive patient pixel spacing and a ramp angle between 0 and 90 degrees are required.")

    column_spacing, row_spacing = float(spacing_xy[0]), float(spacing_xy[1])
    analysis_method = "direct_fft" if method == "half_height" else "gaussian"
    try:
        result = compute_ramp_fwhm(
            roi,
            row_spacing=row_spacing,
            column_spacing=column_spacing,
            direction=direction,
            analysis_method=analysis_method,
        )
    except ValueError as exc:
        reason = _RAMP_ERROR_MESSAGES.get(error_code(exc))
        if reason is None:
            raise
        raise ValueError(reason) from exc
    thickness = ramp_slice_thickness(result.fwhm, angle)
    warnings: list[RampWarning] = []
    for warning in result.warnings:
        key = getattr(warning, "key", None) or error_code(warning)
        mapped = _RAMP_WARNING_MAP.get(key)
        if mapped is not None and mapped not in warnings:
            warnings.append(mapped)

    fitted: list[float] | None = None
    if result.analysis_method == "gaussian" and result.fitted:
        fitted = (np.asarray(result.fitted, dtype=np.float64) + result.fitted_background).tolist()

    return RampProfile(
        direction=result.direction,  # type: ignore[arg-type]
        method=result.analysis_method,  # type: ignore[arg-type]
        spacingMm=result.spacing,
        angleDegrees=angle,
        background=result.background,
        profile=list(result.profile),
        fittedProfile=fitted,
        fwhmMm=result.fwhm,
        thicknessMm=thickness,
        warnings=warnings,
    )
