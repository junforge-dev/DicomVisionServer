"""Single axis-aligned wire-ramp profile; never infer the ramp angle from slice thickness."""
import math

import numpy as np
from scipy.optimize import least_squares

from app.schemas.ramp import RampDirection, RampMethod, RampProfile, RampWarning
from app.services.mtf import MtfAnalyzer

SIGMA_TO_FWHM = math.sqrt(8 * math.log(2))


def _fit_profile(signal: np.ndarray, half_width: float) -> tuple[np.ndarray, float, float, np.ndarray]:
    # Work in pixel coordinates with unit peak so changing intensity or spacing
    # cannot change the optimizer's stopping tolerance.
    x = np.arange(signal.size)
    span = len(x) - 1
    peak = int(np.argmax(signal))
    scale = signal[peak]
    target = signal / scale

    def gaussian(mu, sigma, amplitude):
        return amplitude * np.exp(-.5 * ((x - mu) / sigma)**2)

    fit = least_squares(
        lambda p: gaussian(*p[:3]) + p[3] - target,
        [peak, np.clip(half_width / SIGMA_TO_FWHM, .2, span), 1., 0.],
        bounds=([max(0., peak - span / 4), .05, 0., -np.inf],
                [min(span, peak + span / 4), span, np.inf, np.inf]),
        max_nfev=200,
    )
    if not fit.success:
        raise ValueError("Gaussian profile fit did not converge.")
    mu, sigma, amplitude, baseline = fit.x
    fitted_peak = gaussian(mu, sigma, amplitude) * scale
    quality = 1 - float(np.sum(fit.fun**2) / np.sum((target - target.mean())**2))
    return fitted_peak, float(sigma * SIGMA_TO_FWHM), quality, fitted_peak + baseline * scale


def measure_ramp(roi: np.ndarray, spacing_xy: tuple[float,float], direction: RampDirection,
                 method: RampMethod, angle: float) -> RampProfile:
    if direction not in ("x", "y") or method not in ("half_height", "gaussian"):
        raise ValueError("Unknown wire-ramp direction or method.")
    if not (0 < angle < 90 and all(math.isfinite(s) and s > 0 for s in spacing_xy)):
        raise ValueError("Positive patient pixel spacing and a ramp angle between 0 and 90 degrees are required.")
    pixels = np.asarray(roi, dtype=np.float64)
    along_x = direction == "x"
    if pixels.ndim != 2 or not pixels.size or pixels.shape[1 if along_x else 0] < 8:
        raise ValueError("The selected profile must contain at least eight source pixel centers along its axis.")
    if not np.isfinite(pixels).all():
        raise ValueError("The ramp selection includes padding or invalid samples.")
    spacing = spacing_xy[0 if along_x else 1]
    profile = pixels.mean(axis=0 if along_x else 1)
    band = math.ceil(len(profile) * .15)
    ends = np.r_[profile[:band], profile[-band:]]
    background = float(np.median(ends))
    signal = profile - background
    peak = signal.max()
    if peak <= np.finfo(float).tiny:
        raise ValueError("No positive wire-ramp peak above the end background.")
    warnings: list[RampWarning] = []
    if peak < 5 * 1.4826 * np.median(np.abs(ends - background)):
        warnings.append("low-signal")
    if max(abs(signal[0]), abs(signal[-1])) > .05 * peak:
        warnings.append("truncated")
    above = signal > peak / 2
    if int(above[0]) + np.count_nonzero(above[1:] & ~above[:-1]) > 1:
        warnings.append("multiple-lobes")
    width = MtfAnalyzer._calculate_fwhm(signal, direct=True)
    used_method: RampMethod = "half_height"
    fitted = None
    if width is not None and method == "gaussian":
        peak_curve, width, quality, fitted = _fit_profile(signal, width)
        used_method = "gaussian"
        if MtfAnalyzer._calculate_fwhm(peak_curve, direct=True) is None:
            width = None
        if quality < .9:
            warnings.append("poor-fit")
        if signal.min() < -.05 * peak:
            warnings.append("negative-lobe")
    if width is None:
        warnings.append("missing-crossing")
    width_mm = None if width is None else width * spacing
    return RampProfile(direction=direction, method=used_method, angleDegrees=angle, spacingMm=spacing,
                       profile=signal.tolist(), fittedProfile=None if fitted is None else fitted.tolist(),
                       background=background, fwhmMm=width_mm, warnings=warnings,
                       thicknessMm=None if width_mm is None else width_mm * math.tan(math.radians(angle)))
