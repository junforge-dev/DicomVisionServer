from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from radforge_core.bead_mtf import (
    MtfSupportError,
    analyze_point_source_mtf,
    correct_direct_lsf,
    lsf_fwhm,
)
from radforge_core.errors import RadForgeError, error_code
from scipy import ndimage
from app.schemas.mtf_sensitivity import MtfSensitivityAxis, MtfSensitivityRow

MtfMethod = Literal["legacy", "direct_fft", "tukey_fft", "gaussian"]


@dataclass(frozen=True)
class MtfQualityWarning:
    code: str
    message: str


@dataclass(frozen=True)
class MtfAnalysisResult:
    frequencies: np.ndarray
    values: np.ndarray
    frequencies_w: np.ndarray
    values_w: np.ndarray
    frequencies_h: np.ndarray
    values_h: np.ndarray
    mtf50: float | None
    mtf10: float | None
    mtf50_w: float | None
    mtf10_w: float | None
    mtf50_h: float | None
    mtf10_h: float | None
    nyquist_w: float
    nyquist_h: float
    radial_nyquist: float
    peak_value: float
    center_x: float
    center_y: float
    fwhm_w: float | None
    fwhm_h: float | None
    quality_warnings: tuple[MtfQualityWarning, ...]
    support_xy: tuple[float,float] | None = None
    context_shape: tuple[int,int] | None = None
    actual_method: MtfMethod = "legacy"
    fit_quality: tuple[float,float] | None = None
    sensitivity: list[MtfSensitivityRow] | None = None


@dataclass(frozen=True)
class _PreparedRoi:
    psf: np.ndarray
    detection_signal: np.ndarray
    polarity: int
    signal_peak: float
    background_plane_range: float
    background_residual_std: float
    used_positive_component_fallback: bool


class MtfAnalyzer:
    @staticmethod
    def analyze_roi(
        roi: np.ndarray,
        *,
        spacing_xy: tuple[float, float] | None = None,
        source_bounds: tuple[int, int, int, int] | None = None,
        method: MtfMethod = "legacy",
        context: tuple[np.ndarray, int, int] | None = None,
        check_stability: bool = False,
    ) -> MtfAnalysisResult:
        roi_array = np.asarray(roi, dtype=np.float64)
        if roi_array.ndim != 2:
            raise ValueError("MTF analysis requires a 2D ROI")
        if roi_array.shape[0] < 9 or roi_array.shape[1] < 9:
            raise ValueError("MTF ROI must be at least 9 x 9 pixels")
        if not np.all(np.isfinite(roi_array)):
            raise ValueError("MTF ROI contains non-finite pixel values")

        dx, dy = MtfAnalyzer._normalize_spacing(spacing_xy)
        if method != "legacy":
            return MtfAnalyzer._analyze_radforge_roi(
                roi_array,
                dx=dx,
                dy=dy,
                source_bounds=source_bounds,
                method=method,
                context=context,
                check_stability=check_stability,
            )

        direct = False
        prepared = MtfAnalyzer._prepare_roi(roi_array)
        center_y, center_x = MtfAnalyzer._find_bead_center(prepared.detection_signal, source_bounds)

        lsf_w = np.sum(prepared.psf, axis=0)
        lsf_h = np.sum(prepared.psf, axis=1)
        fwhm_w_pixels = MtfAnalyzer._calculate_fwhm(lsf_w, direct=direct)
        fwhm_h_pixels = MtfAnalyzer._calculate_fwhm(lsf_h, direct=direct)

        frequencies, values = MtfAnalyzer._psf_to_radial_mtf(prepared.psf, dx=dx, dy=dy)
        frequencies_w, values_w = MtfAnalyzer._lsf_to_mtf(lsf_w, spacing=dx, direct=direct)
        frequencies_h, values_h = MtfAnalyzer._lsf_to_mtf(lsf_h, spacing=dy, direct=direct)
        mtf50 = MtfAnalyzer._find_frequency_at(frequencies, values, 0.5)
        mtf10 = MtfAnalyzer._find_frequency_at(frequencies, values, 0.1)
        mtf50_w = MtfAnalyzer._find_frequency_at(frequencies_w, values_w, 0.5)
        mtf10_w = MtfAnalyzer._find_frequency_at(frequencies_w, values_w, 0.1)
        mtf50_h = MtfAnalyzer._find_frequency_at(frequencies_h, values_h, 0.5)
        mtf10_h = MtfAnalyzer._find_frequency_at(frequencies_h, values_h, 0.1)

        warnings: list[MtfQualityWarning] = [
            MtfQualityWarning(
                code="source-size-uncorrected",
                message="Finite point-source size correction was not applied.",
            )
        ]
        if any(
            np.count_nonzero((curve[:-1] > level) & (curve[1:] <= level)) > 1
            for curve in (values_w, values_h, values)
            for level in (.5, .1)
        ):
            warnings.append(MtfQualityWarning(
                code="multiple-threshold-crossings",
                message="Multiple downward threshold crossings; MTF50/10 use the first downward crossing.",
            ))
        if prepared.used_positive_component_fallback:
            warnings.append(
                MtfQualityWarning(
                    code="unstable-dc-fallback",
                    message=(
                        "The signed point-spread response had an unstable zero-frequency value; "
                        "MTF was estimated from the non-negative component containing the detected source."
                    ),
                )
            )
        if roi_array.shape[0] < 21 or roi_array.shape[1] < 21:
            warnings.append(
                MtfQualityWarning(
                    code="roi-small",
                    message="The ROI is smaller than 21 x 21 pixels; frequency estimates may be unstable.",
                )
            )

        if fwhm_w_pixels is None:
            warnings.append(
                MtfQualityWarning(
                    code="fwhm-w-incomplete",
                    message="FWHM-W could not be measured because both half-height crossings are not inside the ROI.",
                )
            )
        if fwhm_h_pixels is None:
            warnings.append(
                MtfQualityWarning(
                    code="fwhm-h-incomplete",
                    message="FWHM-H could not be measured because both half-height crossings are not inside the ROI.",
                )
            )

        measurable_fwhm = [value for value in (fwhm_w_pixels, fwhm_h_pixels) if value is not None]
        required_margin = max(4.0, 1.5 * max(measurable_fwhm, default=0.0))
        edge_distance = min(
            center_x,
            center_y,
            roi_array.shape[1] - 1.0 - center_x,
            roi_array.shape[0] - 1.0 - center_y,
        )
        if edge_distance < required_margin:
            warnings.append(
                MtfQualityWarning(
                    code="point-near-roi-edge",
                    message="The point source is too close to an ROI edge for a reliable full PSF measurement.",
                )
            )

        if prepared.background_residual_std > 0.0:
            snr = prepared.signal_peak / prepared.background_residual_std
            if snr < 10.0:
                warnings.append(
                    MtfQualityWarning(
                        code="low-snr",
                        message=f"Estimated point-source SNR is low ({snr:.1f}); use a larger or cleaner ROI.",
                    )
                )
        if prepared.background_plane_range > prepared.signal_peak * 0.05:
            warnings.append(
                MtfQualityWarning(
                    code="nonuniform-background",
                    message="The fitted background varies by more than 5% of the point-source peak.",
                )
            )
        elif prepared.background_residual_std > prepared.signal_peak * 0.10:
            warnings.append(
                MtfQualityWarning(
                    code="nonuniform-background",
                    message="Background residual variation exceeds 10% of the point-source peak.",
                )
            )

        thresholds = (
            ("mtf50-beyond-nyquist", "Radial MTF50", mtf50),
            ("mtf10-beyond-nyquist", "Radial MTF10", mtf10),
            ("mtf50-w-beyond-nyquist", "MTF50-W", mtf50_w),
            ("mtf10-w-beyond-nyquist", "MTF10-W", mtf10_w),
            ("mtf50-h-beyond-nyquist", "MTF50-H", mtf50_h),
            ("mtf10-h-beyond-nyquist", "MTF10-H", mtf10_h),
        )
        for code, label, value in thresholds:
            if value is None:
                warnings.append(
                    MtfQualityWarning(
                        code=code,
                        message=f"{label} remains above its threshold at Nyquist.",
                    )
                )

        peak_value = float(np.min(roi_array) if prepared.polarity < 0 else np.max(roi_array))
        return MtfAnalysisResult(
            sensitivity=None,
            actual_method=method,
            fit_quality=None,
            frequencies=frequencies,
            values=values,
            frequencies_w=frequencies_w,
            values_w=values_w,
            frequencies_h=frequencies_h,
            values_h=values_h,
            mtf50=mtf50,
            mtf10=mtf10,
            mtf50_w=mtf50_w,
            mtf10_w=mtf10_w,
            mtf50_h=mtf50_h,
            mtf10_h=mtf10_h,
            nyquist_w=0.5 / dx,
            nyquist_h=0.5 / dy,
            radial_nyquist=min(0.5 / dx, 0.5 / dy),
            peak_value=peak_value,
            center_x=center_x,
            center_y=center_y,
            fwhm_w=None if fwhm_w_pixels is None else fwhm_w_pixels * dx,
            fwhm_h=None if fwhm_h_pixels is None else fwhm_h_pixels * dy,
            quality_warnings=tuple(warnings),
            support_xy=None,
            context_shape=None,
        )

    @staticmethod
    def _translate_radforge_error(exc: ValueError, *, method: MtfMethod) -> ValueError:
        key = error_code(exc)
        if key == "mtf.sourceOutsideBounds":
            return ValueError("The detected point source is outside the selected ROI.")
        if key in {
            "mtf.roiSupportIncomplete",
            "mtf.imageSupportIncomplete",
            "mtf.roiIncomplete",
            "mtf.supportNotConverged",
        }:
            return ValueError("Insufficient real background around the selected MTF source.")
        if key == "text.0253" and method == "direct_fft":
            return ValueError("Direct FFT requires positive, stable signed DC after background subtraction.")
        if key == "text.0237":
            return ValueError("MTF ROI produced an invalid zero-frequency response")
        if key == "text.0243":
            return ValueError("Gaussian LSF fit did not converge.")
        if isinstance(exc, RadForgeError):
            return ValueError(str(exc))
        return exc

    @staticmethod
    def _analyze_radforge_roi(
        roi_array: np.ndarray,
        *,
        dx: float,
        dy: float,
        source_bounds: tuple[int, int, int, int] | None,
        method: MtfMethod,
        context: tuple[np.ndarray, int, int] | None,
        check_stability: bool,
    ) -> MtfAnalysisResult:
        radforge_context = None if context is None else (context[0], (context[1], context[2]))
        try:
            result, details = analyze_point_source_mtf(
                roi_array,
                row_spacing=dy,
                column_spacing=dx,
                context=radforge_context,
                analysis_method=method,
                check_stability=check_stability,
                include_baseline_in_sensitivity=True,
                source_bounds=source_bounds,
                allow_negative_polarity=True,
            )
        except ValueError as exc:
            raise MtfAnalyzer._translate_radforge_error(exc, method=method) from exc

        actual_method: MtfMethod = result.analysis_method  # type: ignore[assignment]
        center_x, center_y = details.center_xy
        frequencies_w = np.asarray(result.x.frequency, dtype=np.float64)
        values_w = np.asarray(result.x.mtf, dtype=np.float64)
        frequencies_h = np.asarray(result.y.frequency, dtype=np.float64)
        values_h = np.asarray(result.y.mtf, dtype=np.float64)
        mtf50_w, mtf10_w = result.x.mtf50, result.x.mtf10
        mtf50_h, mtf10_h = result.y.mtf50, result.y.mtf10

        if actual_method == "gaussian":
            frequencies = np.empty(0, dtype=np.float64)
            values = np.empty(0, dtype=np.float64)
            mtf50 = mtf10 = None
        else:
            psf = details.prepared_psf
            if psf is not None:
                frequencies, values = MtfAnalyzer._psf_to_radial_mtf(psf, dx=dx, dy=dy)
                mtf50 = MtfAnalyzer._find_frequency_at(frequencies, values, 0.5)
                mtf10 = MtfAnalyzer._find_frequency_at(frequencies, values, 0.1)
            else:
                frequencies = np.empty(0, dtype=np.float64)
                values = np.empty(0, dtype=np.float64)
                mtf50 = mtf10 = None

        warnings: list[MtfQualityWarning] = [
            MtfQualityWarning(
                code="source-size-uncorrected",
                message="Finite point-source size correction was not applied.",
            )
        ]
        seen_codes = {"source-size-uncorrected"}

        def add_warning(code: str, message: str) -> None:
            if code not in seen_codes:
                seen_codes.add(code)
                warnings.append(MtfQualityWarning(code=code, message=message))

        for item in (*result.warnings, *result.notes):
            key = getattr(item, "key", None) or ""
            vals = getattr(item, "values", {}) or {}
            if key == "mtf.autoWeighted":
                dirs = str(vals.get("directions", ""))
                if "X" in dirs:
                    add_warning("gaussian-fallback-w", "W: negative sidelobe near the main peak. Using Tukey-weighted FFT for both axes.")
                if "Y" in dirs:
                    add_warning("gaussian-fallback-h", "H: negative sidelobe near the main peak. Using Tukey-weighted FFT for both axes.")
            elif key == "mtf.backgroundExpanded":
                add_warning("tukey-expanded", "Background was extended into real image pixels around the original source.")
            elif key == "mtf.additionalPeak":
                add_warning("tukey-neighbor", "Another substantial peak may contribute within the integration window.")
            elif key == "mtf.windowSignal":
                add_warning("tukey-taper-signal", "The integration taper contains substantial signal.")
            elif key == "text.0239":
                add_warning("multiple-threshold-crossings", "Multiple downward threshold crossings; MTF50/10 use the first downward crossing.")
            elif key == "text.0240":
                axis = "w" if str(vals.get("value1", "X")).upper() == "X" else "h"
                add_warning(f"profile-edge-{axis}", f"{axis.upper()}: signal at the profile edge exceeds 5% of its peak. Check ROI support.")
            elif key == "mtf.baselineCorrected":
                axis = "w" if str(vals.get("direction", "X")).upper() == "X" else "h"
                add_warning(f"profile-baseline-{axis}", f"{axis.upper()}: projected baseline correction exceeds 10% of the corrected peak.")
            elif key == "text.0245":
                axis = "w" if str(vals.get("value1", "X")).upper() == "X" else "h"
                add_warning(f"gaussian-poor-fit-{axis}", f"{axis.upper()}: low Gaussian fit quality (R²={vals.get('value2', '')}).")
            elif key == "mtf.gaussianNegative":
                axis = "w" if str(vals.get("direction", "X")).upper() == "X" else "h"
                add_warning(f"gaussian-negative-{axis}", f"{axis.upper()}: negative signal is not represented by the Gaussian fit.")
            elif key == "text.0242":
                axis = "w" if str(vals.get("value1", "X")).upper() == "X" else "h"
                add_warning(f"fwhm-{axis}-incomplete", f"FWHM-{axis.upper()} could not be measured because both half-height crossings are not inside the ROI.")
            elif key == "text.0254":
                add_warning("low-snr", "Estimated point-source SNR is low; use a larger or cleaner ROI.")

        if roi_array.shape[0] < 21 or roi_array.shape[1] < 21:
            add_warning("roi-small", "The ROI is smaller than 21 x 21 pixels; frequency estimates may be unstable.")
        if result.x.fwhm is None:
            add_warning("fwhm-w-incomplete", "FWHM-W could not be measured because both half-height crossings are not inside the ROI.")
        if result.y.fwhm is None:
            add_warning("fwhm-h-incomplete", "FWHM-H could not be measured because both half-height crossings are not inside the ROI.")

        fwhm_w_pixels = None if result.x.fwhm is None else result.x.fwhm / dx
        fwhm_h_pixels = None if result.y.fwhm is None else result.y.fwhm / dy
        measurable_fwhm = [v for v in (fwhm_w_pixels, fwhm_h_pixels) if v is not None]
        required_margin = max(4.0, 1.5 * max(measurable_fwhm, default=0.0))
        edge_distance = min(
            center_x,
            center_y,
            roi_array.shape[1] - 1.0 - center_x,
            roi_array.shape[0] - 1.0 - center_y,
        )
        if edge_distance < required_margin:
            add_warning("point-near-roi-edge", "The point source is too close to an ROI edge for a reliable full PSF measurement.")

        thresholds = (
            ("mtf50-beyond-nyquist", "Radial MTF50", mtf50),
            ("mtf10-beyond-nyquist", "Radial MTF10", mtf10),
            ("mtf50-w-beyond-nyquist", "MTF50-W", mtf50_w),
            ("mtf10-w-beyond-nyquist", "MTF10-W", mtf10_w),
            ("mtf50-h-beyond-nyquist", "MTF50-H", mtf50_h),
            ("mtf10-h-beyond-nyquist", "MTF10-H", mtf10_h),
        )
        for code, label, value in (thresholds[2:] if actual_method == "gaussian" else thresholds):
            if value is None:
                add_warning(code, f"{label} remains above its threshold at Nyquist.")

        sensitivity = None
        if actual_method == "tukey_fft" and check_stability:
            def map_sample(sample) -> MtfSensitivityAxis:
                if not sample.error:
                    return MtfSensitivityAxis(mtf50=sample.mtf50, mtf10=sample.mtf10)
                err_key = getattr(sample.error, "key", None) or str(sample.error)
                err_kind = "background" if err_key.startswith("mtf.") or "background" in err_key.lower() else "spectrum"
                return MtfSensitivityAxis(error=err_kind)

            sensitivity = [
                MtfSensitivityRow(
                    variant=sx.variant,  # type: ignore[arg-type]
                    w=map_sample(sx),
                    h=map_sample(sy),
                )
                for sx, sy in zip(result.x.sensitivity, result.y.sensitivity, strict=True)
            ]

        support_xy = None
        if result.sampling is not None:
            support_xy = (
                result.sampling.background_half_size[0] / 6.0,
                result.sampling.background_half_size[1] / 6.0,
            )

        peak_value = float(np.min(roi_array) if details.polarity < 0 else np.max(roi_array))
        return MtfAnalysisResult(
            sensitivity=sensitivity,
            actual_method=actual_method,
            fit_quality=details.fit_quality,
            frequencies=frequencies,
            values=values,
            frequencies_w=frequencies_w,
            values_w=values_w,
            frequencies_h=frequencies_h,
            values_h=values_h,
            mtf50=mtf50,
            mtf10=mtf10,
            mtf50_w=mtf50_w,
            mtf10_w=mtf10_w,
            mtf50_h=mtf50_h,
            mtf10_h=mtf10_h,
            nyquist_w=0.5 / dx,
            nyquist_h=0.5 / dy,
            radial_nyquist=min(0.5 / dx, 0.5 / dy),
            peak_value=peak_value,
            center_x=center_x,
            center_y=center_y,
            fwhm_w=result.x.fwhm,
            fwhm_h=result.y.fwhm,
            quality_warnings=tuple(warnings),
            support_xy=support_xy,
            context_shape=details.context_shape,
        )

    @staticmethod
    def _comparison_axis(profile, spacing):
        dc=profile.sum()
        if not np.isfinite(profile).all() or dc<=max(np.finfo(float).tiny,abs(profile).sum()*1e-12):
            return MtfSensitivityAxis(error="spectrum")
        try:
            freq,values=MtfAnalyzer._lsf_to_mtf(profile/dc,spacing=spacing,direct=True)
            return MtfSensitivityAxis(mtf50=MtfAnalyzer._find_frequency_at(freq,values,.5),
                                      mtf10=MtfAnalyzer._find_frequency_at(freq,values,.1))
        except ValueError:
            return MtfSensitivityAxis(error="spectrum")

    @staticmethod
    def _normalize_spacing(spacing_xy: tuple[float, float] | None) -> tuple[float, float]:
        if spacing_xy is None:
            return 1.0, 1.0
        dx, dy = map(float, spacing_xy)
        if not all(np.isfinite(v) and v > 0 for v in (dx, dy)):
            raise ValueError("MTF pixel spacing must be finite and positive")
        return dx, dy

    @staticmethod
    def _prepare_direct_roi(roi: np.ndarray) -> _PreparedRoi:
        band = int(np.ceil(min(roi.shape) / 10))
        border = np.ones(roi.shape, dtype=bool)
        border[band:-band, band:-band] = False
        samples = roi[border]
        background = np.median(samples)
        residual = roi - background
        smooth = ndimage.gaussian_filter(residual, sigma=1.0)
        polarity = -1 if -smooth.min() > smooth.max() else 1
        psf = residual * polarity
        peak = float(psf.max())
        sigma = float(1.4826 * np.median(np.abs(samples - background)))
        if peak <= max(float(np.ptp(roi)), 1.0) * 1e-9:
            raise ValueError("MTF ROI does not contain a detectable point-source signal")
        if sigma > 0 and peak / sigma < 3:
            raise ValueError("MTF ROI point-source SNR is below the minimum reliable value of 3")
        dc = float(psf.sum())
        if dc <= max(np.finfo(float).tiny, np.abs(psf).sum() * 1e-12):
            raise ValueError("Direct FFT requires positive, stable signed DC after background subtraction.")
        return _PreparedRoi(
            psf=psf / dc, detection_signal=np.maximum(psf, 0), polarity=polarity,
            signal_peak=peak, background_plane_range=0., background_residual_std=sigma,
            used_positive_component_fallback=False,
        )

    @staticmethod
    def _direct_lsf(raw: np.ndarray) -> np.ndarray:
        """Anchor a separated background to the edge medians via radforge_core."""
        return correct_direct_lsf(raw)

    @staticmethod
    def _prepare_roi(roi: np.ndarray) -> _PreparedRoi:
        height, width = roi.shape
        yy, xx = np.mgrid[:height, :width]
        border_mask = np.zeros_like(roi, dtype=bool)
        border_mask[[0, -1], :] = True
        border_mask[:, [0, -1]] = True
        border_x = xx[border_mask].astype(np.float64)
        border_y = yy[border_mask].astype(np.float64)
        border_values = roi[border_mask]
        design = np.column_stack((border_x, border_y, np.ones(border_values.size)))
        keep = np.ones(border_values.size, dtype=bool)
        coefficients = np.zeros(3, dtype=np.float64)

        for _ in range(4):
            coefficients, *_ = np.linalg.lstsq(design[keep], border_values[keep], rcond=None)
            residuals = border_values - design @ coefficients
            center = float(np.median(residuals[keep]))
            mad = float(np.median(np.abs(residuals[keep] - center)))
            robust_sigma = 1.4826 * mad
            if robust_sigma <= 1e-12:
                break
            next_keep = np.abs(residuals - center) <= 3.5 * robust_sigma
            if np.count_nonzero(next_keep) < 6 or np.array_equal(next_keep, keep):
                break
            keep = next_keep

        background_plane = coefficients[0] * xx + coefficients[1] * yy + coefficients[2]
        residual = roi - background_plane
        smoothed = ndimage.gaussian_filter(residual, sigma=1.0)
        bright_contrast = float(np.max(smoothed))
        dark_contrast = float(-np.min(smoothed))
        polarity = -1 if dark_contrast > bright_contrast else 1
        psf = residual * polarity
        detection_signal = np.clip(psf, 0.0, None)
        signal_peak = float(np.max(detection_signal))
        if signal_peak <= max(float(np.ptp(roi)), 1.0) * 1e-9:
            raise ValueError("MTF ROI does not contain a detectable point-source signal")

        border_residuals = residual[border_mask]
        border_center = float(np.median(border_residuals))
        border_mad = float(np.median(np.abs(border_residuals - border_center)))
        background_residual_std = 1.4826 * border_mad
        if background_residual_std <= 1e-12:
            background_residual_std = float(np.std(border_residuals))

        if background_residual_std > 1e-12 and signal_peak / background_residual_std < 3.0:
            raise ValueError("MTF ROI point-source SNR is below the minimum reliable value of 3")

        signed_total = float(np.sum(psf))
        positive_total = float(np.sum(detection_signal))
        minimum_stable_dc = max(signal_peak * 1e-9, positive_total * 0.05)
        used_positive_component_fallback = signed_total <= minimum_stable_dc
        if used_positive_component_fallback:
            psf = MtfAnalyzer._extract_peak_component(
                detection_signal,
                noise_sigma=background_residual_std,
            )
            total = float(np.sum(psf))
        else:
            total = signed_total
        if total <= signal_peak * 1e-9:
            raise ValueError("MTF ROI does not contain a stable point-source component")
        psf = psf / total

        return _PreparedRoi(
            psf=psf,
            detection_signal=detection_signal,
            polarity=polarity,
            signal_peak=signal_peak,
            background_plane_range=float(np.ptp(background_plane)),
            background_residual_std=background_residual_std,
            used_positive_component_fallback=used_positive_component_fallback,
        )

    @staticmethod
    def _extract_peak_component(signal: np.ndarray, *, noise_sigma: float) -> np.ndarray:
        peak_y, peak_x = np.unravel_index(int(np.argmax(signal)), signal.shape)
        signal_peak = float(signal[peak_y, peak_x])
        threshold = max(signal_peak * 0.05, noise_sigma * 1.5)
        labels, _ = ndimage.label(signal >= threshold)
        peak_label = int(labels[peak_y, peak_x])
        if peak_label <= 0:
            return np.zeros_like(signal)

        support = labels == peak_label
        support = ndimage.binary_dilation(support, iterations=2)
        return np.where(support, signal, 0.0)

    @staticmethod
    def _find_bead_center(
        signal: np.ndarray, source_bounds: tuple[int, int, int, int] | None = None,
    ) -> tuple[float, float]:
        smoothed = ndimage.gaussian_filter(signal, sigma=1.0)
        peak_y, peak_x = np.unravel_index(int(np.argmax(smoothed)), smoothed.shape)
        if source_bounds is not None:
            left, top, right, bottom = source_bounds
            if not (left <= peak_x <= right and top <= peak_y <= bottom):
                raise ValueError("The detected point source is outside the selected ROI.")
        radius = 5
        y0 = max(0, peak_y - radius)
        y1 = min(signal.shape[0], peak_y + radius + 1)
        x0 = max(0, peak_x - radius)
        x1 = min(signal.shape[1], peak_x + radius + 1)
        patch = signal[y0:y1, x0:x1]
        total = float(np.sum(patch))
        if total <= 0.0:
            return float(peak_y), float(peak_x)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        return float(np.sum(yy * patch) / total), float(np.sum(xx * patch) / total)

    @staticmethod
    def _calculate_fwhm(profile: np.ndarray, *, direct: bool = False) -> float | None:
        working = np.asarray(profile, dtype=np.float64)
        if working.size < 3 or not np.all(np.isfinite(working)):
            return None
        if direct:
            return lsf_fwhm(working, 1.0)
        edge_count = max(1, min(working.size // 10, 5))
        baseline = float(np.median(np.concatenate((working[:edge_count], working[-edge_count:]))))
        signal = working - baseline
        peak_value = float(np.max(signal))
        if peak_value <= 0.0:
            return None
        half_max = peak_value / 2.0
        peak_index = int(np.argmax(signal))
        left = MtfAnalyzer._interp_crossing(signal, half_max, peak_index, go_left=True, nearest_half=False)
        right = MtfAnalyzer._interp_crossing(signal, half_max, peak_index, go_left=False, nearest_half=False)
        if left is None or right is None or right <= left:
            return None
        return float(right - left)

    @staticmethod
    def _interp_crossing(profile: np.ndarray, threshold: float, start: int, *, go_left: bool, nearest_half: bool = False) -> float | None:
        step = -1 if go_left else 1
        previous_index = start
        current_index = start + step
        while 0 <= current_index < profile.size:
            if nearest_half and profile[current_index] == threshold:
                return float(current_index)
            if profile[current_index] < threshold <= profile[previous_index]:
                delta = float(profile[previous_index] - profile[current_index])
                if delta <= 1e-12:
                    return float(current_index)
                fraction = float((profile[previous_index] - threshold) / delta)
                return float(previous_index + fraction * (current_index - previous_index))
            previous_index = current_index
            current_index += step
        return None

    @staticmethod
    def _next_fft_size(length: int) -> int:
        target = max(length, length * 8)
        return 1 << (target - 1).bit_length()

    @staticmethod
    def _lsf_to_mtf(lsf: np.ndarray, *, spacing: float, direct: bool = False) -> tuple[np.ndarray, np.ndarray]:
        n_fft = (1 << (max(1024, 16 * int(lsf.size)) - 1).bit_length()
                 if direct else MtfAnalyzer._next_fft_size(int(lsf.size)))
        values = np.abs(np.fft.rfft(np.asarray(lsf, dtype=np.float64), n=n_fft))
        dc = float(values[0])
        if dc <= 1e-12:
            raise ValueError("MTF ROI produced an invalid zero-frequency response")
        values /= dc
        return np.fft.rfftfreq(n_fft, d=spacing), values

    @staticmethod
    def _psf_to_radial_mtf(psf: np.ndarray, *, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
        height, width = psf.shape
        n_fft_h = MtfAnalyzer._next_fft_size(height)
        n_fft_w = MtfAnalyzer._next_fft_size(width)
        mtf_2d = np.abs(np.fft.fftshift(np.fft.fft2(psf, s=(n_fft_h, n_fft_w))))
        dc = float(mtf_2d[n_fft_h // 2, n_fft_w // 2])
        if dc <= 1e-12:
            raise ValueError("MTF ROI produced an invalid zero-frequency response")
        mtf_2d /= dc

        frequency_step_x = 1.0 / (n_fft_w * dx)
        frequency_step_y = 1.0 / (n_fft_h * dy)
        frequency_step = max(frequency_step_x, frequency_step_y)
        radial_nyquist = min(0.5 / dx, 0.5 / dy)
        frequencies = np.arange(0.0, radial_nyquist + frequency_step * 0.25, frequency_step)
        frequencies = frequencies[frequencies <= radial_nyquist + 1e-12]

        angles = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
        sample_x = n_fft_w // 2 + frequencies[:, None] * np.cos(angles)[None, :] / frequency_step_x
        sample_y = n_fft_h // 2 + frequencies[:, None] * np.sin(angles)[None, :] / frequency_step_y
        samples = ndimage.map_coordinates(
            mtf_2d,
            np.vstack((sample_y.ravel(), sample_x.ravel())),
            order=1,
            mode="wrap",
            prefilter=False,
        ).reshape(frequencies.size, angles.size)
        values = np.mean(samples, axis=1)
        values[0] = 1.0
        return frequencies, values

    @staticmethod
    def _find_frequency_at(freqs: np.ndarray, mtf: np.ndarray, target: float) -> float | None:
        if freqs.size == 0 or mtf.size == 0:
            return None
        if float(mtf[0]) <= target:
            return float(freqs[0])
        for index in range(1, len(mtf)):
            if mtf[index] <= target < mtf[index - 1]:
                delta = float(mtf[index - 1] - mtf[index])
                if delta <= 1e-12:
                    return float(freqs[index])
                fraction = float((mtf[index - 1] - target) / delta)
                return float(freqs[index - 1] + fraction * (freqs[index] - freqs[index - 1]))
        return None
