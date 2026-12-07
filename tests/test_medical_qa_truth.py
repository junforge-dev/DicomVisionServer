import math

import numpy as np
import pytest

from app.models.viewer import ViewRecord
from app.schemas.view import ViewQaWaterAnalyzeRequest
from app.services.mtf import MtfAnalyzer
from app.services.view_registry import view_registry
from app.services.viewport_transformer import AffineTransform
from app.services.water_phantom_qa_service import WaterPhantomQaService


def test_gaussian_point_source_mtf_matches_physical_frequency_and_fwhm_truth() -> None:
    size = 65
    sigma_pixels = 2.0
    spacing_mm = 0.5
    y_grid, x_grid = np.mgrid[:size, :size]
    center = (size - 1) / 2.0
    roi = 1000.0 * np.exp(
        -((x_grid - center) ** 2 + (y_grid - center) ** 2) / (2.0 * sigma_pixels**2)
    )

    result = MtfAnalyzer.analyze_roi(roi, spacing_xy=(spacing_mm, spacing_mm))

    expected_mtf50_lp_per_mm = math.sqrt(math.log(2.0)) / (
        math.sqrt(2.0) * math.pi * sigma_pixels * spacing_mm
    )
    expected_mtf10_lp_per_mm = math.sqrt(math.log(10.0)) / (
        math.sqrt(2.0) * math.pi * sigma_pixels * spacing_mm
    )
    expected_fwhm_mm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma_pixels * spacing_mm

    assert result.mtf50 == pytest.approx(expected_mtf50_lp_per_mm, rel=0.01)
    assert result.mtf10 == pytest.approx(expected_mtf10_lp_per_mm, rel=0.01)
    assert result.mtf50_w == pytest.approx(expected_mtf50_lp_per_mm, rel=0.01)
    assert result.mtf10_w == pytest.approx(expected_mtf10_lp_per_mm, rel=0.01)
    assert result.mtf50_h == pytest.approx(expected_mtf50_lp_per_mm, rel=0.01)
    assert result.mtf10_h == pytest.approx(expected_mtf10_lp_per_mm, rel=0.01)
    assert result.fwhm_w == pytest.approx(expected_fwhm_mm, rel=0.02)
    assert result.fwhm_h == pytest.approx(expected_fwhm_mm, rel=0.02)
    assert result.peak_value == pytest.approx(1000.0)


@pytest.mark.parametrize("shape", [(65, 65), (41, 81), (81, 41)])
def test_gaussian_truth_is_stable_for_square_and_rectangular_rois(shape: tuple[int, int]) -> None:
    height, width = shape
    sigma_pixels = 2.0
    y_grid, x_grid = np.mgrid[:height, :width]
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    roi = 750.0 * np.exp(
        -((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2) / (2.0 * sigma_pixels**2)
    )

    result = MtfAnalyzer.analyze_roi(roi)

    expected_mtf50 = math.sqrt(math.log(2.0)) / (math.sqrt(2.0) * math.pi * sigma_pixels)
    expected_mtf10 = math.sqrt(math.log(10.0)) / (math.sqrt(2.0) * math.pi * sigma_pixels)
    expected_fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma_pixels
    assert result.mtf50 == pytest.approx(expected_mtf50, rel=0.01)
    assert result.mtf10 == pytest.approx(expected_mtf10, rel=0.01)
    assert result.fwhm_w == pytest.approx(expected_fwhm, rel=0.02)
    assert result.fwhm_h == pytest.approx(expected_fwhm, rel=0.02)


def test_subpixel_dark_point_with_linear_background_matches_gaussian_truth() -> None:
    height, width = 57, 73
    sigma_pixels = 2.4
    center_x, center_y = 35.35, 27.65
    y_grid, x_grid = np.mgrid[:height, :width]
    background = 120.0 + 0.45 * x_grid - 0.3 * y_grid
    roi = background - 900.0 * np.exp(
        -((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2) / (2.0 * sigma_pixels**2)
    )

    result = MtfAnalyzer.analyze_roi(roi)

    expected_mtf50 = math.sqrt(math.log(2.0)) / (math.sqrt(2.0) * math.pi * sigma_pixels)
    expected_fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma_pixels
    assert result.center_x == pytest.approx(center_x, abs=0.08)
    assert result.center_y == pytest.approx(center_y, abs=0.08)
    assert result.mtf50 == pytest.approx(expected_mtf50, rel=0.015)
    assert result.fwhm_w == pytest.approx(expected_fwhm, rel=0.02)
    assert result.fwhm_h == pytest.approx(expected_fwhm, rel=0.02)
    assert result.peak_value == pytest.approx(float(np.min(roi)))
    assert "nonuniform-background" in {warning.code for warning in result.quality_warnings}


def test_directional_mtf_and_fwhm_use_dicom_x_y_spacing() -> None:
    size = 81
    spacing_x, spacing_y = 0.4, 0.8
    physical_sigma = 1.6
    sigma_x = physical_sigma / spacing_x
    sigma_y = physical_sigma / spacing_y
    y_grid, x_grid = np.mgrid[:size, :size]
    center = (size - 1) / 2.0
    roi = 1000.0 * np.exp(
        -(
            (x_grid - center) ** 2 / (2.0 * sigma_x**2)
            + (y_grid - center) ** 2 / (2.0 * sigma_y**2)
        )
    )

    result = MtfAnalyzer.analyze_roi(roi, spacing_xy=(spacing_x, spacing_y))

    expected_mtf50 = math.sqrt(math.log(2.0)) / (math.sqrt(2.0) * math.pi * physical_sigma)
    expected_fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * physical_sigma
    assert result.mtf50_w == pytest.approx(expected_mtf50, rel=0.01)
    assert result.mtf50_h == pytest.approx(expected_mtf50, rel=0.01)
    assert "multiple-threshold-crossings" not in {w.code for w in result.quality_warnings}
    assert result.fwhm_w == pytest.approx(expected_fwhm, rel=0.02)
    assert result.fwhm_h == pytest.approx(expected_fwhm, rel=0.02)
    assert result.nyquist_w == pytest.approx(1.25)
    assert result.nyquist_h == pytest.approx(0.625)
    assert result.radial_nyquist == pytest.approx(0.625)


def test_two_separated_impulses_disclose_ambiguous_first_mtf_crossing() -> None:
    roi = np.zeros((65, 65))
    roi[32, 28:37:8] = 1000
    result = MtfAnalyzer.analyze_roi(roi)
    # Two equally weighted impulses 8 pixels apart have |cos(8*pi*f)| response.
    assert result.mtf50_w == pytest.approx(1 / 24, rel=.002)
    assert result.mtf50_h is None
    assert "multiple-threshold-crossings" in {w.code for w in result.quality_warnings}


def test_direct_fft_uses_outer_band_median_and_signed_source_projections() -> None:
    roi = np.zeros((65, 65))
    # A streak ending at the edge biases a one-pixel border fit; its profile
    # is part of the acquired response, not an isotropic point source.
    roi[0, 14:50] = 3
    roi[32, 32] = 1000
    roi[32, 31:34:2] = -90
    result = MtfAnalyzer.analyze_roi(200 + roi, spacing_xy=(.4, .7), method="direct_fft")
    for axis, spacing, freq, response in (
        (0, .4, result.frequencies_w, result.values_w),
        (1, .7, result.frequencies_h, result.values_h),
    ):
        profile = roi.sum(axis=axis)
        # Independent discrete Fourier sum at several frequencies, including Nyquist.
        for i in (0, 51, len(freq)//2, len(freq)-1):
            expected = abs(np.sum(profile*np.exp(-2j*np.pi*freq[i]*spacing*np.arange(65)))) / profile.sum()
            assert response[i] == pytest.approx(expected, abs=1e-10)


def test_direct_fft_never_substitutes_the_positive_component_for_invalid_dc() -> None:
    roi = np.zeros((65, 65))
    roi[32, 32] = 100
    roi[31:34:2, 32] = roi[32, 31:34:2] = -30
    with pytest.raises(ValueError, match="signed DC"):
        MtfAnalyzer.analyze_roi(roi, method="direct_fft")


def test_direct_lsf_removes_sloping_baseline_but_preserves_support_at_the_edge() -> None:
    baseline = np.linspace(4., 10., 65)
    raw = baseline.copy()
    raw[32] += 350.
    assert MtfAnalyzer._direct_lsf(raw) == pytest.approx(raw - baseline, abs=1e-12)
    truncated = np.maximum(raw, 30.)
    assert np.array_equal(MtfAnalyzer._direct_lsf(truncated), truncated)
    sidelobes = raw.copy()
    sidelobes[3] = -50
    assert np.array_equal(MtfAnalyzer._direct_lsf(sidelobes), sidelobes)
    off_center = np.roll(raw, 30)
    assert np.array_equal(MtfAnalyzer._direct_lsf(off_center), off_center)


def test_direct_fwhm_measures_nearest_half_height_including_plateaus() -> None:
    profile = np.array([0., 0., 5., 5., 10., 5., 5., 0., 0.])
    assert MtfAnalyzer._calculate_fwhm(profile, direct=True) == 2
    assert MtfAnalyzer._calculate_fwhm(profile) == 4  # preserve the legacy outer plateau convention


def test_edge_clipped_point_returns_null_fwhm_instead_of_pixel_count() -> None:
    size = 65
    sigma_pixels = 2.0
    y_grid, x_grid = np.mgrid[:size, :size]
    roi = 1000.0 * np.exp(-((x_grid - 0.0) ** 2 + (y_grid - 32.0) ** 2) / (2.0 * sigma_pixels**2))

    result = MtfAnalyzer.analyze_roi(roi)
    warning_codes = {warning.code for warning in result.quality_warnings}

    assert result.fwhm_w is None
    assert result.fwhm_h is not None
    assert "fwhm-w-incomplete" in warning_codes
    assert "point-near-roi-edge" in warning_codes


def test_delta_point_reports_thresholds_above_nyquist() -> None:
    roi = np.zeros((65, 65), dtype=np.float64)
    roi[32, 32] = 1000.0

    result = MtfAnalyzer.analyze_roi(roi)
    warning_codes = {warning.code for warning in result.quality_warnings}

    assert result.mtf50 is None
    assert result.mtf10 is None
    assert result.mtf50_w is None
    assert result.mtf10_w is None
    assert "mtf50-beyond-nyquist" in warning_codes
    assert "mtf10-w-beyond-nyquist" in warning_codes


def test_raw_mtf_curve_preserves_reconstruction_overshoot() -> None:
    roi = np.zeros((65, 65), dtype=np.float64)
    roi[32, 32] = 100.0
    roi[32, 31] = -20.0
    roi[32, 33] = -20.0

    result = MtfAnalyzer.analyze_roi(roi)

    assert float(np.max(result.values)) > 1.1
    assert np.any(np.diff(result.values) > 0.0)


def test_unstable_signed_dc_uses_detected_positive_component_with_warning() -> None:
    roi = np.zeros((65, 65), dtype=np.float64)
    roi[32, 32] = 100.0
    roi[31, 32] = -30.0
    roi[33, 32] = -30.0
    roi[32, 31] = -30.0
    roi[32, 33] = -30.0

    result = MtfAnalyzer.analyze_roi(roi)
    warning_codes = {warning.code for warning in result.quality_warnings}

    assert "unstable-dc-fallback" in warning_codes
    assert result.values[0] == pytest.approx(1.0)
    assert np.all(np.isfinite(result.values))


def test_small_but_analyzable_roi_returns_quality_warning() -> None:
    size = 17
    y_grid, x_grid = np.mgrid[:size, :size]
    roi = 1000.0 * np.exp(-((x_grid - 8.0) ** 2 + (y_grid - 8.0) ** 2) / 8.0)

    result = MtfAnalyzer.analyze_roi(roi)

    assert result.mtf50 is not None
    assert "roi-small" in {warning.code for warning in result.quality_warnings}


def test_low_snr_point_returns_quality_warning_without_discarding_all_metrics() -> None:
    size = 65
    rng = np.random.default_rng(3)
    y_grid, x_grid = np.mgrid[:size, :size]
    roi = (
        100.0
        + rng.normal(0.0, 5.0, (size, size))
        + 30.0 * np.exp(-((x_grid - 32.0) ** 2 + (y_grid - 32.0) ** 2) / 8.0)
    )

    result = MtfAnalyzer.analyze_roi(roi)

    assert result.mtf50 is not None
    assert "low-snr" in {warning.code for warning in result.quality_warnings}


def test_roi_smaller_than_nine_pixels_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 9 x 9"):
        MtfAnalyzer.analyze_roi(np.ones((8, 9), dtype=np.float64))


class _WaterPhantomTruthContext:
    def __init__(self, pixels: np.ndarray, spacing_xy: tuple[float, float]) -> None:
        self._pixels = pixels
        self._spacing_xy = spacing_xy

    def _resolve_measurement_source_context(self, view: ViewRecord):
        return self._pixels, self._spacing_xy, object()

    def _build_hover_mapping_context(self, view: ViewRecord):
        height, width = self._pixels.shape
        return width, height, AffineTransform(np.eye(3, dtype=np.float64)), width, height


def test_uniform_water_phantom_reports_known_hu_and_physical_roi_dimensions() -> None:
    size = 256
    center = 128
    radius = 80
    pixels = np.full((size, size), -1000.0, dtype=np.float32)
    y_grid, x_grid = np.ogrid[:size, :size]
    water_mask = (x_grid - center) ** 2 + ((y_grid - center) * 2) ** 2 <= radius**2
    pixels[water_mask] = 7.0

    view = ViewRecord(
        view_id="water-phantom-truth",
        series_id="water-phantom-series",
        view_type="Stack",
        width=size,
        height=size,
    )
    view_registry._view_by_id[view.view_id] = view
    service = WaterPhantomQaService(
        _WaterPhantomTruthContext(pixels, spacing_xy=(0.5, 1.0))
    )

    try:
        result = service.analyze(
            ViewQaWaterAnalyzeRequest(
                viewId=view.view_id,
                viewportKey="single",
                metrics=["accuracy", "uniformity", "noise"],
            ), view,
        )
    finally:
        view_registry._view_by_id.pop(view.view_id, None)

    assert result.status == "ready"
    assert result.metrics.accuracy is not None
    assert result.metrics.uniformity is not None
    assert result.metrics.noise is not None
    assert result.metrics.accuracy.center_mean == pytest.approx(7.0)
    assert result.metrics.accuracy.deviation_hu == pytest.approx(7.0)
    assert result.metrics.uniformity.peripheral_means == pytest.approx([7.0, 7.0, 7.0, 7.0])
    assert result.metrics.uniformity.max_deviation == pytest.approx(0.0)
    assert result.metrics.noise.std_dev == pytest.approx(0.0)

    center_roi = next(item for item in result.metrics.uniformity.roi_stats if item.id == "center")
    assert center_roi.unit == "HU"
    assert center_roi.size_unit == "mm"
    assert center_roi.area_unit == "mm2"
    assert center_roi.height == pytest.approx(center_roi.width, abs=0.02)
    assert center_roi.area == pytest.approx(
        math.pi * (center_roi.width / 2.0) * (center_roi.height / 2.0),
        abs=0.15,
    )


@pytest.mark.parametrize("missing", ["center", "top", None])
def test_water_qa_never_reports_missing_samples_as_zero(monkeypatch, missing):
    pixels = np.zeros((128,128), dtype=np.float32)
    if missing:
        cx, cy = (64,64) if missing == "center" else (64,38)
        pixels[cy-5:cy+6,cx-5:cx+6] = np.nan
    view = ViewRecord(view_id="missing-water", series_id="water", view_type="Stack", width=128, height=128)
    monkeypatch.setitem(view_registry._view_by_id,view.view_id,view)
    service = WaterPhantomQaService(_WaterPhantomTruthContext(pixels, spacing_xy=(1.,1.)))
    monkeypatch.setattr(service, "_detect_water_phantom_geometry", lambda *_: (64.,64.,40.))
    result = service.analyze(ViewQaWaterAnalyzeRequest(viewId=view.view_id, viewportKey="single",
                             metrics=["accuracy","noise","uniformity"]), view)
    assert (result.metrics.uniformity is None) == (missing is not None)
    if missing == "center":
        assert result.status == "error" and result.message
        assert result.metrics.accuracy is None and result.metrics.noise is None
    else:
        assert result.status == "ready"
        assert result.metrics.accuracy.center_mean == result.metrics.noise.std_dev == 0
        if missing is None:
            assert result.metrics.uniformity.max_deviation == 0


def test_manual_water_and_noise_geometry_is_sampled_in_source_pixels(monkeypatch):
    y, x = np.mgrid[:144, :192]
    pixels = x + 2. * y
    service = WaterPhantomQaService(_WaterPhantomTruthContext(pixels, spacing_xy=(.5, 1.)))
    monkeypatch.setattr(service, "_detect_water_phantom_geometry", lambda *_: (96., 72., 40.))
    view = ViewRecord(view_id="water-edit", series_id="water", view_type="Stack", width=192, height=144)
    monkeypatch.setitem(view_registry._view_by_id, view.view_id, view)

    def sample(*placements):
        req = ViewQaWaterAnalyzeRequest(viewId=view.view_id, viewportKey="single", metrics=["uniformity","noise"],
            sourceSlice={"seriesId":"water", "index":0, "sopInstanceUid":"1.2.3"}, waterPlacements=list(placements))
        return service.analyze(req, view)

    moved = dict(id="top", center=[102, 47], diameterMm=12)
    noise = dict(id="noise", center=[99, 71], diameterMm=20)
    result = sample(moved, noise)
    assert result.status == "ready"
    rois = {r.id:r for r in result.rois}
    assert tuple(rois["top"].source_center) == (102, 47)
    assert tuple(rois["top"].source_radii) == (12, 6)
    assert tuple(rois["bottom"].source_center) == (96, 98)
    for placement in [moved, noise]:
        cx, cy = placement["center"]
        values = pixels[((x-cx)*.5)**2+(y-cy)**2 <= (placement["diameterMm"]/2)**2]
        stat = (result.metrics.noise if placement is noise else
                next(row for row in result.metrics.uniformity.roi_stats if row.id == "top"))
        assert stat.sample_count == values.size
        assert stat.std_dev == round(values.std(), 2)
    for invalid in [dict(moved, center=[96,72]), dict(noise, center=[160,72])]:
        rejected = sample(invalid)
        assert rejected.status == "error" and not rejected.rois
        assert rejected.metrics.uniformity is None and rejected.metrics.noise is None


def test_uniformity_compares_five_unrounded_roi_means(monkeypatch):
    pixels = np.zeros((128, 128), dtype=np.float64)
    # center is the maximum; asymmetric pairs disambiguate the displayed axes.
    for x, y, value in [(64, 64, 14.004), (38, 64, -0.004), (90, 64, 5.004),
                        (64, 38, 3.001), (64, 90, 1.0)]:
        pixels[y-5:y+6, x-5:x+6] = value
    view = ViewRecord(view_id="five-rois", series_id="water", view_type="Stack", width=128, height=128)
    monkeypatch.setitem(view_registry._view_by_id, view.view_id, view)
    service = WaterPhantomQaService(_WaterPhantomTruthContext(pixels, spacing_xy=(1., 1.)))
    monkeypatch.setattr(service, "_detect_water_phantom_geometry", lambda *_: (64., 64., 40.))
    result = service.analyze(ViewQaWaterAnalyzeRequest(viewId=view.view_id, viewportKey="single",
                             metrics=["uniformity"]), view)
    summary = result.metrics.uniformity.model_dump(by_alias=True)
    assert summary["consistencyRange"] == 14.01
    assert summary["horizontalDifference"] == 5.01
    assert summary["verticalDifference"] == 2.00


def test_noise_uses_separate_physical_disk_and_rejects_invalid_samples(monkeypatch):
    y, x = np.ogrid[:128, :160]
    distance = ((x - 80) * 0.5) ** 2 + (y - 64) ** 2
    pixels = np.where(distance <= 40**2, 0., -1000.)
    pixels[(distance > 5**2) & (distance <= 16**2)] = 20.
    view = ViewRecord(view_id="noise-roi", series_id="water", view_type="Stack", width=160, height=128)
    monkeypatch.setitem(view_registry._view_by_id, view.view_id, view)
    service = WaterPhantomQaService(_WaterPhantomTruthContext(pixels, spacing_xy=(0.5, 1.)))
    monkeypatch.setattr(service, "_detect_water_phantom_geometry", lambda *_: (80., 64., 40.))
    request = ViewQaWaterAnalyzeRequest(viewId=view.view_id, viewportKey="single", metrics=["accuracy", "noise"])
    result = service.analyze(request, view)
    assert result.metrics.accuracy.center_mean == 0
    noise = result.metrics.noise
    samples = pixels[distance <= 16**2]
    assert noise.std_dev == round(samples.std(), 2)
    assert noise.sample_count == samples.size
    assert noise.diameter_mm == 32
    assert noise.noise_percent == pytest.approx(samples.std() / 10, abs=.0001)
    pixels[64, 100] = np.nan
    result = service.analyze(request, view)
    assert result.metrics.accuracy.center_mean == 0
    assert result.metrics.noise is None and result.message


def test_auto_detected_noise_matches_voxplane_anisotropic_phantom(monkeypatch):
    y, x = np.ogrid[:256, :256]
    d2 = ((x - 128) * .5)**2 + (y - 128)**2
    pixels = np.where(d2 <= 40**2, np.where(d2 <= 5**2, 0., 20.), -1000.)
    view = ViewRecord(view_id="noise-auto", series_id="water", view_type="Stack", width=256, height=256)
    monkeypatch.setitem(view_registry._view_by_id, view.view_id, view)
    service = WaterPhantomQaService(_WaterPhantomTruthContext(pixels, spacing_xy=(.5, 1.)))
    result = service.analyze(ViewQaWaterAnalyzeRequest(viewId=view.view_id, viewportKey="single", metrics=["noise"]), view)
    noise = result.metrics.noise
    assert noise.sample_count == 1577
    assert noise.std_dev == 6.02 and noise.noise_percent == .6022
    assert noise.diameter_mm == pytest.approx(31.664, abs=.001)


@pytest.mark.parametrize("background", ["air", "constant", "padding", "tissue", "tiny_patch"])
def test_air_is_opt_in_and_requires_a_complete_variable_air_disk(monkeypatch, background):
    y, x = np.ogrid[:160, :240]
    air = -1000. + ((x + y) % 5)
    pixels = np.full(air.shape, {"constant": -1000., "padding": np.nan}.get(background, 500.))
    if background == "air":
        pixels[:, :72] = air[:, :72]
    elif background == "tiny_patch":
        pixels[:8, :8] = air[:8, :8]
    pixels[((x - 120)*.5)**2 + (y-80)**2 <= 25**2] = 0.
    view = ViewRecord(view_id="air-auto", series_id="qa", view_type="Stack", width=240, height=160)
    monkeypatch.setitem(view_registry._view_by_id, view.view_id, view)
    service = WaterPhantomQaService(_WaterPhantomTruthContext(pixels, spacing_xy=(.5, 1.)))
    request = ViewQaWaterAnalyzeRequest(viewId=view.view_id, viewportKey="single", metrics=["accuracy"])
    assert not any(r.kind == "air" for r in service.analyze(request, view).rois)
    request.metrics.append("air")
    result = service.analyze(request, view)
    assert result.status == "ready" and result.metrics.accuracy.center_mean == 0
    rois = [r for r in result.rois if r.kind == "air"]
    if background != "air":
        assert not rois and result.metrics.air is None and result.message
        request.metrics = ["air"]
        assert service.analyze(request, view).status == "error"
        return
    assert len(rois) == 1
    cx, cy = rois[0].center.x * 240, rois[0].center.y * 160
    values = pixels[((x-cx)*.5)**2 + (y-cy)**2 <= 10**2]
    assert cx + 20 < 72
    assert result.metrics.air.sample_count == values.size
    assert result.metrics.air.mean == round(values.mean(), 2)
    assert result.metrics.air.std_dev == round(values.std(), 2)
    request.metrics = ["air"]
    result = service.analyze(request, view)
    assert [r.kind for r in result.rois] == ["air"]
    assert result.metrics.uniformity is result.metrics.noise is result.metrics.accuracy is None


@pytest.mark.parametrize("case", ["clipped", "ellipse", "ambiguous"])
def test_water_detector_refuses_unreliable_geometry(case):
    y, x = np.ogrid[:256, :256]
    if case == "clipped":
        mask = (x - 5)**2 + (y - 128)**2 <= 40**2
    elif case == "ellipse":
        mask = ((x - 128) * .5)**2 + (y - 128)**2 <= 40**2
    else:
        mask = (np.minimum((x - 64)**2, (x - 192)**2) + (y - 128)**2 <= 40**2)
    assert WaterPhantomQaService._detect_water_phantom_geometry(np.where(mask, 0., -1000.), (1., 1.)) is None
