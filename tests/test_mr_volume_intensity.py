"""Real VTK frames for MR data with arbitrary scanner intensity scales."""

from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from app.models.viewer import ViewRecord
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewOperationRequest
from app.services import viewer_service as viewer_api
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer
from tests.support.dicom_phantoms import write_mr_series
from tests.test_dicom_calculation_truth import clear_viewer_state
from tests.test_numeric_slice import create_view
from tests.test_volume_render_config import _series


def mr_phantom():
    z, y, x = np.indices((28, 42, 52))
    region = ((x - 23) / 19) ** 2 + ((y - 22) / 13) ** 2 + ((z - 14) / 10) ** 2 < 1
    target = ((x - 30) / 8) ** 2 + ((y - 30) / 7) ** 2 + ((z - 15) / 5) ** 2 < 1
    return (np.where(region, 2100 + 47 * x + 63 * y + 39 * z, 0) + target * 8800).astype(np.int16)


@pytest.fixture
def render_mr(tmp_path, clear_viewer_state, monkeypatch):
    renderer = VtkVolumeRenderer()
    monkeypatch.setattr(viewer_api, "_get_vtk_volume_renderer", lambda: renderer)
    count = 0

    def render(stored, *, slope=.001, intercept=0, padding=None, presets=("mrDefault", "mrMip", "mrAngio")):
        nonlocal count
        count += 1
        folder = tmp_path / str(count)
        write_mr_series(folder, stored, slope=slope, intercept=intercept, padding=padding,
                        window=(max(1, 15000 * slope), 6000 * slope + intercept))
        series = series_registry.load_folder(LoadFolderRequest(folderPath=str(folder)))
        view = create_view(series.series_id, "3D")
        viewer_service._initialize_3d_viewport(view)
        view.is_initialized = True
        assert view.volume_preset == "mrDefault"
        frames = []
        try:
            for preset in presets:
                view.volume_preset = preset
                frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
                assert frame.meta.volume_preset == preset
                frames.append(np.asarray(Image.open(BytesIO(frame.image_bytes)).convert("RGB")).max(axis=-1))
        finally:
            renderer.drop_session(view.view_id)
        return frames

    return render


def test_mr_volume_and_projections_preserve_foreground_across_source_scales(render_mr):
    stored = mr_phantom()
    reference = render_mr(stored, presets=("mrDefault", "mrMip", "mrAngio", "mrDefault"))
    np.testing.assert_array_equal(reference[0], reference[-1])
    for frame in reference:
        assert frame.max() > 5
        assert .008 < np.count_nonzero(frame) / frame.size < .15
    for slope, intercept in ((.01, 0), (.001, -17), (.001, 40), (.00001, 0)):
        for actual, expected in zip(render_mr(stored, slope=slope, intercept=intercept), reference[:3], strict=True):
            signal = (actual > 1) | (expected > 1)
            assert np.mean(np.abs(actual.astype(float) - expected)[signal]) < 2.0
            assert actual.max() > 5


def test_mr_constant_background_does_not_become_a_visible_box(render_mr):
    for value in (0, 2500, -1000):
        for image in render_mr(np.full((28, 42, 52), value, dtype=np.int16)):
            assert not image.any()


def test_legacy_mr_preset_names_are_preserved_and_renderable(render_mr):
    for image in render_mr(mr_phantom(), presets=("bone", "mip", "mrDefault")):
        assert image.max() > 5
        assert .008 < np.count_nonzero(image) / image.size < .15


def test_mr_adaptation_is_source_bound_and_does_not_override_custom_layers():
    view = ViewRecord(view_id="mr", series_id="original", view_type="3D", width=320, height=240)
    view.volume_preset = "mrDefault"
    data = mr_phantom().astype(np.float32) * .001

    def request(modality, key):
        viewer_service._resolve_volume_render_config_for_render(
            view, series=_series(modality), volume=data, volume_token=key,
        )
        return viewer_service._build_volume_render_request(
            view, volume=data, spacing_xyz=(1., 1., 1.), fast_preview=False,
        )

    auto = request("MR", "a")
    low, high = auto.relative_intensity_range
    assert low == 0 and 14 < high < 15
    data += 21
    assert request("MR", "b").relative_intensity_range == pytest.approx((21, high + 21))
    view.volume_render_config_source = "manual"
    view.volume_render_config["layers"][0].update(wl=-14.25, ww=12.5)
    manual = request("MR", "b")
    assert manual.relative_intensity_range == pytest.approx((21, high + 21))
    assert manual.volume_config["layers"][0]["wl"] == -14.25
    assert manual.volume_config["layers"][0]["ww"] == 12.5
    data -= 30
    assert request("MR", "c").relative_intensity_range == pytest.approx((-9, high - 9))
    assert request("DX", "c").relative_intensity_range is None
    assert request("MR", "c").relative_intensity_range == pytest.approx((-9, high - 9))
    view.volume_render_config_source = "preset"
    for modality in ("CT", "PT", "DX", ""):
        assert request(modality, "b").relative_intensity_range is None


@pytest.mark.parametrize("slope", [.001, .0000025])
def test_replaying_or_editing_mr_layers_preserves_render_scale(
    tmp_path, clear_viewer_state, monkeypatch, slope,
):
    write_mr_series(tmp_path, mr_phantom(), slope=slope, window=(1, 6000 * slope))
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    renderer = VtkVolumeRenderer()
    monkeypatch.setattr(viewer_api, "_get_vtk_volume_renderer", lambda: renderer)
    view = create_view(series.series_id, "3D")
    viewer_service._initialize_3d_viewport(view)
    view.is_initialized = True

    def render():
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
        return frame.meta.volume_config.model_dump(by_alias=True), np.asarray(
            Image.open(BytesIO(frame.image_bytes)).convert("RGB")
        )

    def edit(layers):
        viewer_service._handle_volume_config(view, ViewOperationRequest(
            viewId=view.view_id, opType="volumeConfig", volumeConfig=layers,
        ))
        return render()

    try:
        config, first = render()
        assert first.max() > 5
        _, repeated = edit(config)
        np.testing.assert_array_equal(first, repeated)
        # A restored manual view need not have rendered a preset previously.
        view.relative_intensity_range = None
        layer = next(layer for layer in config["layers"] if layer["key"] == "muscle")
        for key in ("wl", "ww"):
            layer[key] += layer["ww"] / 1024
            actual, image = edit(config)
            assert next(item for item in actual["layers"] if item["key"] == "muscle")[key] == layer[key]
            assert image.max() > 5
            assert np.count_nonzero(image) >= np.count_nonzero(first) * .9
        for layer in config["layers"]:
            layer["opacity"] = 0
        assert not edit(config)[1].any()
    finally:
        renderer.drop_session(view.view_id)


def test_mr_background_noise_padding_and_single_spike_do_not_create_a_volume(render_mr):
    stored = mr_phantom()
    noise = np.random.default_rng(542).integers(-4, 5, size=stored.shape, dtype=np.int16)
    isolated = np.zeros_like(stored)
    isolated[0, 0, 0] = 32000
    for empty in (noise, isolated):
        for frame in render_mr(empty):
            assert not frame.any()

    padded = stored.copy()
    padded[:, :, :4] = -32768
    reference = render_mr(stored)
    for sample, padding in ((stored + noise, None), (stored + isolated, None), (padded, -32768)):
        for image, original in zip(render_mr(sample, padding=padding), reference, strict=True):
            overlap = np.count_nonzero((image > 0) & (original > 0))
            assert overlap > .95 * np.count_nonzero((image > 0) | (original > 0))
