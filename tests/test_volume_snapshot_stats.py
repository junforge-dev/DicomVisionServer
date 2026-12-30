"""The CPU preparation for a 3D frame is independent of the graphics backend."""
from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

from fastapi import HTTPException
import numpy as np
from PIL import Image
from pydicom import dcmread
import pytest

from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewOperationRequest
from app.services import viewer_service as viewer_api, volume_render_config
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from app.services.volume_rendering.contracts import VtkRenderTimings
from tests.support.dicom_phantoms import write_ct_series, write_mr_series, write_pet_bqml_series
from tests.test_dicom_calculation_truth import clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture
def samples(clear_viewer_state, monkeypatch):
    # Keep the actual initialization, snapshot, presets and camera requests.
    # Replace only the graphics device and its readback.
    engine = SimpleNamespace(
        get_default_rotation_quaternion=lambda: (0., 0., 0., 1.),
        render=lambda req: Image.new("RGB", (req.canvas_width, req.canvas_height)),
        get_last_timings=lambda _: VtkRenderTimings(),
    )
    monkeypatch.setattr(viewer_api, "_get_vtk_volume_renderer", lambda: engine)
    monkeypatch.setattr(viewer_api, "_get_vtk_surface_renderer", lambda: engine)
    monkeypatch.setattr(viewer_service, "_warm_surface_preview_session", lambda *_: None)
    counter = Mock(wraps=volume_render_config._sample_finite_volume_values)
    monkeypatch.setattr(volume_render_config, "_sample_finite_volume_values", counter)
    return counter


def _load(folder, modality):
    data = np.arange(5 * 16 * 20, dtype=np.int16).reshape(5, 16, 20)
    if modality == "PT":
        write_pet_bqml_series(folder, data)
    elif modality == "MR":
        write_mr_series(folder, data, slope=.0001, intercept=-17)
    else:
        source = write_ct_series(folder, data - 600)
        if modality == "CBCT":
            for path in source.paths:
                ds = dcmread(path)
                ds.Modality = modality
                ds.RescaleSlope, ds.RescaleIntercept = 2., 6450.
                ds.save_as(path, enforce_file_format=True)
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(folder)))
    return create_view(series.series_id, "3D")


def _render(view, preview=False):
    return viewer_service.render_view_by_id(view.view_id, fast_preview=preview, raw_3d_output=True).meta


@pytest.mark.parametrize("modality", ["CT", "PT", "MR", "CBCT"])
@pytest.mark.parametrize("mode", ["volume", "surface"])
def test_camera_snapshots_reuse_original_display_statistics(tmp_path, samples, modality, mode):
    view = _load(tmp_path, modality)
    viewer_service.snapshot_view_by_id_for_render(view.view_id)
    assert samples.call_count == 1
    view.render_3d_mode = mode
    first = _render(view)
    for i in range(4):
        view.rotation_quaternion = (0., np.sin(i * .1), 0., np.cos(i * .1))
        frame = _render(view, preview=i != 3)
        assert frame.render_3d_mode == ("volume" if modality == "PT" else mode)
        assert frame.volume_config == first.volume_config
        assert frame.surface_config == first.surface_config
    assert samples.call_count == 1


def test_source_stats_do_not_replace_user_preset_window_or_threshold(tmp_path, samples):
    view = _load(tmp_path, "CT")
    initial = _render(view)
    viewer_service._handle_volume_preset(view, ViewOperationRequest(
        viewId=view.view_id, opType="volumePreset", subOpType="volumePreset:lung",
    ))
    second = _render(view, preview=True)
    assert second.volume_preset == "lung" != initial.volume_preset
    assert second.volume_config != initial.volume_config
    manual = second.volume_config.model_dump(by_alias=True)
    manual["layers"][0].update(wl=-123.75, ww=404.25)
    viewer_service._handle_volume_config(view, ViewOperationRequest(
        viewId=view.view_id, opType="volumeConfig", volumeConfig=manual,
    ))
    for preview in (True, False):
        layer = _render(view, preview).volume_config.layers[0]
        assert (layer.ww, layer.wl) == (404.25, -123.75)
    viewer_service._handle_surface_config(view, ViewOperationRequest(
        viewId=view.view_id, opType="surfaceConfig", surfaceConfig={"isoValue": 120.125},
    ))
    assert _render(view).surface_config.iso_value == 120.125
    assert samples.call_count == 1


def test_source_stats_check_mutable_values_before_each_camera_frame(tmp_path, samples):
    view = _load(tmp_path, "CT")
    first = _render(view)
    series = series_registry.get(view.series_id)
    data = viewer_service._get_series_volume(series)
    saved = data.copy()
    try:
        data[...] += 1900
        second = _render(view, preview=True)
        assert second.volume_config != first.volume_config
        assert _render(view).volume_config == second.volume_config
        assert samples.call_count == 2
    finally:
        data[...] = saved
    assert _render(view).volume_config == first.volume_config
    assert samples.call_count == 3


def test_source_stats_respects_pet_unit_and_window_independently(tmp_path, samples):
    view = _load(tmp_path, "PT")
    first = _render(view)
    assert view.pet_unit == "SUVbw"
    view.pet_unit = "kBqml"
    view.window_width, view.window_center = 11., 5.5
    scaled = _render(view, preview=True)
    assert scaled.volume_config != first.volume_config
    view.window_width, view.window_center = 9., 4.5
    assert _render(view).volume_config != scaled.volume_config
    assert samples.call_count == 2
    view.pet_unit = "SUVbw"
    _render(view)
    assert samples.call_count == 3


def test_source_stats_require_matching_owner_content_and_grid(tmp_path, samples):
    view = _load(tmp_path, "CT")
    _render(view)
    source = series_registry.get(view.series_id)
    pixels = viewer_service._get_series_volume(source)
    version = source.registered_version
    assert version == source.volume_cache_key and version

    def resolve(series, data=pixels, token=version):
        snapshot = viewer_service.snapshot_view_by_id_for_render(view.view_id)
        return viewer_service._resolve_volume_render_config_for_render(
            snapshot, series=series, volume=data, volume_token=token,
        )

    resolve(source)
    assert samples.call_count == 1
    for field, other in [
        ("workspace_id", "other"), ("series_id", "other"), ("registered_version", None),
        ("registered_version", "volume::" + "a" * 64), ("modality", "CBCT"),
    ]:
        # Include any copied cache entry, even though new registrations normally start empty.
        previous = samples.call_count
        clone = copy(source)
        setattr(clone, field, other)
        resolve(clone)
        assert samples.call_count == previous + 1
    for data, token in [
        (pixels.copy(), version), (pixels.reshape(5, 20, 16), version),
        (pixels, None), (pixels, "volume::" + "b" * 64),
    ]:
        previous = samples.call_count
        resolve(copy(source), data, token)
        assert samples.call_count == previous + 1
    unknown = copy(source)
    unknown.registered_version = None
    previous = samples.call_count
    for _ in range(2):
        resolve(unknown)
    assert samples.call_count == previous + 2


def test_source_stats_do_not_retain_decoded_images(tmp_path, samples):
    view = _load(tmp_path, "CT")
    _render(view)
    series = series_registry.get(view.series_id)
    volume = viewer_service._get_series_volume(series).copy()
    weak = ref(volume)
    expected = volume_render_config.registered_volume_stats(series, volume, series.registered_version)
    assert volume_render_config.registered_volume_stats(series, volume, series.registered_version) is expected
    del volume
    assert weak() is None


def test_cached_percentiles_use_the_same_physical_samples_as_an_uncached_scan(
    tmp_path, samples, monkeypatch,
):
    # A transposed, padded display array may contain both finite and invalid voxels.
    view = _load(tmp_path, "MR")
    _render(view)
    source = series_registry.get(view.series_id)
    pixels = viewer_service._get_series_volume(source).copy().transpose(0, 2, 1)
    pixels.flat[::23] = np.nan
    monkeypatch.setattr(volume_render_config, "MAX_VOLUME_STATS_SAMPLES", 160)

    def resolve():
        stats = volume_render_config.registered_volume_stats(source, pixels, source.registered_version)
        assert stats == volume_render_config.build_volume_intensity_stats(pixels, modality="MR")
        return stats

    first = resolve()
    assert first is resolve()
    pixels.flat[0] = 1.
    changed = resolve()
    assert changed != first and changed is resolve()
    pixels.flat[10] = np.nan
    assert resolve().sample_count == changed.sample_count - 1


def test_replaced_registration_cannot_reuse_old_stats_even_with_same_series_id(tmp_path, samples):
    view = _load(tmp_path, "CT")
    first = _render(view)
    old = series_registry.get(view.series_id)
    for path in tmp_path.glob("*.dcm"):
        ds = dcmread(path)
        ds.PixelData = (ds.pixel_array + 1900).astype("<i2").tobytes()
        ds.save_as(path, enforce_file_format=True)
    registration = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    assert registration.series_id == view.series_id
    current = series_registry.get(view.series_id)
    assert current.registered_version != old.registered_version
    with pytest.raises(HTTPException) as error:
        viewer_service._get_series_volume(old)
    assert error.value.status_code == 409
    reopened = create_view(registration.series_id, "3D")
    assert _render(reopened).volume_config != first.volume_config
    assert samples.call_count == 2
