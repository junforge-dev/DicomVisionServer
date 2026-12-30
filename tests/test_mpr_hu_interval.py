"""WEB-F-056: a bounded CT region must mean the same thing on every MPR output."""

import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread

from app.models.viewer import MprSegmentationState
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewCreateRequest
from app.services.selection_projection import UnavailableProjection
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.viewer_service import ViewerService
from app.sockets import handlers
from tests.support.dicom_phantoms import write_ct_series
from tests.test_four_d_mpr_sync import phase_pair, sync, view as phase_view
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_mpr_intensity import command, frame, register
from tests.test_mpr_segmentation import _plane_pose, _region
from tests.test_mpr_volume_projection import _fixture, _points, _render, _truth
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import apply, present, service


@pytest.fixture(autouse=True)
def clean():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


@pytest.fixture
def ct(tmp_path):
    series, image = register(tmp_path, "CT")
    return create_view(series.series_id, "AX"), image


def config(view):
    return frame(view)["mprSegmentationConfig"]


def test_open_lower_closed_upper_in_all_replies_and_on_restore(ct):
    view, image = ct
    request = command(view, {"thresholdMode": "hu", "thresholdHu": 200, "upperThreshold": 240})
    apply(request)
    expected = image[(image > 200) & (image <= 240)]
    assert expected.tolist() == [210, 220, 230, 240]
    for data in (config(view), present(view).mpr_segmentation_config.model_dump(by_alias=True)):
        region = data["thresholdRegions"][0]
        stats = region["stats"]
        assert stats["sampleCount"] == 4
        assert stats["volumeCm3"] == pytest.approx(4 * 8 / 1000)
        assert stats["huMean"] == 225
        assert stats["huMin"] == 210 and stats["huMax"] == 240
        assert stats["huStdDev"] == pytest.approx(expected.std())
        assert data["supportsUpperThreshold"] is True
        assert region["upperThreshold"] == stats["effectiveUpperThreshold"] == 240
    saved = config(view)
    apply(command(view))
    assert not config(view)["thresholdRegions"]
    request["mprSegmentationConfig"] = saved
    apply(request)
    assert config(view)["thresholdRegions"][0] == region


@pytest.mark.parametrize("source", ["PT", "MR", "CBCT"])
def test_not_advertised_or_accepted_on_non_hu_source(tmp_path, source):
    series, _ = register(tmp_path, source)
    view = create_view(series.series_id, "AX")
    assert "supportsUpperThreshold" not in config(view)
    data = command(view, {"thresholdMode": "absolute", "thresholdValue": 2, "upperThreshold": 5})
    data["mprSegmentationConfig"]["supportsUpperThreshold"] = True
    with pytest.raises(HTTPException) as error:
        apply(data)
    assert error.value.detail["code"] == "segmentation-intensity-mismatch"
    assert "supportsUpperThreshold" not in config(view)


@pytest.mark.parametrize("mode", ["percentile", "percentMax"])
def test_upper_cannot_be_silently_ignored_by_relative_modes(ct, mode):
    view, _ = ct
    with pytest.raises(HTTPException) as error:
        apply(command(view, {"thresholdMode": mode, "thresholdValue": 20, "upperThreshold": 25}))
    assert error.value.detail["code"] == "segmentation-intensity-mismatch"


@pytest.mark.parametrize("lower,upper", [
    (200, 200), (200, 199), (200, None), (200, "201"), (0, True), (-1025, 200),
    (200, 3071.1), (200, float("inf")), (float("nan"), 300), (False, 200),
    (None, 300), (-1024, -1024),
])
def test_bad_interval_negative_ack_keeps_previous_mask(ct, lower, upper, monkeypatch):
    view, _ = ct
    apply(command(view, {"thresholdValue": 200, "upperThreshold": 240}))
    old = view.mpr_segmentation
    data = command(view, {"thresholdValue": lower, "upperThreshold": upper})
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", data))
    assert reply == {"ok": False, "code": "invalid-threshold-range"}
    server.emit.assert_not_called()
    assert view.mpr_segmentation is old


@pytest.mark.parametrize("mode,value,hu", [
    ("absolute", 200, 900), ("hu", 900, 200), ("absolute", None, 200), ("hu", 200, None),
])
def test_active_lower_alias_also_wins_for_ranges(ct, mode, value, hu):
    view, _ = ct
    region = {"thresholdMode": mode, "upperThreshold": 240}
    if value is not None:
        region["thresholdValue"] = value
    if hu is not None:
        region["thresholdHu"] = hu
    request = command(view, region)
    request["mprSegmentationConfig"]["supportsUpperThreshold"] = False
    apply(request)
    actual = config(view)
    assert actual["supportsUpperThreshold"] is True
    stats = actual["thresholdRegions"][0]["stats"]
    assert (stats["effectiveThresholdValue"], stats["effectiveUpperThreshold"], stats["sampleCount"]) == (200, 240, 4)


def test_distinct_region_ids_required_for_unambiguous_overlay(ct, monkeypatch):
    view, _ = ct
    packet = command(view, {"thresholdValue": 200, "upperThreshold": 240})
    regions = packet["mprSegmentationConfig"]["thresholdRegions"]
    regions.append(dict(regions[0], id=" r ", upperThreshold=220))
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", packet))
    assert reply == {"ok": False, "code": "invalid-threshold-range"}
    assert not view.mpr_segmentation.threshold_regions
    server.emit.assert_not_called()


def test_stale_sampling_rejected_with_no_image_error(ct, monkeypatch):
    view, _ = ct
    packet = command(view, {"thresholdValue": 200, "upperThreshold": 240})
    packet["expectedMprSamplingRevision"] += 1
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", packet))
    assert reply == {"ok": False, "code": "stale-interaction"}
    assert not view.mpr_segmentation.threshold_regions
    server.emit.assert_not_called()


@pytest.mark.parametrize("reverse", [False, True])
def test_oblique_grid_locator_projects_every_confirmed_centre_and_no_higher_voxel(reverse):
    data, geometry, state = _fixture(reverse)
    region = state.threshold_regions[0]
    region.upper_threshold = 500
    original = data.copy()
    ViewerService._refresh_mpr_segmentation_stats(state, data, geometry)
    # The 3 x 3 x 5 block contains a NaN and one hot voxel at 920.
    expected = np.argwhere(data == 500)
    assert region.stats.sample_count == len(expected) == 43
    assert _points(_render(data, geometry, state)) == _truth(expected)
    np.testing.assert_equal(data, original)
    # The same count cannot confirm a different range.
    region.upper_threshold = 501
    with pytest.raises(UnavailableProjection):
        _render(data, geometry, state)


@pytest.mark.parametrize("viewport", ["mpr-ax", "mpr-cor", "mpr-sag"])
def test_slice_masks_not_reused_across_distinct_upper_limits(viewport):
    first, second, third = [
        _region(key, threshold_hu=-1, depth_mm=10) for key in ["bounded", "wider", "single"]
    ]
    first.upper_threshold = 0.5
    second.upper_threshold = 1.5
    pixels = np.tile(np.array([-1, 0, .5, 1.5, 3072], np.float32), (5, 1))
    pixels[0, 2] = np.nan
    state = MprSegmentationState(enabled=True, threshold_regions=[first, second, third])
    pose = _plane_pose(viewport)
    masks = ViewerService._build_mpr_segmentation_region_plane_masks(pixels, state, viewport, pose)
    assert [m.region_id for m in masks] == ["bounded", "wider", "single"]
    for mask, right in zip(masks, [3, 4, 5], strict=True):
        truth = np.zeros_like(pixels, dtype=bool)
        truth[:, 1:right] = True
        truth[0, 2] = False
        np.testing.assert_equal(mask.mask, truth)
    overlay = ViewerService._build_mpr_segmentation_overlay_payload(pixels, state, viewport, pose)
    assert [r.rect.x_max for r in overlay.regions] == [.6, .8, 1.]


def test_disabling_upper_and_legacy_voi_do_not_reuse_old_limits(ct):
    view, image = ct
    data = command(view, {"thresholdValue": -1024, "upperThreshold": 3071})
    apply(data)
    saved = config(view)
    region = saved["thresholdRegions"][0]
    assert region["stats"]["sampleCount"] == np.count_nonzero(image <= 3071)
    del region["upperThreshold"]
    saved.update(upperHu=200, upperValue=200)
    data["mprSegmentationConfig"] = saved
    apply(data)
    unbounded = config(view)["thresholdRegions"][0]
    assert unbounded["stats"]["sampleCount"] == image.size
    assert "upperThreshold" not in unbounded and "effectiveUpperThreshold" not in unbounded["stats"]


def test_no_voxel_remembers_actual_limits_and_clears_previous_stats_on_drag(ct):
    view, _ = ct
    data = command(view, {"thresholdValue": 210, "upperThreshold": 230})
    apply(data)
    old = config(view)
    old["thresholdRegions"][0]["upperThreshold"] = 210.5
    data.update(actionType="move", mprSegmentationConfig=old)
    apply(data)
    assert not config(view)["thresholdRegions"][0].get("stats")
    data.update(actionType="end")
    apply(data)
    stats = config(view)["thresholdRegions"][0]["stats"]
    assert stats["status"] == "empty" and stats["sampleCount"] == 0
    assert stats["effectiveThresholdValue"] == 210 and stats["effectiveUpperThreshold"] == 210.5


def test_signed_calibrated_fractional_hu_padding_and_three_delivery_paths(tmp_path):
    row = [-1200, -1024, -20.5, -20.25, -20, -19.875, 0, 40, 300, 1000, 2048]
    grid = np.tile(np.asarray(row, dtype=float), (7, 9, 1))
    grid[0, 0, 3] = -20.375
    files = write_ct_series(tmp_path, grid, spacing_zyx_mm=(1.5, 1, .5),
                            rescale_slope=.125, rescale_intercept=-1024)
    for path in files.paths:
        ds = dcmread(path)
        # Raw value 8029 maps inside the selected interval but is padding.
        ds.add_new(0x00280120, "SS", 8029)
        ds.save_as(path, enforce_file_format=True)
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0]
    view = create_view(series.series_id, "AX")
    apply(command(view, {"thresholdValue": -20.5, "upperThreshold": -20}))
    bitmap = present(view).model_dump(mode="json", by_alias=True)
    numeric = frame(view)
    event = service.build_mpr_state_update_payload(view.view_id)
    for data in (numeric, bitmap, event):
        region = data["mprSegmentationConfig"]["thresholdRegions"][0]
        stats = region["stats"]
        assert stats["sampleCount"] == 7 * 9 * 2 - 1
        assert stats["volumeCm3"] == pytest.approx(125 * 1.5 * .5 / 1000)
        assert stats["huMin"] == -20.25 and stats["huMax"] == -20
        assert stats["huMean"] == pytest.approx((-20.25 * 62 - 20 * 63) / 125)
    for data in (numeric, bitmap):
        shape = data["mprSegmentationOverlay"]["regions"][0]
        assert shape["rect"]["xMin"] == pytest.approx(3 / 11)
        assert shape["rect"]["xMax"] == pytest.approx(5 / 11)
        assert shape["contourWorldPoints"]


def test_exact_fractional_boundary_does_not_narrow_edit_to_float32():
    view = "mpr-ax"
    region = _region("test", threshold_hu=499.99999999)
    region.upper_threshold = 500.99999999
    state = MprSegmentationState(enabled=True, threshold_regions=[region])
    pixels = np.tile(np.array([499, 500, 501, np.inf, np.nan], np.float32), (5, 1))
    selection = ViewerService._build_mpr_segmentation_plane_mask(pixels, state, view, _plane_pose(view))
    np.testing.assert_equal(selection, pixels == 500)


def test_legacy_voi_still_includes_both_endpoints():
    pixels = np.array([[299, 300, 301, 302]], np.float32)
    legacy = MprSegmentationState(enabled=True, lower_value=300, upper_value=301, legacy_enabled=True)
    mask = ViewerService._build_mpr_segmentation_plane_mask(pixels, legacy, "mpr-ax")
    np.testing.assert_equal(mask, [[False, True, True, False]])


@pytest.mark.parametrize("action", ["move", "end"])
def test_wrong_source_rejected_before_first_image(tmp_path, action, monkeypatch):
    series, _ = register(tmp_path, "PT")
    data = command(create_view(series.series_id, "AX"), {"thresholdValue": 1, "upperThreshold": 4}, action=action)
    fresh = view_registry.create(ViewCreateRequest(seriesId=series.series_id, viewType="AX", viewGroupKey="new"))
    data["viewId"] = fresh.view_id
    data.pop("coordinateSpace")
    data["mprSegmentationConfig"]["supportsUpperThreshold"] = True
    view = view_registry.get(fresh.view_id)
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", data))
    assert not reply["ok"] and reply["code"] == "segmentation-intensity-mismatch"
    assert not view.mpr_segmentation.threshold_regions
    server.emit.assert_not_called()


def test_sync_remeasures_the_same_bounds_in_the_target_grid(tmp_path):
    source, target = (phase_view(series) for series in phase_pair(tmp_path, "heterogrid"))
    frame(target)
    apply(command(source, {"thresholdValue": 1000, "upperThreshold": 1011}))
    sync(source, target)
    # The second phase has x + 10*y + 100*z + 1000 HU. Only the first
    # plane contributes the eight values 1001..1008, then 1010 and 1011.
    selected = config(target)["thresholdRegions"][0]
    assert selected["upperThreshold"] == 1011 and selected["stats"]["sampleCount"] == 10
    assert selected["stats"]["volumeCm3"] == pytest.approx(10 * 2.5 * 1.2 * .4 / 1000)
    assert config(source)["thresholdRegions"][0]["stats"]["sampleCount"] == 0


def test_same_id_rescan_during_statistics_never_publishes_replaced_samples(ct, tmp_path, monkeypatch):
    view, _ = ct
    apply(command(view, {"thresholdValue": 200, "upperThreshold": 240}))
    data = command(view, {"thresholdValue": 200, "upperThreshold": 260})
    path = series_registry.get(view.series_id).instances[0].path
    original = path.read_bytes()
    compute = service._refresh_mpr_segmentation_stats_for_view

    def scan():
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
        assert loaded.series_list[0].series_id == view.series_id

    def replace_source(*args, **kwargs):
        compute(*args, **kwargs)
        ds = dcmread(path)
        ds.PixelData = np.full((ds.Rows, ds.Columns), 900, dtype="<i2").tobytes()
        ds.save_as(path, enforce_file_format=True)
        scan()

    with monkeypatch.context() as patch:
        patch.setattr(service, "_refresh_mpr_segmentation_stats_for_view", replace_source)
        with pytest.raises(HTTPException) as exc:
            apply(data)
        assert exc.value.status_code == 409
    region = config(view)["thresholdRegions"][0]
    assert region["upperThreshold"] == 240 and region["stats"]["sampleCount"] == 0
    path.write_bytes(original)
    scan()
    region = config(view)["thresholdRegions"][0]
    assert region["upperThreshold"] == 240 and region["stats"]["sampleCount"] == 4
