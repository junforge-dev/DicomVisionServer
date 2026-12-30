"""Remote and numeric edits refer to the volume presented at gesture start."""
import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread

from app.schemas.dicom import LoadFolderRequest
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.sockets import handlers
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_mpr_intensity import command, frame, register
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import apply, present, service


@pytest.fixture(autouse=True)
def clean():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def remote(view):
    return dict(viewId=view.view_id, opType="mprSegmentation", actionType="end",
                mprSegmentationConfig=command(view, {"thresholdValue": 250})["mprSegmentationConfig"],
                expectedSegmentationDataVersion=present(view).data_version)


def replace_volume(view, path):
    for p in path.glob("*.dcm"):
        ds = dcmread(p)
        ds.PixelData = np.full_like(ds.pixel_array, 900).tobytes()
        ds.save_as(p, enforce_file_format=True)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(path)))
    assert loaded.series_list[0].series_id == view.series_id
    assert view_registry.get(view.view_id) is view


@pytest.mark.parametrize("action", ["start", "move", "end"])
def test_old_bitmap_rejected_before_binding_or_displacing_a_newer_preview(tmp_path, monkeypatch, action):
    series, _ = register(tmp_path, "CT")
    view = create_view(series.series_id, "AX")
    old = remote(view)
    old["actionType"] = action
    replace_volume(view, tmp_path)
    pending = view.view_group.pending_mpr_reanchor
    assert pending is not None
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", old))
    assert reply == {"ok": False, "code": "stale-interaction"}
    assert view.view_group.pending_mpr_reanchor is pending and not view.mpr_segmentation.threshold_regions
    server.emit.assert_not_called()
    current = remote(view)
    assert current["expectedSegmentationDataVersion"] != old["expectedSegmentationDataVersion"]
    apply(current)
    stats = view.mpr_segmentation.threshold_regions[0].stats
    assert stats.sample_count == 7 * 9 * 11 and stats.hu_mean == 900


def test_source_is_rechecked_after_waiting_in_queue(tmp_path, monkeypatch):
    series, _ = register(tmp_path, "CT")
    view = create_view(series.series_id, "AX")
    old = remote(view)
    real_queue = handlers._enqueue_mpr_operation

    def enqueue(*args, **kwargs):
        real_queue(*args, **kwargs)
        replace_volume(view, tmp_path)

    monkeypatch.setattr(handlers, "_enqueue_mpr_operation", enqueue)
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", old))
    assert reply == {"ok": False, "code": "stale-interaction"}
    assert not view.mpr_segmentation.threshold_regions
    server.emit.assert_not_called()


def test_unchanged_source_can_use_registration_digests_before_cache_warmup(tmp_path, monkeypatch):
    series, image = register(tmp_path, "CT")
    view = create_view(series.series_id, "AX")
    data = remote(view)
    series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    registered = series_registry.get(view.series_id)
    registered.volume_cache_key = None
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", data))
    assert reply["ok"] is True
    stats = view.mpr_segmentation.threshold_regions[0].stats
    assert stats.sample_count == np.count_nonzero(image > 250)
    assert stats.hu_mean == pytest.approx(image[image > 250].mean())


@pytest.mark.parametrize("displace", ["workspace", "operation", "missing-config", "wrong-token"])
def test_checked_source_never_authorizes_a_different_target(tmp_path, monkeypatch, displace):
    series, _ = register(tmp_path, "CT")
    view = create_view(series.series_id, "AX")
    data = remote(view)
    owner = view.workspace_id
    if displace == "workspace":
        owner = "another-workspace"
    elif displace == "operation":
        data.update(opType="window", ww=120, wl=20)
    elif displace == "missing-config":
        data.pop("mprSegmentationConfig")
    else:
        data["expectedSegmentationDataVersion"] = "volume::" + "a" * 64
    window = view.window_width, view.window_center
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: owner)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", data))
    assert reply == {"ok": False, "code": "stale-interaction"}
    assert (view.window_width, view.window_center) == window
    assert not view.mpr_segmentation.threshold_regions
    server.emit.assert_not_called()


@pytest.mark.parametrize("modality", ["CT", "PT"])
def test_version_is_optional_independent_of_window_and_plane_checks(tmp_path, modality):
    series, _ = register(tmp_path, modality)
    view = create_view(series.series_id, "AX")
    request = command(view, {"thresholdValue": .1 if modality == "PT" else 250})
    legacy = request["mprSegmentationConfig"]
    legacy["supportsDataVersionCheck"] = False
    apply(request)
    before = view.mpr_segmentation
    image = present(view)
    assert image.data_version == series.data_version
    for config in (image.mpr_segmentation_config.model_dump(by_alias=True),
                   frame(view)["mprSegmentationConfig"],
                   service.build_mpr_state_update_payload(view.view_id)["mprSegmentationConfig"]):
        assert config["supportsDataVersionCheck"] is True
    request["expectedSegmentationDataVersion"] = "volume::" + "0" * 64
    with pytest.raises(HTTPException) as exc:
        apply(request)
    assert exc.value.status_code == 409 and view.mpr_segmentation is before
    request["expectedSegmentationDataVersion"] = image.data_version
    apply(request)
    assert view.mpr_segmentation is not before
    request["expectedMprSamplingRevision"] += 1
    with pytest.raises(HTTPException) as exc:
        apply(request)
    assert exc.value.status_code == 409


@pytest.mark.parametrize("invalid", [None, "", "volume::123", "a" * 64, 1, False])
def test_bad_source_token_cannot_downgrade_to_a_legacy_edit(tmp_path, monkeypatch, invalid):
    series, _ = register(tmp_path, "CT")
    view = create_view(series.series_id, "AX")
    data = remote(view)
    data["expectedSegmentationDataVersion"] = invalid
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", data))
    assert reply == {"ok": False, "code": "stale-interaction"}
    assert not view.mpr_segmentation.threshold_regions
    server.emit.assert_not_called()
