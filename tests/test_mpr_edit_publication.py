"""Hold a completed voxel traversal until a new source or edit has won."""

import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread

from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewOperationRequest
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.sockets import handlers
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_mpr_intensity import command, frame, register
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import apply, service


@pytest.fixture(autouse=True)
def clean():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def edit(view, selection, value):
    if selection == "sphere":
        data = command(view)
        data["mprSegmentationConfig"]["voiSpheres"] = [
            {"id": "s", "centerWorld": frame(view)["mprPlane"]["centerWorld"], "radiusMm": value}
        ]
        return data
    if selection == "PET":
        return command(view, {"thresholdMode": "absolute", "thresholdValue": value / 100},
                       {"unit": "SUVbw"})
    region = {"thresholdValue": value * 100}
    if selection == "bounded":
        region["upperThreshold"] = 700
    return command(view, region)


@pytest.mark.parametrize("selection", ["CT", "PET", "sphere", "bounded"])
@pytest.mark.parametrize("winner", ["rescan", "edit", "clear"])
def test_delayed_statistics_cannot_overwrite_new_selection_or_source(
    tmp_path, monkeypatch, selection, winner,
):
    series, _ = register(tmp_path, "PT" if selection == "PET" else "CT")
    view = create_view(series.series_id, "AX")
    apply(edit(view, selection, 2))
    stale = edit(view, selection, 3)
    newer = edit(view, selection, 4) if winner == "edit" else command(view)
    before = view.mpr_segmentation
    compute = service._refresh_mpr_segmentation_stats_for_view
    winner_state = None

    def finish_first(target, state, **kwargs):
        nonlocal winner_state
        compute(target, state, **kwargs)
        monkeypatch.setattr(service, "_refresh_mpr_segmentation_stats_for_view", compute)
        items = state.voi_spheres if selection == "sphere" else state.threshold_regions
        assert items[0].stats.sample_count > 0
        if winner == "rescan":
            old = series_registry.get(view.series_id)
            path = old.instances[0].path
            ds = dcmread(path)
            ds.PixelData = np.full_like(ds.pixel_array, 900).tobytes()
            ds.save_as(path, enforce_file_format=True)
            series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
            assert series_registry.get(view.series_id) is not old
        else:
            apply(newer)
            assert view.mpr_segmentation is not before
        winner_state = view.mpr_segmentation

    monkeypatch.setattr(service, "_refresh_mpr_segmentation_stats_for_view", finish_first)
    with pytest.raises(HTTPException) as exc:
        apply(stale)
    assert exc.value.status_code == 409
    assert winner_state is not None and view.mpr_segmentation is winner_state
    apply(edit(view, selection, 5))
    assert view.mpr_segmentation is not winner_state
    assert view.mpr_segmentation.statistics_confirmed


def test_pet_unit_change_wins_during_legacy_threshold_computation(tmp_path, monkeypatch):
    series, _ = register(tmp_path, "PT")
    view = create_view(series.series_id, "AX")
    apply(edit(view, "PET", 2))
    data = edit(view, "PET", 3)
    compute = service._refresh_mpr_segmentation_stats_for_view
    converted = None

    def change_unit(*args, **kwargs):
        nonlocal converted
        compute(*args, **kwargs)
        monkeypatch.setattr(service, "_refresh_mpr_segmentation_stats_for_view", compute)
        apply(dict(viewId=view.view_id, opType="petConfig", petUnit="kBqml"))
        converted = view.mpr_segmentation

    monkeypatch.setattr(service, "_refresh_mpr_segmentation_stats_for_view", change_unit)
    with pytest.raises(HTTPException) as exc:
        apply(data)
    assert exc.value.status_code == 409
    assert view.mpr_segmentation is converted
    assert converted.intensity_context.unit == "kBqml"
    assert converted.threshold_regions[0].stats.intensity_context.unit == "kBqml"


def test_displaced_preview_without_ack_does_not_emit_an_image_error(tmp_path):
    series, _ = register(tmp_path, "CT")
    view = create_view(series.series_id, "AX")
    data = edit(view, "CT", 2)
    data.update(actionType="move", expectedMprSamplingRevision=data["expectedMprSamplingRevision"] + 1)
    previous = view.mpr_segmentation
    server = AsyncMock()
    operation = handlers._QueuedMprOperation(
        ViewOperationRequest(**data), server, "sid", view.workspace_id,
    )
    asyncio.run(handlers._process_queued_mpr_operation(operation))
    assert view.mpr_segmentation is previous
    server.emit.assert_not_called()


@pytest.mark.parametrize("selection", ["CT", "PET", "sphere", "bounded"])
def test_stale_selection_rejected_without_removing_the_display(tmp_path, monkeypatch, selection):
    series, _ = register(tmp_path, "PT" if selection == "PET" else "CT")
    view = create_view(series.series_id, "AX")
    data = edit(view, selection, 2)
    previous = view.mpr_segmentation
    data["expectedMprSamplingRevision"] += 1
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", data))
    assert reply == {"ok": False, "code": "stale-interaction"}
    assert view_registry.get(view.view_id).mpr_segmentation is previous
    server.emit.assert_not_called()


@pytest.mark.parametrize("displace", ["closed", "sampling", "workspace"])
def test_stale_or_foreign_target_cannot_acquire_selection(tmp_path, monkeypatch, displace):
    series, _ = register(tmp_path, "CT")
    view = create_view(series.series_id, "AX")
    data = edit(view, "CT", 2)
    previous = view.mpr_segmentation
    workspace = "different" if displace == "workspace" else view.workspace_id
    compute = service._refresh_mpr_segmentation_stats_for_view

    def invalidate(*args, **kwargs):
        assert displace != "workspace", "A foreign workspace cannot start a traversal"
        compute(*args, **kwargs)
        if displace == "closed":
            view_registry.delete(view.view_id, workspace_id=workspace)
        else:
            view.view_group.mpr_sampling_revision += 1

    monkeypatch.setattr(service, "_refresh_mpr_segmentation_stats_for_view", invalidate)
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: workspace)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", data))
    assert reply == {"ok": False, "code": "stale-interaction"}
    assert view.mpr_segmentation is previous
    server.emit.assert_not_called()
