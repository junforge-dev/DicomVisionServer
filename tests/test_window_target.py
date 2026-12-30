"""A linked window belongs to the displayed scale on its target, not just the tab."""
import asyncio
from unittest.mock import AsyncMock

import numpy as np
from pydicom import dcmread
import pytest

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewOperationRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from app.sockets import handlers
from app.sockets.runtime import RenderRequest, ViewSocketHub
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture
def target(tmp_path, monkeypatch):
    _clear_viewer_state()
    files = write_ct_series(tmp_path, np.arange(3 * 12 * 16).reshape(3, 12, 16)).paths
    for i, path in enumerate(files):
        ds = dcmread(path)
        ds.WindowWidth, ds.WindowCenter = (700, 1152) if i == 2 else (400, 40)
        if i == 2:
            ds.RescaleType = "Bq/ml"
            ds.RescaleIntercept = 1024
        ds.save_as(path, enforce_file_format=True)
    def register():
        return series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0].series_id
    view = create_view(register(), "Stack")
    viewer_service.snapshot_view_by_id_for_render(view.view_id)
    def move(i):
        viewer_service.handle_view_operation(ViewOperationRequest(
            viewId=view.view_id, opType="scroll", delta=i-view.current_index,
        ), defer_render=True)
        assert view.current_index == i
    move(0)
    hub = ViewSocketHub()
    server = AsyncMock()
    hub.attach_server(server)
    hub.bind_sid_workspace("sid", view.workspace_id)
    hub.bind_view("sid", view.view_id)
    hub.set_slice_transport("sid", view.view_id, True)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)

    async def send(**fields):
        return await handlers._handle_operation(server, "sid", dict(viewId=view.view_id, opType="window", **fields))
    try:
        yield view, server, send, move, register, files
    finally:
        _clear_viewer_state()


def display(view):
    image = viewer_service.render_view_by_id(view.view_id, image_format="png")
    return dict(expectedDataVersion=image.meta.data_version, expectedWindowDomain=image.meta.window_domain)


def values(view):
    return (view.current_index, view.window_width, view.window_center, view.prefer_voi_lut,
            view.drag_origin_window_width, view.drag_origin_window_center)


def test_window_proof_is_on_full_and_preview_frames(target):
    view, _, _, move, _, _ = target
    for index in (0, 1, 2):
        move(index)
        normal = display(view)
        header = request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=index), view.workspace_id).header
        assert header.metadata["supportsWindowCheck"] is True
        assert header.data_version == normal["expectedDataVersion"]
        for mode in ("full", "stack-pixel-preview", "stack-preview-lite"):
            fast = mode != "full"
            image = viewer_service.render_view_by_id(view.view_id, image_format="png", fast_preview=fast, metadata_mode=mode)
            meta = ViewSocketHub.build_image_update_payload(image.meta, RenderRequest(metadata_mode=mode, fast_preview=fast))
            assert meta["supportsWindowCheck"] is True
            assert meta["windowDomain"] == normal["expectedWindowDomain"] == header.metadata["windowDomain"]
            assert meta["dataVersion"] == header.data_version
            assert meta.get("windowUnit") == header.metadata.get("windowUnit") == ("HU" if index < 2 else None)


@pytest.mark.parametrize("fields", [
    dict(ww=1500, wl=-600), dict(subOpType="restoreSourceWindow", ww=400, wl=40),
    dict(actionType="start"), dict(actionType="move", x=27, y=-16),
    dict(actionType="end", x=25, y=-9, interactionId="drag", canvasWidth=320, canvasHeight=240),
])
def test_late_gesture_and_preset_reject_a_different_domain(target, fields):
    view, server, send, move, _, _ = target
    async def run():
        origin = display(view)
        move(2)
        before = values(view)
        assert before[1:3] == (700, 1152)
        result = await send(**origin, **fields)
        assert result == {"ok": False, "code": "window-source-changed"}
        assert values(view) == before
        server.emit.assert_not_called()
        assert (await send(**display(view), ww=.125, wl=-2.5))["ok"]
        assert values(view)[1:3] == (.125, -2.5)
    asyncio.run(run())


def test_same_domain_scroll_then_new_source_with_the_same_domain_code(target):
    view, server, send, move, register, files = target
    async def run():
        first = display(view)
        move(1)
        assert register() == view.series_id  # same registered source, potentially a fresh record
        assert (await send(**first, ww=1500, wl=-600))["ok"]
        assert values(view)[1:3] == (1500, -600)
        assert (await send(**first, subOpType="restoreSourceWindow", ww=400, wl=40))["ok"]
        assert values(view)[1:4] == (400, 40, True)
        ds = dcmread(files[0])
        ds.PixelData = (ds.pixel_array + 7).astype("<i2").tobytes()
        ds.save_as(files[0], enforce_file_format=True)
        assert register() == view.series_id
        new = display(view)
        assert new["expectedDataVersion"] != first["expectedDataVersion"]
        assert new["expectedWindowDomain"] == first["expectedWindowDomain"]
        server.emit.reset_mock()
        before = values(view)
        assert await send(**first, ww=42, wl=20) == {"ok": False, "code": "window-source-changed"}
        assert before == values(view)
        server.emit.assert_not_called()
        assert (await send(ww=21, wl=30))["ok"]  # unguarded legacy client
        assert values(view)[1:3] == (21, 30)
    asyncio.run(run())


def test_guard_pairs_are_required_and_never_move_the_original(target):
    view, server, send, *_ = target
    async def run():
        before = values(view)
        proof = display(view)
        for bad in (dict(expectedDataVersion=proof["expectedDataVersion"]),
                    dict(expectedWindowDomain=proof["expectedWindowDomain"]),
                    dict(expectedDataVersion=None, expectedWindowDomain=None),
                    dict(**proof, numericSliceContext=dict(sliceIndex=2, frameId="old", dataVersion="old", navigationGeneration=1))):
            assert not (await send(**bad, ww=42, wl=12))["ok"]
        assert before == values(view)
        server.emit.assert_not_called()
    asyncio.run(run())


@pytest.mark.parametrize("crossed", [False, True])
def test_recheck_a_queued_drag_and_resolve_every_coalesced_reply(target, monkeypatch, crossed):
    view, _, send, move, *_ = target
    original = handlers._process_queued_mpr_operation
    async def run():
        proof = display(view)
        waiting, release = asyncio.Event(), asyncio.Event()
        async def delay(op):
            waiting.set()
            await release.wait()
            await original(op)
        monkeypatch.setattr(handlers, "_process_queued_mpr_operation", delay)
        first = asyncio.create_task(send(**proof, actionType="start"))
        await asyncio.wait_for(waiting.wait(), 2)
        items = [asyncio.create_task(send(**proof, actionType="move", x=i, y=-i)) for i in range(1, 8)]
        end = asyncio.create_task(send(**proof, actionType="end"))
        await asyncio.sleep(0)
        move(2 if crossed else 1)
        before = values(view)
        release.set()
        results = await asyncio.wait_for(asyncio.gather(first, *items, end), 3)
        assert results[1:-2] == [{"ok": False, "code": "window-superseded"}] * 6
        accepted = [results[0], results[-2], results[-1]]
        if crossed:
            assert accepted == [{"ok": False, "code": "window-source-changed"}] * 3
            assert values(view) == before
        else:
            assert all(item["ok"] for item in accepted)
            assert view.window_width > before[1] and view.window_center > before[2]
            assert view.drag_origin_window_width is view.drag_origin_window_center is None
    asyncio.run(run())
