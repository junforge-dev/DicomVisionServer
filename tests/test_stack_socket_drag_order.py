import asyncio
import math
from threading import Event
from unittest.mock import AsyncMock

import numpy as np
import pytest

from app.schemas.dicom import LoadFolderRequest
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from app.sockets import handlers
from app.sockets.runtime import ViewSocketHub
from tests.support.dicom_phantoms import write_pet_bqml_series
from tests.test_numeric_slice import create_view, volume_series
from tests.test_socket_handlers import _wait_for


def socket_drag(monkeypatch, view, op, block_action):
    server = AsyncMock()
    hub = ViewSocketHub()
    hub.attach_server(server)
    hub.bind_sid_workspace("sid", view.workspace_id)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)
    entered, release = Event(), Event()
    apply = viewer_service.handle_view_operation

    def held(payload, *args, **kwargs):
        if payload.action_type == block_action and not entered.is_set():
            entered.set()
            assert release.wait(5)
        return apply(payload, *args, **kwargs)

    monkeypatch.setattr(viewer_service, "handle_view_operation", held)

    async def send(action, x, y, interaction=None):
        data = dict(viewId=view.view_id, opType=op, actionType=action, x=x, y=y,
                    canvasWidth=412, canvasHeight=639, imageFormat="webp")
        if interaction:
            data["interactionId"] = interaction
        assert await handlers._handle_operation(server, "sid", data) == {"ok": True}

    def frames():
        return [call.args[1][0] for call in server.emit.await_args_list if call.args[0] == "image_update"]

    return send, frames, entered, release


def test_concurrent_last_move_and_end_use_drag_origin_once(volume_series, monkeypatch):
    view = create_view(volume_series[0], "Stack")
    view.width, view.height = 412, 639
    view.is_initialized, view.zoom = True, 412 / 96
    expected = view.zoom * math.exp(-3.2 * 40 / 639)

    async def run():
        send, frames, entered, release = socket_drag(monkeypatch, view, "zoom", "move")
        await send("start", 0, 0, "a")
        move = asyncio.create_task(send("move", 24, 40, "a"))
        try:
            await _wait_for(entered.is_set)
            await send("end", 24, 40, "a")
        finally:
            release.set()
        await move
        await _wait_for(lambda: not handlers._mpr_operation_queues)
        assert view.zoom == pytest.approx(expected)
        await _wait_for(lambda: any(frame.get("exportFrameToken") for frame in frames()))
        newest = max(frames(), key=lambda frame: frame["renderRevision"])
        assert newest["interactionId"] == "a" and not newest["fastPreview"] and newest["exportFrameToken"]
        assert newest["transform"]["zoom"] == pytest.approx(expected)

    asyncio.run(run())


def test_final_is_drained_when_stack_preview_worker_already_holds_lock(volume_series, monkeypatch):
    view = create_view(volume_series[0], "Stack")
    hub = ViewSocketHub()
    hub.attach_server(AsyncMock())
    hub.bind_view("sid", view.view_id)

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        emitted = []

        async def hold_preview(view_id, request):
            if request.fast_preview:
                entered.set()
                await release.wait()
            emitted.append((request.render_revision, request.fast_preview))
            return True

        monkeypatch.setattr(hub, "_emit_render_message", hold_preview)
        await hub.schedule_render_batch((view.view_id,), fast_preview=True)
        await asyncio.wait_for(entered.wait(), 2)
        worker = next(iter(hub._preview_worker_tasks.values()))
        try:
            await hub.emit_render_for_view(view.view_id, fast_preview=False)
        finally:
            release.set()
        await asyncio.wait_for(worker, 2)
        assert (2, False) in emitted
        assert not hub._pending_render_requests

    asyncio.run(run())


@pytest.mark.parametrize("finish_old", [False, True], ids=["queued", "legacy-frame-first"])
def test_rapid_restart_preserves_old_idless_move_and_end(tmp_path, volume_series, monkeypatch, finish_old):
    root = tmp_path / "pet"
    write_pet_bqml_series(root, np.full((3, 6, 8), 5000))
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)))
    view = create_view(series.series_list[0].series_id, "PET")
    view.width, view.height = 824, 639
    view.is_initialized = True
    view.offset_x, view.offset_y = 1, 2

    async def run():
        send, frames, entered, release = socket_drag(monkeypatch, view, "pan", "start")
        start = asyncio.create_task(send("start", 0, 0))
        try:
            await _wait_for(entered.is_set)
            await send("move", 1, 2)
            await send("move", 10, 20)
            await send("end", 0, 0)  # Older clients don't repeat the final displacement.
            if finish_old:
                # A completed legacy drag can publish an exportable frame without an ID.
                release.set()
                await _wait_for(lambda: any(f.get("exportFrameToken") for f in frames()))
                old = next(f for f in frames() if f.get("exportFrameToken"))
                assert "interactionId" not in old
                assert (old["transform"]["offsetX"], old["transform"]["offsetY"]) == (21, 22)
            await send("start", 0, 0, "b")
            await send("move", 3, 4, "b")
            await send("end", 5, -7, "b")
        finally:
            release.set()
        await start
        await _wait_for(lambda: not handlers._mpr_operation_queues)
        assert (view.offset_x, view.offset_y) == (1 + 2 * (10 + 5), 2 + 20 - 7)
        assert view.drag_origin_offset_x is None and view.drag_origin_offset_y is None
        await _wait_for(lambda: any(f.get("exportFrameToken") and f.get("interactionId") == "b" for f in frames()))
        newest = max(frames(), key=lambda frame: frame["renderRevision"])
        assert (newest["transform"]["offsetX"], newest["transform"]["offsetY"]) == (31, 15)
        assert newest["interactionId"] == "b" and newest["exportFrameToken"]

    asyncio.run(run())
