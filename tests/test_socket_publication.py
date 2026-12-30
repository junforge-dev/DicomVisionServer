"""A completed render can still wait behind another binary message on this sid."""
import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pydicom import dcmread
import pytest
import socketio

from app.api.routes import view as view_routes
from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceFrameHeader
from app.schemas.view import ViewCloseRequest
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.sockets import handlers
from app.sockets.runtime import ViewSocketHub
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture(autouse=True)
def clean():
    _clear_viewer_state()
    try:
        yield
    finally:
        _clear_viewer_state()


class _Contended(asyncio.Lock):
    """Block the actual binary writer after sampling, without faking its pixels."""
    def __init__(self):
        super().__init__()
        self.blocked = asyncio.Event()

    async def acquire(self):
        if self.locked():
            self.blocked.set()
        return await super().acquire()


@pytest.mark.parametrize(("view_type", "delivery", "stage"), [
    (kind, mode, stage)
    for kind in ("Stack", "AX")
    for mode in ("direct", "numeric")
    for stage in ("waiting", "packing")
] + [("Stack", "webp", "waiting"), ("AX", "webp", "waiting"),
     ("Stack", "operation", "waiting"), ("Stack", "scroll", "waiting")])
@pytest.mark.parametrize("edit", ["replace", "restore", "close", "same"])
def test_revalidate_before_socket_delivery(tmp_path, monkeypatch, view_type, delivery, stage, edit):
    volume = np.zeros((3, 79, 83), dtype=np.int16)
    volume[:, 23:41, 10:26] = -120
    files = write_ct_series(tmp_path, volume).paths

    def register():
        return series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0].series_id

    series = register()
    view = create_view(series, view_type)
    view_id = view.view_id
    if delivery == "scroll":
        # Slider events begin on a displayed frame, after initial selection and fit.
        handlers.viewer_service.render_view_by_id(view_id)
    hub = ViewSocketHub()
    server = socketio.AsyncServer(async_mode="asgi")
    emitted = []

    async def record(event, data=None, to=None, **kwargs):
        if event in ("slice_result", "image_update", "slice_error", "render_error"):
            emitted.append((event, data, to))

    monkeypatch.setattr(server, "emit", record)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)
    monkeypatch.setattr(handlers.four_d_playback_hub, "attach_server", lambda server: None)
    handlers.register_socket_handlers(server)
    hub.bind_sid_workspace("peer", view.workspace_id)
    if delivery != "direct":
        hub.bind_view("peer", view_id)
        hub.set_slice_transport("peer", view_id, delivery == "numeric")
    image = "image_update" if delivery in ("webp", "operation", "scroll") else "slice_result"
    error = "slice_error" if delivery == "direct" else "render_error"

    async def send():
        if delivery in ("operation", "scroll"):
            request = dict(viewId=view_id, opType="reset")
            if delivery == "scroll":
                request.update(opType="scroll", actionType="end", delta=0)
            return (await server.handlers["/"]["view_operation"]("peer", request))["ok"]
        if delivery == "direct":
            request = dict(viewId=view_id, protocol="slice-v1", requestId="delayed", generation=2)
            if view_type == "Stack":
                request["sliceIndex"] = 0
            return (await server.handlers["/"]["slice_request"]("peer", request))["ok"]
        return await hub._emit_render_message_safely(view_id, hub.make_render_request(view_id))

    def rescan():
        if edit == "close":
            view_registry.delete(view_id, view.workspace_id)
            return
        if edit != "same":
            saved = {p: p.read_bytes() for p in files}
            for path in files:
                ds = dcmread(path)
                changed = ds.pixel_array.copy()
                changed[21:45, 27:51] = 155
                ds.PixelData = changed.astype("<i2").tobytes()
                ds.save_as(path, enforce_file_format=True)
            assert register() == series
            if edit == "restore":
                for path in files:
                    path.write_bytes(saved[path])
        assert register() == series

    async def exercise():
        assert await send()
        assert len(emitted) == 1 and emitted[0][0] == image
        old = emitted.pop()[1][1]
        before = view.source_revision
        if stage == "waiting":
            gate = _Contended()
            hub._binary_emit_locks["peer"] = gate
            async with gate:
                pending = asyncio.create_task(send())
                await asyncio.wait_for(gate.blocked.wait(), timeout=5)
                assert not emitted
                await asyncio.to_thread(rescan)
            sent = await asyncio.wait_for(pending, timeout=5)
        else:
            # A real loader thread can retire this source while the response
            # header is being assembled. Do not hold its publication lock here.
            pack = SliceFrameHeader.model_dump
            packed = []

            def pack_during_rescan(header, *args, **kwargs):
                result = pack(header, *args, **kwargs)
                if header.view_id == view_id and not packed:
                    packed.append(header.data_version)
                    worker = ThreadPoolExecutor(max_workers=1)
                    try:
                        worker.submit(rescan).result(timeout=5)
                    finally:
                        # A regression that holds the registry lock must fail,
                        # not wait indefinitely for that same thread on exit.
                        worker.shutdown(wait=False, cancel_futures=True)
                return result

            with monkeypatch.context() as patch:
                patch.setattr(SliceFrameHeader, "model_dump", pack_during_rescan)
                sent = await asyncio.wait_for(send(), timeout=5)
            assert len(packed) == 1
        if edit != "close":
            assert (view.source_revision == before) == (edit == "same")
        frames = [payload[1] for event, payload, target in emitted if event == image and target == "peer"]
        if edit == "same":
            assert sent is True and frames == [old]
        else:
            assert len(frames) == 0, f"{delivery} published a retired frame (matches old bytes: {frames == [old]})"
            assert sent is False
            notices = [data for event, data, target in emitted if event == error and target == "peer"]
            assert notices and notices[0]["viewId"] == view_id
            assert str(tmp_path) not in str(notices) and series not in str(notices)
        if edit != "close":
            emitted.clear()
            assert await send()
            assert len(emitted) == 1 and emitted[0][0] == image
            latest = emitted[0][1][1]
            assert (latest != old) == (edit == "replace")

    asyncio.run(exercise())


@pytest.mark.parametrize("view_type", ["Stack", "PET"])
@pytest.mark.parametrize("retire", ["close", "disconnect", "switch"])
@pytest.mark.parametrize("stage", ["received", "queued", "lookup", "rendered", "writing"])
def test_scroll_end_after_retirement_cannot_replace_new_view(tmp_path, monkeypatch, view_type, retire, stage):
    """The same slider position still needs a final image while its view is active."""
    writer = write_pet_bqml_series if view_type == "PET" else write_ct_series
    writer(tmp_path, np.arange(7 * 32 * 32, dtype=np.int16).reshape(7, 32, 32))
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0]
    first = create_view(series.series_id, view_type)
    second = create_view(series.series_id, view_type)
    hub = ViewSocketHub()
    server = socketio.AsyncServer(async_mode="asgi")
    emitted = []

    async def record(event, data=None, to=None, **kwargs):
        emitted.append((event, data, to))

    monkeypatch.setattr(server, "emit", record)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)
    monkeypatch.setattr(view_routes, "view_socket_hub", hub)
    monkeypatch.setattr(handlers.four_d_playback_hub, "attach_server", lambda server: None)
    handlers.register_socket_handlers(server)
    hub.bind_sid_workspace("peer", first.workspace_id)
    operation = server.handlers["/"]["view_operation"]

    async def scroll(target, sid="peer", delta=0):
        return await operation(sid, dict(viewId=target.view_id, opType="scroll", actionType="end",
                                         interactionId="slider-release", delta=delta))

    async def exercise():
        assert (await scroll(first))["ok"]
        assert len(emitted) == 1 and emitted[0][0] == "image_update"
        assert emitted.pop()[1][0]["viewId"] == first.view_id
        original = first.current_index
        gate = _Contended()
        if stage == "queued":
            key = handlers._resolve_mpr_operation_queue_key(first, first.workspace_id)
            handlers._scroll_locks[key] = gate
        elif stage in ("lookup", "rendered"):
            apply = handlers._handle_view_operation_for_socket

            async def delayed(*args):
                if stage == "lookup":
                    async with gate:
                        return await apply(*args)
                result = await apply(*args)
                async with gate:
                    return result

            monkeypatch.setattr(handlers, "_handle_view_operation_for_socket", delayed)
        elif stage == "writing":
            hub._binary_emit_locks["peer"] = gate
        async with gate:
            if stage != "received":
                pending = asyncio.create_task(scroll(first, delta=1 if stage == "queued" else 0))
                await asyncio.wait_for(gate.blocked.wait(), timeout=5)
            if retire == "close":
                await view_routes.close_view(ViewCloseRequest(viewId=first.view_id), first.workspace_id)
            elif retire == "disconnect":
                hub.unbind_sid("peer")
            else:
                hub.bind_sid_workspace("peer", "different")
            if stage == "received":
                pending = asyncio.create_task(scroll(first))
            if retire == "close":
                hub.bind_view("peer", second.view_id)
        result = await asyncio.wait_for(pending, timeout=5)
        assert result == {"ok": False, "code": "stale-interaction"}
        assert not emitted and first.current_index == original
        if retire == "close":
            # A client that never owned a subscription sees the normal error.
            hub.bind_sid_workspace("foreign", "different")
            foreign = await scroll(first, "foreign")
            assert not foreign["ok"] and "message" in foreign
            assert [e for e, _, peer in emitted if peer == "foreign"] == ["image_error", "render_error"]
            emitted.clear()
        sid = "peer" if retire == "close" else "new"
        hub.bind_sid_workspace(sid, second.workspace_id)
        assert (await scroll(second, sid))["ok"]
        assert [(e, frame[0]["viewId"], to) for e, frame, to in emitted] == [
            ("image_update", second.view_id, sid)
        ]

    asyncio.run(exercise())


def test_rechecking_under_rescan_does_not_stall_other_viewers(tmp_path):
    """An active rescan may hold the publication guard on a worker thread."""
    import threading
    from fastapi import HTTPException

    write_ct_series(tmp_path, np.zeros((3, 16, 16), dtype=np.int16))
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0]
    view = create_view(series.series_id, "Stack")
    hub = ViewSocketHub()
    hub.bind_sid_workspace("peer", view.workspace_id)
    entered = threading.Event()
    release = threading.Event()

    def replacing():
        with view_registry.publication_guard():
            entered.set()
            assert release.wait(3), "the event loop blocked on the publication guard"
            view.source_revision += 1

    async def exercise():
        process = asyncio.create_task(asyncio.to_thread(replacing))
        try:
            while not entered.is_set():
                await asyncio.sleep(0.001)
            attempt = asyncio.create_task(hub._check_publication("peer", view.view_id, view.source_revision))
            await asyncio.sleep(0.01)
            assert not attempt.done()
        finally:
            release.set()
            await process
        with pytest.raises(HTTPException) as exc:
            await attempt
        assert exc.value.status_code == 409
        await hub._check_publication("peer", view.view_id, view.source_revision)

    asyncio.run(asyncio.wait_for(exercise(), timeout=6))
