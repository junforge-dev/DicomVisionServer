"""A completed 2D render cannot recreate the binary queue of a disconnected client."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import socketio

from app.services import slice_service
from app.sockets import handlers
from app.sockets.runtime import ViewSocketHub


def _frame():
    return SimpleNamespace(header=SimpleNamespace(view_id="v", model_dump=lambda **_: {"viewId": "v"}),
                           pixels=b"plane", source_revision=1)


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize(("retire_at", "reconnect"), [
    ("rendering", False), ("queued", False), ("queued", True), ("publishing", False), ("publishing", True),
])
def test_retired_sender_drops_only_its_late_frames(numeric, retire_at, reconnect):
    async def run():
        hub, server = ViewSocketHub(), SimpleNamespace(emit=AsyncMock())
        hub.attach_server(server)
        entered, resume = asyncio.Event(), asyncio.Event()
        hub.bind_sid_workspace("reader", None)

        async def emit():
            if numeric:
                await hub.emit_numeric_slice("reader", _frame())
            else:
                await hub.emit_image_update(server, "reader", ({"viewId": "v"}, b"png"), source_revision=1)

        async def publish(*_):
            if retire_at == "publishing":
                entered.set()
                await resume.wait()

        hub._check_publication = publish

        class Sender(asyncio.Lock):
            async def acquire(self):
                if self.locked():
                    entered.set()
                return await super().acquire()

        if retire_at == "queued":
            old = hub._binary_emit_locks["reader"] = Sender()
            await old.acquire()
        if retire_at != "rendering":
            pending = asyncio.create_task(emit())
            await asyncio.wait_for(entered.wait(), 2)
        hub.unbind_sid("reader")
        if reconnect:
            hub.bind_sid_workspace("reader", None)
        if retire_at == "queued":
            old.release()
        resume.set()
        if retire_at == "rendering":
            await emit()
        else:
            await asyncio.wait_for(pending, 2)
        server.emit.assert_not_awaited()
        if "reader" not in hub._sid_workspaces:
            assert not hub._binary_emit_locks
            hub.bind_sid_workspace("reader", None)
        await emit()
        server.emit.assert_awaited_once()
        hub.unbind_sid("reader")
        assert not hub._binary_emit_locks

    asyncio.run(run())


@pytest.mark.parametrize("reconnect", [False, True])
@pytest.mark.parametrize("stage", ["sampling", "failure", "publishing"])
def test_retired_direct_slice_cannot_requeue_an_image_or_error(monkeypatch, reconnect, stage):
    async def run():
        hub, server = ViewSocketHub(), socketio.AsyncServer(async_mode="asgi")
        monkeypatch.setattr(server, "emit", AsyncMock())
        monkeypatch.setattr(handlers, "view_socket_hub", hub)
        monkeypatch.setattr(handlers.four_d_playback_hub, "attach_server", lambda server: None)
        handlers.register_socket_handlers(server)
        hub.bind_sid_workspace("reader", "a")
        entered, resume = asyncio.Event(), asyncio.Event()

        async def sample(func, *args):
            assert func is slice_service.request_slice
            if stage != "publishing":
                entered.set()
                await resume.wait()
            if stage == "failure":
                raise ValueError("obsolete sample")
            return _frame()

        async def publish(*_):
            entered.set()
            await resume.wait()

        monkeypatch.setattr(handlers.asyncio, "to_thread", sample)
        monkeypatch.setattr(hub, "_check_publication", publish)
        operation = server.handlers["/"]["slice_request"]
        request = {"viewId": "v", "generation": 1, "requestId": "old"}
        pending = asyncio.create_task(operation("reader", request))
        await asyncio.wait_for(entered.wait(), timeout=2)
        hub.unbind_sid("reader")
        if reconnect:
            hub.bind_sid_workspace("reader", "a")
        resume.set()
        result = await asyncio.wait_for(pending, timeout=2)
        server.emit.assert_not_awaited()
        assert result == {"ok": False, "code": "stale-interaction"}
        assert not hub._binary_emit_locks
        if not reconnect:
            entered.clear()
            result = await operation("reader", request)
            assert not result["ok"] and not entered.is_set()
            server.emit.assert_not_awaited()

    asyncio.run(run())
