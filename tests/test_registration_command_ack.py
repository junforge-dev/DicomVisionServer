"""One-shot registration commands must confirm applied state, including legacy 'end' requests."""
import asyncio
from copy import deepcopy
from threading import Event
from unittest.mock import AsyncMock

import pytest

from app.services.viewer_service import viewer_service
from app.sockets import handlers
from app.sockets.runtime import ViewSocketHub
from tests.test_fusion_registration_source import clean, _export
from tests.test_socket_handlers import _wait_for


def _connect(monkeypatch, view):
    server = AsyncMock()
    hub = ViewSocketHub()
    hub.attach_server(server)
    hub.bind_sid_workspace("sid", view.workspace_id)
    hub.bind_view("sid", view.view_id)
    hub.set_slice_transport("sid", view.view_id, True)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)

    async def send(command, action="end", **kwargs):
        request = dict(viewId=view.view_id, opType="fusionRegistration", subOpType=command, **kwargs)
        if action:
            request["actionType"] = action
        return await handlers._handle_operation(server, "sid", request)
    return send


@pytest.mark.parametrize("action", ["end", None])
@pytest.mark.parametrize("wrong", ["ct", "pet", None])
def test_registration_load_ack_confirms_validated_source_and_state(tmp_path, monkeypatch, action, wrong):
    view, file = _export(tmp_path)
    before = deepcopy(view.view_group)
    if wrong:
        file[wrong]["sourceFingerprint"] = "f" * 64

    async def run():
        send = _connect(monkeypatch, view)
        ack = await send("load", action, fusionRegistrationFile=file)
        assert ack["ok"] is (wrong is None)
        if wrong:
            assert view.view_group == before
        else:
            assert view.view_group.fusion_registration.translate_row_mm == 8
    asyncio.run(run())


@pytest.mark.parametrize("action", ["end", None])
def test_commands_are_not_dropped_or_allowed_to_overtake_pending_drag(tmp_path, monkeypatch, action):
    view, file = _export(tmp_path)
    applied = []
    entered, release = Event(), Event()
    original = viewer_service.handle_view_operation

    def held(payload, *args, **kwargs):
        if payload.sub_op_type == "translate":
            entered.set()
            assert release.wait(5)
        result = original(payload, *args, **kwargs)
        registration = view.view_group.fusion_registration
        applied.append((payload.sub_op_type, registration.translate_row_mm))
        return result

    async def run():
        send = _connect(monkeypatch, view)
        monkeypatch.setattr(viewer_service, "handle_view_operation", held)
        assert await send("translate", x=0, y=0) == {"ok": True}
        try:
            await _wait_for(entered.is_set)
            jobs = [asyncio.create_task(send(cmd, action, **({"fusionRegistrationFile": file} if cmd=="load" else {})))
                    for cmd in ("load", "save", "reset")]
            await asyncio.sleep(0)
            assert not any(job.done() for job in jobs)
        finally:
            release.set()
        assert all(reply["ok"] for reply in await asyncio.gather(*jobs))
        await _wait_for(lambda: not handlers._mpr_operation_queues)
        assert applied == [("translate", 0), ("load", 8), ("save", 8), ("reset", 0)]
        assert view.view_group.fusion_registration.translate_row_mm == 0
    asyncio.run(run())
