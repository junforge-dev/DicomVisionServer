"""Keep the last setting for a 2D PET even while the previous unit is being derived."""
import asyncio
from threading import Event
from unittest.mock import AsyncMock

import pytest

from app.sockets import handlers
from app.sockets.runtime import ViewSocketHub
from tests.test_mpr_intensity import clean, frame, register  # noqa: F401
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import present, service
from tests.test_socket_handlers import _wait_for


@pytest.mark.parametrize("kind", ["PET", "Stack"])
@pytest.mark.parametrize("after", ["return", "range", "retired"])
def test_last_pet_command_follows_slow_conversion(tmp_path, monkeypatch, kind, after):
    series, _ = register(tmp_path, "PT")
    view = create_view(series.series_id, kind)
    initial = "source" if kind == "Stack" else "SUVbw"
    assert frame(view)["petInfo"]["petUnit"] == initial
    server = AsyncMock()
    hub = ViewSocketHub()
    hub.attach_server(server)
    hub.bind_sid_workspace("sid", view.workspace_id)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)
    entered, release = Event(), Event()
    apply = service.handle_view_operation
    calls = []

    def hold(payload, *args, **kwargs):
        calls.append(payload.pet_unit or "range")
        if payload.pet_unit == "kBqml":
            entered.set()
            assert release.wait(5)
        return apply(payload, *args, **kwargs)

    monkeypatch.setattr(service, "handle_view_operation", hold)

    async def run():
        def start(**params):
            data = dict(viewId=view.view_id, opType="petConfig", **params)
            return asyncio.create_task(handlers._handle_operation(server, "sid", data))

        first = start(petUnit="kBqml")
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            second = start(petUnit=initial) if after == "return" else start(petWindowMin=0., petWindowMax=1.625)
            await _wait_for(lambda: len(calls) > 1 or any(
                item.payload.view_id == view.view_id
                for state in handlers._mpr_operation_queues.values() for item in state.completed
            ))
            if after == "retired":
                hub.unbind_sid("sid")
        finally:
            release.set()
        a, b = await asyncio.gather(first, second)
        if after == "retired":
            assert b == {"ok": False, "code": "stale-interaction"}
            assert calls == ["kBqml"]
            assert not any(call.args[0] == "image_update" for call in server.emit.await_args_list)
        else:
            assert a["ok"] and b["ok"]
            assert calls == ["kBqml", initial if after == "return" else "range"]

    asyncio.run(run())
    info = frame(view)["petInfo"]
    assert info["petUnit"] == (initial if after == "return" else "kBqml")
    if after == "range":
        assert info["petWindowMax"] == pytest.approx(1.625)
    if after == "retired":
        assert info["petWindowMax"] != pytest.approx(1.625)
    if kind == "PET":
        result = present(view).pet_info
        assert result.pet_unit == info["petUnit"]
        assert result.pet_window_max == pytest.approx(info["petWindowMax"])
