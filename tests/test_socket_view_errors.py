"""Keep socket subscriptions, frame formats and errors scoped to the requested view and connection."""
import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import numpy as np
import pytest
import socketio
from fastapi import BackgroundTasks

from app.api.routes import view as view_routes
from app.models.viewer import ViewRecord
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewSetSizeRequest
from app.services.series_registry import series_registry
from app.services.viewer_operation_handlers import OperationRenderOutcome
from app.services.workspace_activity import WorkspaceActivityService
from app.sockets import handlers
from app.sockets.four_d_playback import FourDPlaybackHub
from app.sockets.runtime import ViewSocketHub
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series


@pytest.fixture
def sockets(monkeypatch):
    hub = ViewSocketHub()
    server = socketio.AsyncServer(async_mode="asgi")
    events = []

    async def record(event, data, *, to):
        events.append((event, data, to))

    monkeypatch.setattr(server, "emit", record)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)
    monkeypatch.setattr(view_routes, "view_socket_hub", hub)
    monkeypatch.setattr(handlers, "four_d_playback_hub", FourDPlaybackHub())
    handlers.register_socket_handlers(server)
    for view_id in ("view-a", "view-b"):
        view = ViewRecord(view_id, "series", "Stack", workspace_id="owner", width=256, height=256, is_initialized=True)
        monkeypatch.setitem(handlers.view_registry._view_by_id, view_id, view)
    hub.bind_sid_workspace("main", "owner")
    hub.bind_sid_workspace("other", "owner")
    hub.bind_sid_workspace("foreign", "different")
    return hub, server.handlers["/"], events


def fail_render_queue(_):
    raise RuntimeError("queue unavailable")


def test_http_resize_failure_after_opening_another_view_stays_with_first_view(sockets, monkeypatch):
    hub, callbacks, events = sockets
    monkeypatch.setattr(hub, "_get_render_lock", fail_render_queue)

    async def run():
        bind = callbacks["bind_view"]
        await bind("main", {"viewId": "view-a", "render": False, "sliceProtocol": "slice-v1"})
        tasks = BackgroundTasks()
        payload = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 256, "height": 256})
        accepted = view_routes.set_view_size(payload, tasks, "owner")
        assert accepted.view_id == "view-a"
        assert accepted.model_dump(by_alias=True)["supportsConditionalBind"] is True
        await bind("main", {"viewId": "view-b", "render": False})
        await bind("other", {"viewId": "view-b", "render": False})
        events.clear()
        await tasks()
        hub.unbind_sid("main")
        assert not await hub.emit_error_for_view("view-a", "late failure")

    asyncio.run(run())
    error = {"message": "queue unavailable", "viewId": "view-a"}
    assert events == [("image_error", error, "main"), ("render_error", error, "main")]


def test_initial_render_error_preserves_bind_ack_and_targets_requesting_sid(sockets, monkeypatch):
    hub, callbacks, events = sockets
    monkeypatch.setattr(hub, "_get_render_lock", fail_render_queue)
    hub.bind_view("other", "view-a")
    response = asyncio.run(callbacks["bind_view"]("main", {"viewId": "view-a"}))
    assert response == {"ok": False, "message": "queue unavailable"}
    assert events == [
        ("view_bound", {"viewId": "view-a"}, "main"),
        ("render_error", {"message": "queue unavailable", "viewId": "view-a"}, "main"),
    ]


@pytest.mark.parametrize(("event", "data", "errors"), [
    ("bind_view", {"view_id": "view-a", "sliceProtocol": "slice-v1"}, ["render_error"]),
    ("view_hover", {"viewId": "view-a", "x": 0.5, "y": 0.5}, ["image_error"]),
    ("set_view_size", {"view_id": "view-a", "opType": "setSize", "size": {"width": 1, "height": 1}},
     ["image_error", "render_error"]),
    ("set_view_size", {"viewId": "view-a", "opType": "setSize", "size": {"width": 1, "height": 1},
                       "sliceProtocol": "slice-v1"}, ["image_error", "render_error"]),
    ("view_operation", {"viewId": "view-a", "opType": "pseudocolor", "pseudocolorPreset": "rainbow",
                        "sliceProtocol": "slice-v1"}, ["image_error", "render_error"]),
    ("view_operation", {"viewId": "view-a", "opType": "scroll", "delta": 1}, ["image_error", "render_error"]),
    ("mpr_crosshair_state", {"viewId": "view-a", "opType": "scroll"}, ["image_error", "render_error"]),
])
def test_denied_view_is_only_echoed_to_requester_without_binding(sockets, event, data, errors):
    hub, callbacks, events = sockets
    hub.bind_view("main", "view-a")
    asyncio.run(callbacks[event]("foreign", data))
    assert hub.get_view_sids("view-a") == ("main",)
    assert not hub.has_slice_clients("view-a")
    error = {"message": "viewId not found", "viewId": "view-a"}
    assert events == [(name, error, "foreign") for name in errors]


@pytest.mark.parametrize("data", [
    {"viewId": "view-a", "requestId": "slice-a", "generation": 3},
    {"view_id": "view-a", "request_id": "slice-a", "generation": 3},
])
def test_slice_error_keeps_request_identity_for_schema_aliases(sockets, data):
    _, callbacks, events = sockets
    response = asyncio.run(callbacks["slice_request"]("foreign", data))
    error = {"message": "viewId not found", "viewId": "view-a", "requestId": "slice-a", "generation": 3}
    assert response == {"ok": False, **error}
    assert events == [("slice_error", error, "foreign")]


def test_missing_view_id_keeps_unscoped_error_and_ack(sockets):
    _, callbacks, events = sockets
    response = asyncio.run(callbacks["bind_view"]("main", {}))
    assert response == {"ok": False, "message": "viewId is required"}
    assert events == [("image_error", {"message": "viewId is required"}, "main")]


@pytest.mark.parametrize("value", ["view-a", "", None, {"id": "view-a"}])
def test_invalid_operation_only_echoes_a_string_id_to_the_caller(sockets, value):
    hub, callbacks, events = sockets
    response = asyncio.run(callbacks["image_operation"]("main", {"viewId": value}))
    assert response["ok"] is False
    error = {"message": response["message"]}
    if value == "view-a":
        error["viewId"] = value
    assert events == [("image_error", error, "main"), ("render_error", error, "main")]
    assert not hub.get_view_sids("view-a")


def test_queued_operation_and_rejected_crosshair_keep_the_initiating_view(sockets):
    hub, callbacks, events = sockets

    async def run():
        rejected = await callbacks["mpr_crosshair_state"]("main", {"viewId": "view-a", "opType": "scroll"})
        assert rejected["ok"] is False
        assert events == [("render_error", {"message": rejected["message"], "viewId": "view-a"}, "main")]
        events.clear()
        queued = handlers._QueuedMprOperation(
            payload=handlers.ViewOperationRequest(viewId="view-a", opType="pan"),
            server=hub._server, sid="main", workspace_id="owner",
        )
        # A view may disappear between validation and execution of the queued operation.
        handlers.view_registry._view_by_id.pop("view-a")
        await handlers._process_queued_mpr_operation(queued)
        error = {"message": "viewId not found", "viewId": "view-a"}
        assert events == [("image_error", error, "main"), ("render_error", error, "main")]

    asyncio.run(run())


@pytest.mark.parametrize("view_ids", [("view-a",), ("view-a", "view-b")])
def test_batch_schedule_failure_adds_an_id_only_for_one_view(sockets, monkeypatch, view_ids):
    hub, _, events = sockets

    async def fail(*args, **kwargs):
        raise RuntimeError("batch unavailable")

    async def run():
        monkeypatch.setattr(hub, "schedule_render_batch", fail)
        await handlers._schedule_render_batch_for_views(
            hub._server, "main", view_ids, image_format="webp", fast_preview=False,
        )

    asyncio.run(run())
    error = {"message": "batch unavailable"}
    if len(view_ids) == 1:
        error["viewId"] = "view-a"
    assert events == [("image_error", error, "main"), ("render_error", error, "main")]


@pytest.mark.parametrize("existing, flag, render", [
    ("main", True, False),
    ("other", True, True),
    (None, True, True),
    ("main", False, True),
    ("main", "true", True),
])
def test_first_frame_fallback_renders_only_for_a_missing_subscription(sockets, monkeypatch, existing, flag, render):
    hub, callbacks, events = sockets
    if existing:
        hub.bind_view(existing, "view-a")
    hub.bind_view("main", "view-b")
    calls = []

    async def record(view_id, *, image_format, target_sids):
        calls.append((view_id, target_sids))
        return True

    monkeypatch.setattr(hub, "emit_render_for_view", record)
    response = asyncio.run(callbacks["bind_view"]("main", {
        "viewId": "view-a", "sliceProtocol": "slice-v1", "renderIfUnbound": flag,
    }))
    assert response == {"ok": True}
    assert "main" in hub.get_view_sids("view-a") and hub.has_slice_clients("view-a")
    assert events == [("view_bound", {"viewId": "view-a"}, "main")]
    assert calls == ([("view-a", ("main",))] if render else [])


@pytest.mark.parametrize("binding_id", [1, 2**53 - 1])
def test_silent_binding_confirms_just_the_requested_sid_and_attempt(sockets, binding_id):
    hub, callbacks, events = sockets
    hub.bind_view("other", "view-a")
    response = asyncio.run(callbacks["bind_view"]("main", {
        "viewId": "view-a", "render": False, "bindingId": binding_id, "sliceProtocol": "slice-v1",
    }))
    assert response == {"ok": True}
    assert events == [("view_bound", {"viewId": "view-a", "bindingId": binding_id}, "main")]


@pytest.mark.parametrize("binding_id", [None, 0, -1, True, 2**53, "bad", {"viewId": "view-b"}])
def test_silent_binding_omits_unrecognized_correlation_fields(sockets, binding_id):
    _, callbacks, events = sockets
    response = asyncio.run(callbacks["bind_view"]("main", {
        "viewId": "view-a", "render": False, "bindingId": binding_id,
    }))
    assert response == {"ok": True}
    assert events == [("view_bound", {"viewId": "view-a"}, "main")]


@pytest.mark.parametrize("protocol", [None, "slice-v1"])
def test_socket_size_recovers_an_unbound_stack_with_just_one_requested_frame(sockets, monkeypatch, protocol):
    hub, callbacks, events = sockets
    requests = []

    async def record_render(view_id, *, image_format, target_sids):
        requests.append((view_id, image_format, target_sids, hub.has_slice_clients(view_id)))

    monkeypatch.setattr(hub, "emit_render_for_view", record_render)
    data = {"viewId": "view-a", "opType": "setSize", "size": {"width": 256, "height": 256}}
    if protocol:
        data["sliceProtocol"] = protocol
    asyncio.run(callbacks["set_view_size"]("main", data))
    assert requests == [("view-a", "webp", ("main",), bool(protocol))]
    assert [name for name, *_ in events] == ["view_ack"]
    assert hub.get_view_sids("view-a") == ("main",)
    hub.unbind_sid("main")
    assert not hub.has_slice_clients("view-a")


def test_shared_resize_ack_only_applies_to_an_opening_numeric_rebind(sockets, monkeypatch):
    hub, callbacks, events = sockets
    size = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 128, "height": 128})
    renders = []

    async def record(view_id, *, image_format, target_sids):
        renders.append((view_id, target_sids))

    monkeypatch.setattr(hub, "emit_render_for_view", record)

    async def run():
        bind = callbacks["bind_view"]
        hub.reserve_initial_resize(size)
        numeric = {"viewId": "view-a", "sliceProtocol": "slice-v1"}
        assert await bind("main", {**numeric, "render": False, "bindingId": 9}) == {"ok": True}
        assert await bind("main", {**numeric, "renderIfUnbound": True}) == {"ok": True}
        assert await bind("other", {"viewId": "view-a"}) == {"ok": True}
        assert await bind("main", {**numeric, "viewId": "view-b"}) == {"ok": True}
        assert await bind("main", numeric) == {"ok": True, "sharedInitialResize": True}
        assert renders == [("view-a", ("other",)), ("view-b", ("main",))]
        assert events[0] == ("view_bound", {"viewId": "view-a", "bindingId": 9}, "main")
        assert events[-1] == ("view_bound", {"viewId": "view-a"}, "main")

    asyncio.run(run())


def test_initial_resize_reservation_does_not_outlive_failure_or_close(sockets, monkeypatch):
    hub, _, _ = sockets
    view = handlers.view_registry.get("view-a", workspace_id="owner")
    view.width = view.height = None
    size = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 128, "height": 128})

    def fail_resize(payload, *, workspace_id):
        assert hub.has_initial_resize(payload.view_id)
        assert not hub.has_initial_resize("view-b")
        raise RuntimeError("cannot resize")

    monkeypatch.setattr(view_routes.viewer_service, "set_view_size", fail_resize)
    with pytest.raises(RuntimeError, match="cannot resize"):
        view_routes.set_view_size(size, BackgroundTasks(), "owner")
    assert not hub.has_initial_resize("view-a")

    replacement = size.model_copy()
    hub.reserve_initial_resize(size)
    hub.reserve_initial_resize(replacement)
    hub.release_initial_resize(size)
    assert hub.has_initial_resize("view-a")
    hub.unbind_view("view-a")
    assert not hub.has_initial_resize("view-a")


def test_http_worker_replacing_a_reservation_during_release_keeps_its_claim(sockets, monkeypatch):
    hub, _, _ = sockets
    first = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 128, "height": 128})
    second = first.model_copy()
    hub.reserve_initial_resize(first)
    reached_write = Event()
    lock = getattr(hub, "_initial_resize_lock", Lock())

    # Pause release just after reading its owner. Let the HTTP worker either
    # finish an unprotected replacement or reach the same critical section.
    class ObservedLock:
        def __enter__(self):
            if lock.locked():
                reached_write.set()
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    def replace():
        hub.reserve_initial_resize(second)
        reached_write.set()

    read = hub._initial_resizes.get
    with ThreadPoolExecutor(max_workers=1) as pool:
        def interleaved_read(key):
            owner = read(key)
            pool.submit(replace)
            assert reached_write.wait(3)
            return owner

        monkeypatch.setattr(hub, "_initial_resize_lock", ObservedLock(), raising=False)
        monkeypatch.setattr(hub._initial_resizes, "get", interleaved_read)
        hub.release_initial_resize(first)
    assert read("view-a") is second


def test_abandoned_http_task_does_not_block_future_reconnects(sockets):
    hub, _, _ = sockets
    view = handlers.view_registry.get("view-a", workspace_id="owner")
    view.width = view.height = None

    def abandon_response():
        size = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 128, "height": 128})
        tasks = BackgroundTasks()
        view_routes.set_view_size(size, tasks, "owner")
        assert hub.has_initial_resize("view-a")
        # The response was cancelled before Starlette started its background work.

    abandon_response()
    assert not hub.has_initial_resize("view-a")


def prepare_fresh_view(tmp_path, kind):
    value = -345 if kind == "Stack" else 5000
    volume = np.full((5, 6, 8), value, dtype=np.int16)
    writer = write_ct_series if kind == "Stack" else write_pet_bqml_series
    writer(tmp_path, volume)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), workspace_id="owner")
    view = handlers.view_registry.get("view-a", workspace_id="owner")
    view.series_id = loaded.series_list[0].series_id
    view.view_type = kind
    view.width = view.height = None
    view.is_initialized = False
    return volume


@pytest.mark.parametrize("kind", ["Stack", "PET"])
@pytest.mark.parametrize("requested", ["png", "jpeg", "webp"])
def test_http_resize_preserves_requested_encoding_and_numeric_pixels(sockets, tmp_path, kind, requested):
    from io import BytesIO
    from PIL import Image

    _, callbacks, events = sockets
    volume = prepare_fresh_view(tmp_path, kind)

    async def run():
        view = {"viewId": "view-a", "render": False}
        await callbacks["bind_view"]("main", {**view, "imageFormat": requested})
        await callbacks["bind_view"]("other", {**view, "sliceProtocol": "slice-v1"})
        for width, encoding in ((128, requested), (160, "png" if requested == "webp" else "webp")):
            events.clear()
            tasks = BackgroundTasks()
            payload = ViewSetSizeRequest(
                viewId="view-a", opType="setSize", imageFormat=encoding, size={"width": width, "height": 96},
            )
            view_routes.set_view_size(payload, tasks, "owner")
            await tasks()
            still, = [data for event, data, sid in events if event == "image_update" and sid == "main"]
            header, raw = still
            with Image.open(BytesIO(raw)) as image:
                image.load()
                assert image.format == encoding.upper()
                assert image.size == (width, 96)
            assert header["imageFormat"] == encoding
            numeric, = [data for event, data, sid in events if event == "slice_result" and sid == "other"]
            np.testing.assert_array_equal(np.frombuffer(numeric[1], dtype="<f4").reshape(6, 8), volume[0])

    try:
        asyncio.run(run())
    finally:
        series_registry.clear(workspace_id="owner")


def test_server_advertises_conditional_first_frame_for_this_connection(sockets):
    _, callbacks, events = sockets
    asyncio.run(callbacks["connect"]("new", {}, {"workspaceId": "owner"}))
    (name, details, sid), = events
    assert name == "connected" and sid == details["sid"] == "new"
    assert details["workspaceId"] == "owner"
    assert {"slice-v1", "conditional-first-frame-v1", "first-frame-sync-v1", "first-frame-sync-v2"} <= set(details["capabilities"])


def test_generation_is_local_to_one_live_workspace_across_reconnections(sockets, monkeypatch):
    _, callbacks, events = sockets
    service = WorkspaceActivityService()
    monkeypatch.setattr(handlers, "workspace_activity_service", service)
    now = [0.0]
    monkeypatch.setattr("app.services.workspace_activity.monotonic", lambda: now[0])

    async def connect(sid, workspace="lease-check"):
        await callbacks["connect"](sid, {}, {"workspaceId": workspace, "workspaceLifetime": "session"})
        event, details, recipient = events.pop()
        assert (event, recipient, details["workspaceId"]) == ("connected", sid, workspace)
        generation = details["workspaceGeneration"]
        assert re.fullmatch("[0-9a-f]{32}", generation)
        return generation

    async def run():
        first = await connect("s1")
        assert await connect("s2") == first
        assert await connect("s3", "other-lease-check") != first
        await callbacks["disconnect"]("s1")
        now[0] += 1801
        assert service.collect_idle(1800) == 0  # s2 still owns it
        await callbacks["disconnect"]("s2")
        now[0] += 1799
        assert service.collect_idle(1800) == 0
        assert await connect("short") == first
        await callbacks["disconnect"]("short")
        now[0] += 1801
        assert service.collect_idle(1800) == 1
        reopened = await connect("new")
        assert reopened != first
        await callbacks["disconnect"]("new")
        service.release("lease-check")
        released = await connect("released")
        assert released not in (first, reopened)
        await callbacks["disconnect"]("released")
        await callbacks["disconnect"]("s3")
        monkeypatch.setattr(handlers, "workspace_activity_service", WorkspaceActivityService())
        assert await connect("restart") not in (first, reopened, released)
        await callbacks["disconnect"]("restart")

    asyncio.run(run())


def test_missing_bind_identifies_only_requested_view_and_connection(sockets, monkeypatch):
    hub, callbacks, events = sockets
    service = WorkspaceActivityService()
    monkeypatch.setattr(handlers, "workspace_activity_service", service)

    async def run():
        await callbacks["connect"]("sender", {}, {"workspaceId": "owner"})
        generation = events.pop()[1]["workspaceGeneration"]
        await callbacks["bind_view"]("sender", {"viewId": "view-b", "render": False})
        events.clear()
        monkeypatch.delitem(handlers.view_registry._view_by_id, "view-a")
        for foreign in (False, True):
            if foreign:
                view = ViewRecord("view-a", "series", "Stack", workspace_id="elsewhere")
                monkeypatch.setitem(handlers.view_registry._view_by_id, "view-a", view)
            ack = await callbacks["bind_view"]("sender", {"viewId": "view-a", "workspaceGeneration": "ignored"})
            detail = {"message": "viewId not found", "viewId": "view-a", "code": "view-unavailable",
                      "workspaceGeneration": generation}
            assert events.pop() == ("render_error", detail, "sender")
            assert ack == {"ok": False, **detail}
            assert not events and not hub.get_view_sids("view-a")
            assert hub.get_view_sids("view-b") == ("sender",)
        await callbacks["disconnect"]("sender")
        await callbacks["connect"]("new", {}, {"workspaceId": "owner"})
        assert events.pop()[1]["workspaceGeneration"] == generation
        await callbacks["disconnect"]("new")

    asyncio.run(run())


def test_late_missing_bind_cannot_report_the_replacement_workspace(sockets, monkeypatch):
    hub, callbacks, events = sockets
    service = WorkspaceActivityService()
    monkeypatch.setattr(handlers, "workspace_activity_service", service)
    queued, resume = asyncio.Event(), asyncio.Event()
    emit = hub._server.emit

    async def delay(event, data, *, to):
        if event == "render_error":
            queued.set()
            await resume.wait()
        await emit(event, data, to=to)

    monkeypatch.setattr(hub._server, "emit", delay)

    async def run():
        auth = {"workspaceId": "previously-released", "workspaceLifetime": "session"}
        await callbacks["connect"]("old", {}, auth)
        old = events.pop()[1]["workspaceGeneration"]
        failed = asyncio.create_task(callbacks["bind_view"]("old", {"viewId": "removed"}))
        await asyncio.wait_for(queued.wait(), 2)
        await callbacks["disconnect"]("old")
        service.release(auth["workspaceId"])
        await callbacks["connect"]("replacement", {}, auth)
        new = events.pop()[1]["workspaceGeneration"]
        assert new != old
        next_view = ViewRecord("next", "series", "Stack", workspace_id=auth["workspaceId"])
        monkeypatch.setitem(handlers.view_registry._view_by_id, "next", next_view)
        await callbacks["bind_view"]("replacement", {"viewId": "next", "render": False})
        resume.set()
        ack = await failed
        assert ack["workspaceGeneration"] == old
        assert events[-1] == ("render_error", {
            "message": "viewId not found", "code": "view-unavailable",
            "viewId": "removed", "workspaceGeneration": old,
        }, "old")
        assert hub.get_view_sids("next") == ("replacement",)
        await callbacks["disconnect"]("replacement")

    asyncio.run(run())


def test_first_frame_sync_only_acknowledges_the_calling_socket(sockets, monkeypatch):
    hub, callbacks, events = sockets

    def unexpected(*_args, **_kwargs):
        pytest.fail("A first-frame sync must not touch views, subscriptions or renders")

    monkeypatch.setattr(handlers.view_registry, "get", unexpected)
    monkeypatch.setattr(hub, "bind_view", unexpected)
    monkeypatch.setattr(hub, "set_slice_transport", unexpected)
    monkeypatch.setattr(hub, "emit_render_for_view", unexpected)
    sync = callbacks["first_frame_sync"]
    assert asyncio.run(sync("main", {})) == {"ok": True}
    assert asyncio.run(sync("foreign", {"viewId": "view-a"})) == {"ok": True}
    assert events == []


@pytest.mark.parametrize("transport", [{"sliceProtocol": "slice-v1"}, {"shareInitialResize": True}])
def test_first_frame_sync_waits_for_only_one_matching_independent_render(sockets, monkeypatch, transport):
    hub, callbacks, events = sockets
    sync, bind = callbacks["first_frame_sync"], callbacks["bind_view"]
    key = {"viewId": "view-a", "firstFrameAttemptId": 7}
    entered, release = asyncio.Event(), asyncio.Event()

    async def render(view_id, **kwargs):
        assert view_id == "view-a" and kwargs["target_sids"] == ("main",)
        entered.set()
        await release.wait()

    monkeypatch.setattr(hub, "emit_render_for_view", render)

    async def run():
        opening = asyncio.create_task(bind("main", {**key, **transport}))
        await asyncio.wait_for(entered.wait(), 1)
        assert events == [("view_bound", {"viewId": "view-a"}, "main")]
        for sid, data in [
            ("other", key), ("foreign", key), ("main", None), ("main", {}), ("main", []),
            ("main", {**key, "viewId": "view-b"}), ("main", {**key, "viewId": []}),
            *(("main", {**key, "firstFrameAttemptId": val}) for val in (None, 8, 7.0, "7", {}, [])),
        ]:
            assert await asyncio.wait_for(sync(sid, data), 1) == {"ok": True}
        waiting = asyncio.create_task(sync("main", key))
        await asyncio.sleep(0)
        assert not waiting.done()
        # A repeated check cannot allocate another waiter on the same render.
        assert await asyncio.wait_for(sync("main", key), 1) == {"ok": True}
        assert not waiting.done()
        release.set()
        assert await opening == {"ok": True}
        assert await asyncio.wait_for(waiting, 1) == {"ok": True}
        assert await sync("main", key) == {"ok": True}
        assert len(events) == 1

    asyncio.run(run())


@pytest.mark.parametrize("end", ["render-failed", "render-cancelled", "sync-cancelled", "disconnect", "timeout"])
def test_first_frame_sync_releases_its_wait_without_cancelling_the_render(sockets, monkeypatch, end):
    hub, callbacks, _ = sockets
    if end == "timeout":
        monkeypatch.setattr(handlers, "_FIRST_FRAME_SYNC_SECONDS", 0.05, raising=False)
    key = {"viewId": "view-a", "firstFrameAttemptId": 42}
    entered, release = asyncio.Event(), asyncio.Event()

    async def render(*args, **kwargs):
        entered.set()
        await release.wait()
        if end == "render-failed":
            raise RuntimeError("failed")

    monkeypatch.setattr(hub, "emit_render_for_view", render)

    async def run():
        opening = asyncio.create_task(callbacks["bind_view"]("main", {**key, "shareInitialResize": True}))
        await asyncio.wait_for(entered.wait(), 1)
        waiting = asyncio.create_task(callbacks["first_frame_sync"]("main", key))
        await asyncio.sleep(0)
        assert not waiting.done()
        if end == "render-failed":
            release.set()
            assert (await opening)["ok"] is False
        elif end == "render-cancelled":
            opening.cancel()
            with pytest.raises(asyncio.CancelledError):
                await opening
        elif end == "disconnect":
            await callbacks["disconnect"]("main")
        if end == "sync-cancelled":
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        else:
            assert await asyncio.wait_for(waiting, 1) == {"ok": True}
        if not end.startswith("render-"):
            assert not opening.done()
            release.set()
            assert await opening == {"ok": True}
        assert await callbacks["first_frame_sync"]("main", key) == {"ok": True}

    asyncio.run(run())


def test_first_frame_sync_old_completion_cannot_release_the_replacement(sockets, monkeypatch):
    hub, callbacks, _ = sockets
    sync, bind = callbacks["first_frame_sync"], callbacks["bind_view"]
    first = {"viewId": "view-a", "firstFrameAttemptId": 1}
    second = {"viewId": "view-a", "firstFrameAttemptId": 2}
    releases = [asyncio.Event(), asyncio.Event()]

    async def render(*args, **kwargs):
        await releases.pop(0).wait()

    monkeypatch.setattr(hub, "emit_render_for_view", render)

    async def run():
        release_old, release_new = releases
        old = asyncio.create_task(bind("main", {**first, "shareInitialResize": True}))
        before = asyncio.create_task(sync("main", first))
        await asyncio.sleep(0)
        assert not before.done()
        new = asyncio.create_task(bind("main", {**second, "sliceProtocol": "slice-v1"}))
        after = asyncio.create_task(sync("main", second))
        assert await asyncio.wait_for(before, 1) == {"ok": True}
        release_old.set()
        await old
        await asyncio.sleep(0)
        assert not after.done()
        release_new.set()
        await new
        assert await asyncio.wait_for(after, 1) == {"ok": True}

    asyncio.run(run())


def test_first_frame_sync_ignores_unrelated_panes_and_closed_views(sockets, monkeypatch):
    hub, callbacks, _ = sockets
    sync, bind = callbacks["first_frame_sync"], callbacks["bind_view"]
    releases = {view: asyncio.Event() for view in ("view-a", "view-b")}

    async def render(view_id, **kwargs):
        await releases[view_id].wait()

    monkeypatch.setattr(hub, "emit_render_for_view", render)

    async def run():
        # The connection and the attempt number alone cannot identify a pane.
        first, second = ({"viewId": view, "firstFrameAttemptId": 1} for view in releases)
        a = asyncio.create_task(bind("main", {**first, "shareInitialResize": True}))
        b = asyncio.create_task(bind("main", {**second, "shareInitialResize": True}))
        check_a = asyncio.create_task(sync("main", first))
        check_b = asyncio.create_task(sync("main", second))
        await asyncio.sleep(0)
        assert not check_a.done() and not check_b.done()
        releases["view-b"].set()
        await b
        assert await asyncio.wait_for(check_b, 1) == {"ok": True}
        assert not check_a.done()
        releases["view-a"].set()
        await a
        assert await asyncio.wait_for(check_a, 1) == {"ok": True}

        releases["view-a"].clear()
        closing = asyncio.create_task(bind("main", {**first, "shareInitialResize": True}))
        await asyncio.sleep(0)
        hub.close_view("view-a")
        assert await asyncio.wait_for(sync("main", first), 1) == {"ok": True}
        releases["view-a"].set()
        await closing

    asyncio.run(run())


@pytest.mark.parametrize("attempt", [None, True, 1.0, "1", 0, -1, 2**53, [], {}])
def test_first_frame_sync_ignores_invalid_attempt_ids(sockets, monkeypatch, attempt):
    hub, callbacks, _ = sockets
    key = {"viewId": "view-a", "firstFrameAttemptId": attempt}
    release = asyncio.Event()

    async def render(*args, **kwargs):
        await release.wait()

    monkeypatch.setattr(hub, "emit_render_for_view", render)

    async def run():
        opening = asyncio.create_task(callbacks["bind_view"]("main", {**key, "sliceProtocol": "slice-v1"}))
        await asyncio.sleep(0)
        assert not opening.done()
        assert await asyncio.wait_for(callbacks["first_frame_sync"]("main", key), 1) == {"ok": True}
        release.set()
        assert await opening == {"ok": True}

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["Stack", "PET"])
@pytest.mark.parametrize("numeric", [True, False])
@pytest.mark.parametrize("when", ["before-http", "before-task", "after-task", "after-empty-task"])
def test_first_frame_covers_the_actual_resize_recipients(sockets, tmp_path, kind, numeric, when):
    hub, callbacks, events = sockets
    volume = prepare_fresh_view(tmp_path, kind)
    bind = callbacks["bind_view"]
    pane = {"viewId": "view-a", **({"sliceProtocol": "slice-v1"} if numeric else {})}
    conditional = {**pane, "renderIfUnbound": True}
    size = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 128, "height": 128})
    image = "slice_result" if numeric else "image_update"

    async def silent():
        for _ in range(2):
            await bind("main", {**pane, "render": False, "bindingId": 1})

    def images():
        return [sid for event, _, sid in events if event in {"slice_result", "image_update"}]

    async def run():
        tasks = BackgroundTasks()
        if when != "after-empty-task":
            await bind("other", {**pane, "render": False})
        if when == "before-http":
            await silent()
        view_routes.set_view_size(size, tasks, "owner")
        if when == "before-task":
            # The socket wins the race against Starlette's background task.
            await bind("main", conditional)
        await tasks()
        if when.startswith("after"):
            # A queued uplink can drain silent binds after the HTTP render.
            assert "main" not in images()
            await silent()
        await bind("main", conditional)
        await bind("main", conditional)
        assert images().count("main") == 1
        assert images().count("other") == int(when != "after-empty-task")
        frame, = [data for event, data, sid in events if sid == "main" and event == image]
        if numeric:
            np.testing.assert_array_equal(np.frombuffer(frame[1], dtype="<f4").reshape(6, 8), volume[0])
        else:
            assert frame[0]["viewId"] == "view-a" and frame[1]
        # Explicit recovery and the next connection never inherit coverage.
        events.clear()
        await bind("main", pane)
        assert images() == ["main"]
        hub.unbind_sid("main")
        hub.bind_sid_workspace("main", "owner")
        events.clear()
        await silent()
        await bind("main", conditional)
        assert images() == ["main"]
        hub.unbind_view("view-a")
        assert not hub.get_view_sids("view-a")

    try:
        asyncio.run(run())
    finally:
        series_registry.clear(workspace_id="owner")


@pytest.mark.parametrize("numeric", [True, False])
@pytest.mark.parametrize("first", ["socket-size", "conditional", "explicit"])
@pytest.mark.parametrize("cancelled", [False, True])
def test_conditional_bind_during_socket_first_frame(sockets, tmp_path, monkeypatch, numeric, first, cancelled):
    hub, callbacks, events = sockets
    prepare_fresh_view(tmp_path, "Stack")
    bind = callbacks["bind_view"]
    pane = {"viewId": "view-a", **({"sliceProtocol": "slice-v1"} if numeric else {})}
    conditional = {**pane, "renderIfUnbound": True}
    size = {"opType": "setSize", "size": {"width": 128, "height": 128}}
    image = "slice_result" if numeric else "image_update"

    async def run():
        tasks = BackgroundTasks()
        view_routes.set_view_size(ViewSetSizeRequest(viewId="view-a", **size), tasks, "owner")
        await tasks()  # Empty HTTP render. A blocked socket uplink now drains in order.
        await bind("main", {**pane, "render": False})
        reached, resume = asyncio.Event(), asyncio.Event()
        emit = hub._server.emit

        async def pause(event, data, *, to):
            if not reached.is_set() and event in {"view_ack", "view_bound"}:
                reached.set()
                await resume.wait()
            await emit(event, data, to=to)

        monkeypatch.setattr(hub._server, "emit", pause)
        if first == "socket-size":
            opening = callbacks["set_view_size"]("main", {**pane, **size})
        else:
            opening = bind("main", conditional if first == "conditional" else pane)
        pending = asyncio.create_task(opening)
        await asyncio.wait_for(reached.wait(), 3)
        if cancelled:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        await bind("main", conditional)
        # Another subscriber must remain eligible, including during a pending resize.
        await bind("other", conditional)
        resume.set()
        if not cancelled:
            await pending
        await bind("main", conditional)
        received = [(event, sid) for event, _, sid in events if event in {"slice_result", "image_update"}]
        assert sorted(received) == [(image, "main"), (image, "other")]

    try:
        asyncio.run(run())
    finally:
        series_registry.clear(workspace_id="owner")


def test_conditional_bind_while_http_render_is_entering_the_queue(sockets, tmp_path, monkeypatch):
    hub, callbacks, events = sockets
    prepare_fresh_view(tmp_path, "Stack")
    bind = callbacks["bind_view"]
    pane = {"viewId": "view-a", "sliceProtocol": "slice-v1"}
    conditional = {**pane, "renderIfUnbound": True}
    size = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 128, "height": 128})

    async def run():
        tasks = BackgroundTasks()
        await bind("main", {**pane, "render": False})
        view_routes.set_view_size(size, tasks, "owner")
        original = hub._drain_render_requests
        entered = False

        async def during_queue(*args, **kwargs):
            nonlocal entered
            if not entered:
                entered = True
                await bind("main", conditional)
                await bind("other", conditional)
            return await original(*args, **kwargs)

        monkeypatch.setattr(hub, "_drain_render_requests", during_queue)
        await tasks()
        assert entered
        assert sorted(sid for event, _, sid in events if event == "slice_result") == ["main", "other"]

    try:
        asyncio.run(run())
    finally:
        series_registry.clear(workspace_id="owner")


@pytest.mark.parametrize("event", ["set_view_size", "bind_view"])
def test_disconnected_first_frame_owner_is_not_rebound_after_ack(sockets, tmp_path, monkeypatch, event):
    hub, callbacks, events = sockets
    prepare_fresh_view(tmp_path, "Stack")
    size = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 128, "height": 128})
    emit = hub._server.emit

    async def disconnect_on_ack(name, data, *, to):
        await emit(name, data, to=to)
        if name in {"view_ack", "view_bound"}:
            await callbacks["disconnect"](to)

    async def run():
        tasks = BackgroundTasks()
        view_routes.set_view_size(size, tasks, "owner")
        await tasks()
        monkeypatch.setattr(hub._server, "emit", disconnect_on_ack)
        payload = size.model_dump(by_alias=True) if event == "set_view_size" else {"viewId": "view-a"}
        await callbacks[event]("main", {**payload, "sliceProtocol": "slice-v1"})
        assert [name for name, *_ in events] == ["view_ack" if event == "set_view_size" else "view_bound"]
        assert not hub.get_view_sids("view-a") and not hub.has_slice_clients("view-a")

    try:
        asyncio.run(run())
    finally:
        series_registry.clear(workspace_id="owner")


@pytest.mark.parametrize("numeric", [True, False])
@pytest.mark.parametrize("action", ["disconnect", "switch", "switch-back"])
@pytest.mark.parametrize("where", ["queued", "sampling", "waiting-to-send", "sent"])
def test_first_frame_stays_with_live_subscribers_and_format(sockets, tmp_path, monkeypatch, numeric, action, where):
    hub, callbacks, events = sockets
    prepare_fresh_view(tmp_path, "Stack")
    bind = callbacks["bind_view"]
    remote = {"viewId": "view-a"}
    local = {**remote, "sliceProtocol": "slice-v1"}
    before, after = (local, remote) if numeric else (remote, local)
    size = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 128, "height": 128})
    first, changed = ("slice_result", "image_update") if numeric else ("image_update", "slice_result")

    async def change():
        if action == "disconnect":
            await callbacks["disconnect"]("main")
        else:
            await bind("main", {**after, "renderIfUnbound": True})
            if action == "switch-back":
                await bind("main", {**before, "renderIfUnbound": True})
        await bind("other", {**local, "renderIfUnbound": True})

    async def run():
        tasks = BackgroundTasks()
        await bind("main", {**before, "render": False})
        view_routes.set_view_size(size, tasks, "owner")
        if where == "sent":
            await tasks()
            await change()
        elif where == "waiting-to-send":
            # Another view on the same connection owns the binary sender.
            # Change the binding after sampling, while the frame waits for it.
            waiting = asyncio.Event()

            class SenderLock(asyncio.Lock):
                async def acquire(self):
                    if self.locked():
                        waiting.set()
                    return await super().acquire()

            lock = hub._binary_emit_locks["main"] = SenderLock()
            async with lock:
                opening = asyncio.create_task(tasks())
                await asyncio.wait_for(waiting.wait(), 3)
                await change()
            await opening
        else:
            # Run the other callback at a precise yield, without wall-clock sleeps.
            parent, method = (hub, "_drain_render_requests") if where == "queued" else (asyncio, "to_thread")
            original = getattr(parent, method)
            entered = False

            async def interrupt(*args, **kwargs):
                nonlocal entered
                if not entered:
                    entered = True
                    await change()
                return await original(*args, **kwargs)

            monkeypatch.setattr(parent, method, interrupt)
            await tasks()
            assert entered
        if action == "disconnect":
            assert "main" not in hub._binary_emit_locks
        else:
            current = before if action == "switch-back" else after
            await bind("main", {**current, "renderIfUnbound": True})
        images = [(name, sid) for name, _, sid in events if name in {"slice_result", "image_update"}]
        assert [event for event, sid in images if sid == "other"] == ["slice_result"]
        expected = [first] if where == "sent" else []
        if action == "switch":
            expected.append(changed)
        elif action == "switch-back":
            # A completed send stands. Before that, only the final format is due.
            expected = [first, changed, first] if where == "sent" else [first]
        assert [event for event, sid in images if sid == "main"] == expected

    try:
        asyncio.run(run())
    finally:
        series_registry.clear(workspace_id="owner")


@pytest.mark.parametrize("kind", ["Stack", "PET"])
@pytest.mark.parametrize("sized", [False, True])
def test_remote_reconnect_can_share_the_opening_resize(sockets, tmp_path, monkeypatch, kind, sized):
    hub, callbacks, events = sockets
    prepare_fresh_view(tmp_path, kind)
    bind = callbacks["bind_view"]
    pane = {"viewId": "view-a", "shareInitialResize": True}
    size = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 128, "height": 128})
    tasks = BackgroundTasks()
    emit = hub._server.emit

    async def resize_on_notification(event, data, *, to):
        await emit(event, data, to=to)
        if event == "view_bound":
            view_routes.set_view_size(size, tasks, "owner")
            await tasks()

    async def run():
        if sized:
            view_routes.set_view_size(size, tasks, "owner")
        else:
            monkeypatch.setattr(hub._server, "emit", resize_on_notification)
        response = await bind("other", pane)
        monkeypatch.setattr(hub._server, "emit", emit)
        if sized:
            await tasks()
        assert response == ({"ok": True, "sharedInitialResize": True} if sized else {"ok": True})
        assert [sid for name, _, sid in events if name == "image_update"] == ["other"]
        events.clear()
        assert await bind("other", pane) == {"ok": True}
        assert [sid for name, _, sid in events if name == "image_update"] == ["other"]

    try:
        asyncio.run(run())
    finally:
        series_registry.clear(workspace_id="owner")


@pytest.mark.parametrize("kind", ["Stack", "PET"])
@pytest.mark.parametrize("order", ["after-size", "during-reservation-check", "during-bound-notification"])
def test_first_http_resize_and_reconnect_share_one_numeric_frame(sockets, tmp_path, monkeypatch, kind, order):
    hub, callbacks, events = sockets
    volume = prepare_fresh_view(tmp_path, kind)
    numeric = {"viewId": "view-a", "sliceProtocol": "slice-v1"}
    size = ViewSetSizeRequest(viewId="view-a", opType="setSize", size={"width": 128, "height": 128})
    tasks = BackgroundTasks()
    emit = hub._server.emit

    async def resize_during_bound(event, data, *, to):
        await emit(event, data, to=to)
        if event == "view_bound":
            view_routes.set_view_size(size, tasks, "owner")
            await tasks()

    async def run():
        await callbacks["bind_view"]("main", {**numeric, "render": False})
        if order == "after-size":
            # Width and height are set but the HTTP response's background
            # callback hasn't run yet. Only the new connection can draw.
            view_routes.set_view_size(size, tasks, "owner")
        elif order == "during-reservation-check":
            # The HTTP worker can reserve and fill the dimensions between
            # two synchronous reads, even before the socket's first await.
            check = hub.has_initial_resize

            def resize_after_check(view_id):
                pending = check(view_id)
                monkeypatch.setattr(hub, "has_initial_resize", check)
                view_routes.set_view_size(size, tasks, "owner")
                return pending

            monkeypatch.setattr(hub, "has_initial_resize", resize_after_check)
        else:
            # The reconnect reached the server first. A full resize can
            # complete while the socket yields to send view_bound.
            monkeypatch.setattr(hub._server, "emit", resize_during_bound)
        await callbacks["disconnect"]("main")
        events.clear()
        result = await callbacks["bind_view"]("other", numeric)
        assert result == ({"ok": True, "sharedInitialResize": True} if order == "after-size" else {"ok": True})
        monkeypatch.setattr(hub._server, "emit", emit)
        if order != "during-bound-notification":
            await tasks()
        assert [(event, sid) for event, _, sid in events] == [
            ("view_bound", "other"), ("slice_result", "other"),
        ]
        header, pixels = events[-1][1]
        assert header["viewId"] == "view-a" and header["metadata"]["viewType"] == kind
        np.testing.assert_array_equal(np.frombuffer(pixels, dtype="<f4").reshape(6, 8), volume[0])
        events.clear()
        # A genuine lost-frame retry after the HTTP task still renders.
        assert await callbacks["bind_view"]("other", numeric) == {"ok": True}
        assert [(event, sid) for event, _, sid in events] == [
            ("view_bound", "other"), ("slice_result", "other"),
        ]

    try:
        asyncio.run(run())
    finally:
        series_registry.clear(workspace_id="owner")


@pytest.mark.parametrize(("kind", "initial_operation"), [
    ("Stack", "pseudocolor"), ("PET", "pseudocolor"), ("PET", "petConfig"),
    ("Stack", "setSize"), ("PET", "setSize"),
])
def test_numeric_first_frame_after_lost_silent_bind(sockets, tmp_path, kind, initial_operation):
    hub, callbacks, events = sockets
    volume = prepare_fresh_view(tmp_path, kind)
    preset = "rainbow"
    numeric = {"viewId": "view-a", "sliceProtocol": "slice-v1"}
    size = {"opType": "setSize", "size": {"width": 128, "height": 128}}

    async def run():
        # Only the legacy subscriber's silent bind reached the server.
        await callbacks["bind_view"]("other", {"viewId": "view-a", "render": False})
        events.clear()
        if initial_operation != "setSize":
            config = {**numeric, "opType": initial_operation, "pseudocolorPreset": preset}
            if initial_operation == "petConfig":
                config.update(petUnit="SUVbw", petWindowMin=0, petWindowMax=4, petControlWindowMax=8)
            result = await callbacks["view_operation"]("main", config)
            assert result == {"ok": True}
            assert events == []
            tasks = BackgroundTasks()
            view_routes.set_view_size(ViewSetSizeRequest(viewId="view-a", **size), tasks, "owner")
            await tasks()
            assert any(sid == "main" and name in {"slice_result", "image_update"} for name, _, sid in events)
            await callbacks["bind_view"]("main", {**numeric, "renderIfUnbound": True})
            assert [name for name, _, sid in events if sid == "other" and name != "view_progress"] == ["image_update"]
        else:
            await callbacks["set_view_size"]("main", {**numeric, **size})
            assert all(sid == "main" for _, _, sid in events)

        frames = [
            (name, data) for name, data, sid in events
            if sid == "main" and name not in {"view_bound", "view_ack", "view_progress"}
        ]
        assert [name for name, _ in frames] == ["slice_result"]
        header, pixels = frames[0][1]
        assert header["viewId"] == "view-a" and header["protocol"] == "slice-v1"
        if initial_operation != "setSize":
            assert header["metadata"]["color"]["pseudocolorPreset"] == preset
        if initial_operation == "petConfig":
            assert header["metadata"]["petInfo"]["petUnit"] == "SUVbw"
        np.testing.assert_array_equal(np.frombuffer(pixels, dtype="<f4").reshape(6, 8), volume[0])
        assert not hub.has_slice_clients("view-b")

        await callbacks["disconnect"]("main")
        assert not hub.has_slice_clients("view-a")
        assert hub.get_view_sids("view-a") == ("other",)
        hub.bind_sid_workspace("reconnected", "owner")
        events.clear()
        await callbacks["bind_view"]("reconnected", {"viewId": "view-a"})
        assert [(name, sid) for name, _, sid in events if name != "view_progress"] == [
            ("view_bound", "reconnected"), ("image_update", "reconnected"),
        ]

    try:
        asyncio.run(run())
    finally:
        series_registry.clear(workspace_id="owner")


@pytest.mark.parametrize("already_numeric", [False, True])
@pytest.mark.parametrize(("kind", "operation", "protocol"), [
    ("Stack", "pseudocolor", None), ("PET", "petConfig", "slice-v2"),
    ("Stack", "petConfig", "slice-v1"), ("AX", "pseudocolor", "slice-v1"),
    ("3D", "pseudocolor", "slice-v1"), ("PET", "scroll", "slice-v1"),
    ("PET", "setSize", None), ("Stack", "setSize", "slice-v2"),
    ("AX", "setSize", "slice-v1"),
])
def test_unrelated_messages_preserve_the_existing_transport(
    sockets, monkeypatch, already_numeric, kind, operation, protocol,
):
    hub, callbacks, events = sockets
    view = handlers.view_registry.get("view-a", workspace_id="owner")
    view.view_type = kind
    monkeypatch.setattr(handlers.viewer_service, "handle_view_operation", lambda *a, **k: OperationRenderOutcome())

    async def skip_render(*args, **kwargs):
        return True

    monkeypatch.setattr(hub, "emit_render_for_view", skip_render)

    async def run():
        binding = {"viewId": "view-a", "render": False}
        if already_numeric:
            binding["sliceProtocol"] = "slice-v1"
        await callbacks["bind_view"]("main", binding)
        before = hub.has_slice_clients("view-a")
        assert before == (already_numeric and kind != "3D")
        data = {"viewId": "view-a", "opType": operation}
        if protocol:
            data["sliceProtocol"] = protocol
        if operation == "setSize":
            data["size"] = {"width": 256, "height": 256}
            await callbacks["set_view_size"]("main", data)
            assert events[-1][0] == "view_ack"
        else:
            data["pseudocolorPreset"] = "rainbow"
            assert await callbacks["view_operation"]("main", data) == {"ok": True}
        assert hub.has_slice_clients("view-a") == before

    asyncio.run(run())


@pytest.mark.parametrize("event", ["set_view_size", "bind_view"])
def test_late_socket_setup_cannot_reopen_a_closed_numeric_subscription(sockets, event):
    hub, callbacks, _ = sockets

    async def run():
        # The hub releases subscriptions before the registry drops the record.
        hub.close_view("view-a")
        data = {"viewId": "view-a", "sliceProtocol": "slice-v1"}
        if event == "set_view_size":
            data.update(opType="setSize", size={"width": 256, "height": 256})
        await callbacks[event]("main", data)
        assert not hub.get_view_sids("view-a")
        assert not hub.has_slice_clients("view-a")

    asyncio.run(run())
