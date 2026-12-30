"""A 3D command may follow a drag without a separate pointer-down packet."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.services.viewer_operation_handlers import OperationRenderOutcome
from app.sockets import handlers
from app.sockets.runtime import RenderRequest, ViewSocketHub


@pytest.fixture
def volume(monkeypatch):
    hub = ViewSocketHub()
    hub.bind_sid_workspace("sid", "owner")
    hub.bind_sid_workspace("wrong", "other")
    calls = []
    events = []

    def resolve(view_id, workspace_id=None):
        if workspace_id not in (None, "owner"):
            raise HTTPException(404, "View not found")
        return SimpleNamespace(
            view_id=view_id, view_type="3D", view_group=None, series_id="series", workspace_id="owner",
            surface_source_range=None,
        )

    async def apply(payload, workspace_id, view_type):
        calls.append((payload.op_type, payload.action_type, payload.interaction_id))
        return OperationRenderOutcome()

    async def emit(event, data, to=None):
        events.append((event, data, to))

    server = SimpleNamespace(emit=emit)
    hub.attach_server(server)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)
    monkeypatch.setattr(handlers.view_registry, "get", resolve)
    series = SimpleNamespace(modality="CT", instances=[SimpleNamespace(ct_hu_supported=True) for _ in range(3)])
    monkeypatch.setattr("app.services.viewer.operations.compat.series_registry.get", lambda *args, **kwargs: series)
    monkeypatch.setattr(handlers, "_handle_view_operation_for_socket", apply)

    async def send(token, action=None, op="rotate3d", sid="sid", **extra):
        return await handlers._handle_operation(
            server, sid, dict(viewId="v", opType=op, actionType=action, interactionId=token, **extra),
        )

    def stale(token):
        return hub._is_stale_interaction_request("v", RenderRequest(interaction_id=token))

    return SimpleNamespace(hub=hub, send=send, stale=stale, calls=calls, events=events, apply=apply, series=series)


def test_refused_hu_filter_does_not_retire_an_outstanding_frame(volume):
    async def run():
        assert await volume.send("face", subOpType="orientation:A") == {"ok": True}
        volume.series.instances[-1].ct_hu_supported = None
        reply = await volume.send(
            "remove", op="volumeRenderOptions", volumeRenderOptions={"removeBed": True, "supportsRemoveBed": True},
        )
        assert reply["ok"] is False and reply["code"] == "bed-removal-requires-hu-ct"
        assert not volume.stale("face") and not volume.events
        assert await volume.send("off", op="volumeRenderOptions", removeBed=False) == {"ok": True}
        assert volume.stale("face")
        assert await volume.send("next", subOpType="orientation:P") == {"ok": True}
        assert [request[2] for request in volume.calls] == ["face", "off", "next"]

    asyncio.run(run())


def test_invalid_surface_threshold_can_be_corrected_without_clearing_the_image(volume, monkeypatch):
    import numpy as np

    source = volume.series
    source.modality = "CBCT"
    source.volume_cache_key = "cbct-volume"
    monkeypatch.setattr(
        handlers.viewer_service, "_get_series_volume", lambda _: np.array([[[6400.125, 19999.5]]], np.float32),
    )

    async def run():
        assert await volume.send("old", subOpType="orientation:A") == {"ok": True}
        response = await volume.send("wrong", op="surfaceConfig", surfaceConfig={"isoValue": 3900})
        assert response["ok"] is False and response["code"] == "surface-threshold-out-of-range"
        assert not volume.stale("old") and not volume.events
        assert await volume.send("next", op="surfaceConfig", surfaceConfig={"isoValue": 9192.25}) == {"ok": True}
        assert volume.stale("old") and not volume.events
        assert [op[2] for op in volume.calls] == ["old", "next"]

    asyncio.run(run())


@pytest.mark.parametrize(("op", "action", "extra"), [
    ("rotate3d", None, {"subOpType": "orientation:L"}),
    ("rotate3d", "start", {"subOpType": "orientation:P"}),
    ("volumePreset", None, {"subOpType": "volumePreset:bone"}),
    ("volumeConfig", None, {"volumeConfig": {"preset": "bone", "blendMode": "composite", "layers": []}}),
    ("render3dMode", None, {"render3dMode": "surface"}),
    ("surfaceConfig", None, {"surfaceConfig": {"isoValue": 256}}),
    ("volumeRenderOptions", None, {"removeBed": True}),
    ("volumeClip", "end", {"subOpType": "reset"}),
])
def test_tagged_volume_command_replaces_drag(volume, op, action, extra):
    async def run():
        for phase in ("start", "move", "end"):
            assert await volume.send("drag", phase) == {"ok": True}
        assert not volume.stale("drag")  # a deferred final image is still welcome
        assert await volume.send("button", action, op, **extra) == {"ok": True}
        assert not volume.stale("button")
        assert volume.stale("drag")
        assert len(volume.calls) == 4

    asyncio.run(run())


@pytest.mark.parametrize("previous", ["rotate3d", "pan", "zoom", "window"])
def test_volume_pet_intensity_drag_replaces_previous_frame_and_rejects_late_input(volume, previous):
    volume.series.modality = "PT"

    async def run():
        for phase in ("start", "move", "end"):
            assert await volume.send("prior", phase, previous) == {"ok": True}
        assert not volume.stale("prior")
        for phase in ("start", "move", "end"):
            assert await volume.send("intensity", phase, "window", x=12, y=-5) == {"ok": True}
            assert not volume.stale("intensity")
            assert volume.stale("prior")
        # A delayed still is welcome until another gesture supersedes it,
        # but a delayed delta must never change the new range.
        assert await volume.send("prior", "move", previous) == {"ok": False, "code": "stale-interaction"}
        assert await volume.send("rotate", "start") == {"ok": True}
        assert volume.stale("intensity")
        for phase in ("move", "end", "start"):
            assert await volume.send("intensity", phase, "window") == {"ok": False, "code": "stale-interaction"}
        assert len(volume.calls) == 7
        assert not volume.stale("rotate")
        assert not volume.events

    asyncio.run(run())


@pytest.mark.parametrize("next_op", ["petConfig", "window", "rotate3d"])
def test_volume_pet_unit_change_precedes_next_edit_even_when_conversion_is_slow(volume, monkeypatch, next_op):
    volume.series.modality = "PT"

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        applied = []

        async def slow_unit_change(payload, workspace_id, view_type):
            if payload.pet_unit:
                entered.set()
                await release.wait()
            applied.append((payload.op_type, payload.pet_window_max))
            return await volume.apply(payload, workspace_id, view_type)

        monkeypatch.setattr(handlers, "_handle_view_operation_for_socket", slow_unit_change)
        first = asyncio.create_task(volume.send(
            None, op="petConfig", petUnit="kBqml", petWindowMin=0., petWindowMax=20., petControlWindowMax=20.,
        ))
        await asyncio.wait_for(entered.wait(), 1)
        if next_op == "petConfig":
            later = volume.send(None, op=next_op, petWindowMin=0., petWindowMax=6.25, petControlWindowMax=20.)
        else:
            later = volume.send("drag", "start", next_op)
        second = asyncio.create_task(later)
        await asyncio.sleep(0)
        release.set()
        assert all(ack["ok"] for ack in await asyncio.gather(first, second))
        assert applied == [("petConfig", 20.), (next_op, 6.25 if next_op == "petConfig" else None)]

    asyncio.run(run())


@pytest.mark.parametrize("token", [None, "settings"])
def test_volume_pet_settings_retire_a_camera_still_only_when_replacing_it(volume, monkeypatch, token):
    volume.series.modality = "PT"

    async def run():
        await volume.send("camera", "start")
        await volume.send("camera", "end")
        # An unchanged palette/range has no replacement image.
        assert await volume.send(token, op="petConfig", petWindowMax=8.) == {"ok": True}
        assert not volume.stale("camera")
        published = []

        async def change(*args):
            await volume.apply(*args)
            return OperationRenderOutcome(deferred_view_ids=("v",))

        monkeypatch.setattr(handlers, "_handle_view_operation_for_socket", change)
        monkeypatch.setattr(handlers, "_schedule_render_for_view",
                            lambda *args, **kwargs: published.append(kwargs["interaction_id"]))
        assert await volume.send(token, op="petConfig", petWindowMax=6.25) == {"ok": True}
        assert published == [token]
        assert not volume.stale(token)
        assert volume.stale("camera")
        # A late tagged command from the previous drag must not reach the model.
        assert await volume.send("camera", op="petConfig", petWindowMax=9.) == {
            "ok": False, "code": "stale-interaction",
        }
        assert len(volume.calls) == 4

    asyncio.run(run())


def test_volume_accepts_mode_and_config_under_one_id_after_empty_start(volume):
    async def run():
        assert await volume.send("setup", "start") == {"ok": True}
        assert await volume.send("setup", op="render3dMode", render3dMode="surface") == {"ok": True}
        assert await volume.send("setup", op="surfaceConfig", surfaceConfig={"isoValue": 256}) == {"ok": True}
        assert not volume.stale("setup")
        assert len(volume.calls) == 3

    asyncio.run(run())


def test_finished_drag_cannot_override_untagged_face_or_be_restarted(volume):
    async def run():
        await volume.send("a", "start")
        await volume.send("a", "end")
        assert not (await volume.send("a", "move"))["ok"]
        await volume.send(None, subOpType="orientation:S")
        assert volume.stale("a")
        assert not volume.stale(None)
        for phase in ("move", "start", "end"):
            assert not (await volume.send("a", phase))["ok"]
        assert len(volume.calls) == 3
        assert not volume.events

    asyncio.run(run())


def test_volume_rejects_replayed_command_and_late_drag_after_reconnect(volume):
    async def run():
        await volume.send("one", subOpType="orientation:S")
        await volume.send("two", "start")
        await volume.send("three", subOpType="orientation:R")
        volume.hub.unbind_sid("sid")
        volume.hub.bind_sid_workspace("rebind", "owner")
        for token, phase, args in (
            ("two", "move", {}), ("two", "end", {}),
            ("one", None, {"subOpType": "orientation:L"}),
            ("one", "start", {"subOpType": "orientation:P"}),
            ("unknown", "move", {}),
        ):
            assert not (await volume.send(token, phase, sid="rebind", **args))["ok"]
            assert not volume.stale("three")
        assert len(volume.calls) == 3
        assert not volume.events
        assert not (await volume.send("four", sid="wrong", subOpType="orientation:I"))["ok"]
        assert not volume.stale("three")
        assert len(volume.calls) == 3
        assert await volume.send("four", sid="rebind", subOpType="orientation:I") == {"ok": True}
        assert not volume.stale("four")
        assert volume.stale("three")

    asyncio.run(run())


def test_volume_applies_commands_in_receipt_order_despite_slow_first_operation(volume, monkeypatch):
    async def run():
        entered, resume = asyncio.Event(), asyncio.Event()

        async def slow(payload, workspace_id, view_type):
            if payload.interaction_id == "first":
                entered.set()
                await resume.wait()
            return await volume.apply(payload, workspace_id, view_type)

        monkeypatch.setattr(handlers, "_handle_view_operation_for_socket", slow)
        first = asyncio.create_task(volume.send("first", subOpType="orientation:L"))
        await asyncio.wait_for(entered.wait(), 1)
        second = asyncio.create_task(volume.send("last", subOpType="orientation:I"))
        await asyncio.sleep(0)
        resume.set()
        assert all(ack["ok"] for ack in await asyncio.gather(first, second))
        assert [call[2] for call in volume.calls] == ["first", "last"]
        assert volume.stale("first")
        assert not volume.stale("last")

    asyncio.run(run())


def test_retired_final_cannot_cancel_newer_volume_preview(volume, monkeypatch):
    async def run():
        hub = volume.hub
        await volume.send("old", "start")
        await volume.send("current", "start")
        queue = "view:v"
        current = RenderRequest(interaction_id="current", fast_preview=True)
        hub._pending_render_requests[queue] = {"v": current}
        monkeypatch.setattr(hub, "_capture_view_snapshot", lambda *_: None)
        assert not await hub.emit_render_for_view("v", interaction_id="old")
        assert hub._pending_render_requests[queue]["v"] is current
        assert not volume.events

    asyncio.run(run())


def test_orientation_is_not_the_start_of_a_drag_and_bad_face_leaves_it_active(volume):
    async def run():
        assert (await volume.send("face", "start", subOpType="orientation:i"))["ok"]
        assert not (await volume.send("face", "move", x=0.5, y=0.5))["ok"]
        assert not (await volume.send("invalid", subOpType="orientation:U"))["ok"]
        assert not volume.stale("face")
        assert len(volume.calls) == 1
        assert not volume.events

    asyncio.run(run())


def test_volume_does_not_apply_waiting_command_to_replaced_workspace(volume, monkeypatch):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def slow(payload, workspace_id, view_type):
            entered.set()
            await release.wait()
            return await volume.apply(payload, workspace_id, view_type)

        monkeypatch.setattr(handlers, "_handle_view_operation_for_socket", slow)
        first = asyncio.create_task(volume.send("first", subOpType="orientation:A"))
        await asyncio.wait_for(entered.wait(), 1)
        later = asyncio.create_task(volume.send("late", subOpType="orientation:R"))
        await asyncio.sleep(0)
        volume.hub.bind_sid_workspace("sid", "other")
        release.set()
        await first
        assert not (await later)["ok"]
        assert [call[2] for call in volume.calls] == ["first"]

    asyncio.run(run())


@pytest.mark.parametrize("operation", ["zoom", "pan", "rotate3d"])
@pytest.mark.parametrize("next_face", [False, True], ids=["release", "superseded"])
def test_volume_drag_final_drains_after_inflight_preview(volume, monkeypatch, operation, next_face):
    async def run():
        hub = volume.hub
        hub.bind_view("sid", "v")
        snapshot = SimpleNamespace(view_type="3D")
        monkeypatch.setattr(hub, "_capture_view_snapshot", lambda _: snapshot)
        entered, release = asyncio.Event(), asyncio.Event()
        emitted = []

        async def render(view_id, request):
            if request.fast_preview:
                entered.set()
                await release.wait()
            if hub._should_suppress_preview_emit(view_id, request, 0):
                return False
            emitted.append((request.interaction_id, request.fast_preview))
            return True

        monkeypatch.setattr(hub, "_emit_render_message", render)
        assert (await volume.send("drag", "start", op=operation))["ok"]
        await hub.schedule_render_batch(("v",), fast_preview=True, interaction_id="drag")
        await asyncio.wait_for(entered.wait(), 2)
        worker = hub._preview_worker_tasks["view:v"]
        try:
            assert (await volume.send("drag", "end", op=operation))["ok"]
            await hub.emit_render_for_view("v", interaction_id="drag")
            assert not (await volume.send("drag", "move", op=operation))["ok"]
            if next_face:
                assert (await volume.send("face", subOpType="orientation:L"))["ok"]
                await hub.emit_render_for_view("v", interaction_id="face")
        finally:
            release.set()
        await asyncio.wait_for(worker, 2)
        assert emitted == [("face" if next_face else "drag", False)]
        assert not hub._pending_render_requests and not hub._preview_worker_tasks

    asyncio.run(run())


def test_volume_discards_previous_render_that_finishes_after_new_face(volume, monkeypatch):
    async def run():
        hub = volume.hub
        await volume.send("old", subOpType="orientation:L")

        async def finish_late(*args, **kwargs):
            await volume.send("current", subOpType="orientation:R")
            return SimpleNamespace(meta=None, image_bytes=b"obsolete")

        monkeypatch.setattr(hub, "_should_render_on_main_thread", lambda _: False)
        monkeypatch.setattr(handlers.asyncio, "to_thread", finish_late)
        assert not await hub._emit_render_message("v", RenderRequest(interaction_id="old"))
        assert not [event for event in volume.events if event[0] == "image_update"]
        hub.close_view("v")
        assert "v" not in hub._retired_volume_interactions

    asyncio.run(run())
