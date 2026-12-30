"""MPR's window is shared even when the preceding transform belongs to just one pane."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from app.services.viewer_service import viewer_service
from app.sockets import handlers
from app.sockets.runtime import RenderRequest, ViewSocketHub
from tests.test_numeric_slice import create_view, volume_series


@pytest.fixture
def mpr(monkeypatch, volume_series):
    views = {plane: create_view(volume_series[0], plane) for plane in ("AX", "COR", "SAG")}
    return bind_panes(monkeypatch, views)


def bind_panes(monkeypatch, views):
    socket, hub = AsyncMock(), ViewSocketHub()
    hub.attach_server(socket)
    hub.bind_sid_workspace("reader", next(iter(views.values())).workspace_id)
    for view in views.values():
        viewer_service.render_view_by_id(view.view_id)
        hub.bind_view("reader", view.view_id)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)

    # Wait for the actual scheduling and rendering tasks, not just the queue acknowledgement.
    tasks = []
    schedule = handlers._schedule_render_batch_for_views

    def record(*args, **kwargs):
        task = schedule(*args, **kwargs)
        tasks.append(task)
        return task

    monkeypatch.setattr(handlers, "_schedule_render_batch_for_views", record)

    async def send(plane, op, action, x, y, *, stale=False, wait=True, enqueue_only=False, **options):
        view = views[plane]
        response = await handlers._handle_operation(socket, "reader", {
            "viewId": view.view_id, "opType": op, "actionType": action,
            "interactionId": f"{plane}-{op}", "canvasWidth": view.width, "canvasHeight": view.height,
            "x": x, "y": y, **options,
        })
        if stale:
            assert response == {"ok": False, "code": "stale-interaction"}
            return
        assert response == {"ok": True}
        if enqueue_only:
            return
        key = handlers._resolve_mpr_operation_queue_key(view, view.workspace_id)
        if view.view_type in handlers.STACK_DRAG_VIEW_TYPES:
            key = f"stack-op:{view.workspace_id}:{view.view_id}"
        if queue := handlers._mpr_operation_queues.get(key):
            await queue.task
        if not wait:
            return
        await asyncio.gather(*tasks, *hub._delayed_final_render_tasks.values(), *hub._mpr_preview_worker_tasks.values())
        tasks.clear()
        assert not any(args[0] == "image_error" for args, _ in socket.emit.await_args_list)

    def frames():
        return {args[1][0]["viewId"]: args[1][0] for args, _ in socket.emit.await_args_list
                if args[0] == "image_update"}

    return views, hub, send, frames, tasks


@pytest.mark.parametrize(("preceding", "target"), [("zoom", "AX"), ("pan", "COR")])
def test_window_after_a_pane_transform_reaches_the_whole_group(mpr, preceding, target):
    views, _, send, frames, _ = mpr

    async def run():
        await send("AX", preceding, "start", 0, 0)
        await send("AX", preceding, "end", 10, -10)
        for plane in (target, "SAG"):
            await send(plane, "window", "start", 0, 0)
            before = views[plane].window_width
            if plane == "SAG":
                await send(target, "window", "end", 400, 500, stale=True)
                assert views[plane].window_width == before
            for action, amount in (("move", 10), ("end", 20)):
                await send(plane, "window", action, amount, amount)
                assert views[plane].window_width > before
                assert set(frames()) == {view.view_id for view in views.values()}
                current = {"ww": views[plane].window_width, "wl": views[plane].window_center}
                for frame in frames().values():
                    assert frame["interactionId"] == f"{plane}-window"
                    assert frame["fastPreview"] is (action == "move")
                    assert frame["window_info"] == current
            await send(plane, "window", "move", 200, -200, stale=True)
            await send(plane, "window", "end", 200, -200, stale=True)
            assert (views[plane].window_width, views[plane].window_center) == (current["ww"], current["wl"])

    asyncio.run(run())


def test_pan_during_window_render_preserves_the_sibling_drops(mpr, monkeypatch):
    views, hub, send, frames, tasks = mpr

    async def run():
        # One pane is still rendering when a pan starts. The pan will not repaint its siblings.
        started, resume = asyncio.Event(), asyncio.Event()
        render = hub._emit_render_message

        async def hold_coronal(view_id, request):
            if view_id == views["COR"].view_id:
                started.set()
                await resume.wait()
            return await render(view_id, request)

        await send("SAG", "window", "start", 0, 0)
        monkeypatch.setattr(hub, "_emit_render_message", hold_coronal)
        await send("SAG", "window", "end", 20, 20, wait=False)
        await asyncio.wait_for(started.wait(), timeout=2)
        await send("SAG", "pan", "start", 0, 0, wait=False)
        resume.set()
        await asyncio.gather(*tasks)
        assert set(frames()) == {view.view_id for view in views.values()}
        assert all(frame["window_info"]["ww"] == views["SAG"].window_width for frame in frames().values())

    asyncio.run(run())


def test_window_drop_survives_a_pan_already_in_the_input_queue(mpr):
    views, _, send, frames, _ = mpr

    async def run():
        before = views["COR"].window_width
        await send("COR", "window", "start", 0, 0)
        await send("COR", "window", "end", 15, 6, enqueue_only=True)
        await send("AX", "pan", "start", 0, 0)
        assert views["COR"].window_width > before
        assert set(frames()) == {view.view_id for view in views.values()}

    asyncio.run(run())


def test_old_window_final_and_preview_cannot_replace_newer_panes(mpr):
    views, hub, _, _, _ = mpr
    origin, sibling = views["COR"].view_id, views["AX"].view_id
    key = hub._resolve_render_queue_key(origin)
    assert hub.accept_linked_drag(origin, "drag", begin=True, end=False)
    assert hub.accept_linked_drag(origin, "drag", begin=False, end=True)
    hub.mark_view_interaction(sibling, "pan", keep_settled=True)
    final = RenderRequest(interaction_id="drag", render_revision=3, mpr_revision=1)
    preview = RenderRequest(interaction_id="drag", render_revision=2, mpr_revision=1,
                            fast_preview=True, metadata_mode="mpr-pixel-preview")
    assert not hub._is_stale_interaction_request(sibling, final)
    assert hub._is_stale_interaction_request(sibling, preview)
    hub._remember_view_final_revision(sibling, RenderRequest(render_revision=4))
    assert hub._is_stale_interaction_request(sibling, final)
    assert not hub._is_stale_interaction_request(origin, final)
    hub._remember_mpr_final_revision(key, RenderRequest(mpr_revision=2))
    assert hub._is_stale_interaction_request(origin, final)
    assert hub.accept_linked_drag(origin, "another", begin=True, end=False)
    assert not hub.accept_linked_drag(sibling, "another", begin=False, end=True)
    assert hub.accept_linked_drag(origin, "another", begin=False, end=True)
    hub.close_view(origin)
    assert key not in hub._settled_group_drags
