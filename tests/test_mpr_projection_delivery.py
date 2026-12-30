"""A settled MPR slab command is a sampling change, not the tail of the next gesture."""
import asyncio

import pytest

from app.services.viewer_service import viewer_service
from app.sockets import handlers
from tests.test_mpr_window_delivery import mpr  # noqa: F401
from tests.test_numeric_slice import volume_series  # noqa: F401


def _config(view, thickness, action="end"):
    config = {"enabled": thickness > 0}
    if thickness:
        config.update(algorithm="maximum", viewports={
            name: {"thickness": thickness} for name in ("mpr-ax", "mpr-cor", "mpr-sag")
        })
    return {
        "viewId": view.view_id, "opType": "mprMipConfig",
        "actionType": action, "mprMipConfig": config,
    }


def _hold_first(monkeypatch):
    started, resume = asyncio.Event(), asyncio.Event()
    process = handlers._process_queued_mpr_operation

    async def paused(operation):
        if not started.is_set():
            started.set()
            await resume.wait()
        return await process(operation)

    monkeypatch.setattr(handlers, "_process_queued_mpr_operation", paused)
    return started, resume


async def _post(hub, data):
    # Socket.IO handlers may enter concurrently on one connection.
    task = asyncio.create_task(handlers._handle_operation(hub._server, "reader", data))
    await asyncio.sleep(0)
    return task


async def _drain(view, hub, tasks):
    key = handlers._resolve_mpr_operation_queue_key(view, view.workspace_id)
    if state := handlers._mpr_operation_queues.get(key):
        await asyncio.wait_for(state.task, 3)
    await asyncio.gather(*tasks, *hub._delayed_final_render_tasks.values(), *hub._mpr_preview_worker_tasks.values())
    assert key not in handlers._mpr_operation_queues
    assert not any(args[0] in ("image_error", "render_error") for args, _ in hub._server.emit.await_args_list)


def _assert_panes(views, frames, mm):
    current = frames()
    assert set(current) == {v.view_id for v in views.values()}
    for frame in current.values():
        assert not frame["fastPreview"]
        mip = frame["mprMipConfig"]
        assert mip["enabled"] is (mm > 0)
        if mm:
            assert {v["thickness"] for v in mip["viewports"].values()} == {mm}


@pytest.mark.parametrize("gesture", ["pan", "zoom"])
def test_slab_drop_preserves_preceding_window_and_survives_following_transform(mpr, monkeypatch, gesture):
    views, hub, send, frames, tasks = mpr
    ax = views["AX"]

    async def run():
        started, resume = _hold_first(monkeypatch)
        width = ax.window_width
        await send("AX", "window", "start", 0, 0, enqueue_only=True)
        await asyncio.wait_for(started.wait(), 2)
        await send("AX", "window", "end", 20, 9, enqueue_only=True)
        pending = await _post(hub, _config(ax, 10))
        await send("COR", gesture, "start", 0, 0, enqueue_only=True)
        await send("COR", gesture, "end", 15, -14, enqueue_only=True)
        early = pending.done()
        resume.set()
        receipt = await asyncio.wait_for(pending, 3)
        await _drain(ax, hub, tasks)
        assert ax.mpr_mip.enabled and ax.mpr_mip.viewports["mpr-ax"].thickness == 10
        assert ax.window_width > width
        if gesture == "pan":
            assert views["COR"].offset_x != 0
        else:
            assert views["COR"].zoom != 1
        assert not early
        assert receipt["ok"] and receipt["mprRevision"] == ax.view_group.mpr_revision
        _assert_panes(views, frames, 10)

    asyncio.run(run())


def test_scroll_after_slab_receives_later_sampling_revision(mpr, monkeypatch):
    views, hub, _, frames, tasks = mpr
    ax = views["AX"]

    async def run():
        started, resume = _hold_first(monkeypatch)
        before = ax.view_group.mpr_revision
        pending = await _post(hub, _config(ax, 5))
        await asyncio.wait_for(started.wait(), 2)
        scroll = await _post(hub, {"viewId": ax.view_id, "opType": "scroll", "delta": 1})
        early = pending.done()
        resume.set()
        first, second = await asyncio.wait_for(asyncio.gather(pending, scroll), 3)
        await _drain(ax, hub, tasks)
        assert not early
        assert first["ok"] and second["ok"]
        assert before < first["mprRevision"] < second["mprRevision"] == ax.view_group.mpr_revision
        _assert_panes(views, frames, 5)

    asyncio.run(run())


def test_slab_final_commands_keep_order_while_redundant_moves_are_bounded(mpr, monkeypatch):
    views, hub, _, frames, tasks = mpr
    ax = views["AX"]
    seen = []
    real = viewer_service.handle_view_operation

    def record(payload, *args, **kwargs):
        seen.append((payload.op_type, payload.action_type))
        return real(payload, *args, **kwargs)

    monkeypatch.setattr(viewer_service, "handle_view_operation", record)

    async def run():
        started, resume = _hold_first(monkeypatch)
        pending = [await _post(hub, _config(ax, 5))]
        await asyncio.wait_for(started.wait(), 2)
        for mm in range(1, 40):
            await _post(hub, _config(ax, mm, action="move"))
        pending.append(await _post(hub, _config(ax, 40)))
        pending.append(await _post(hub, _config(ax, 0)))
        resume.set()
        replies = await asyncio.wait_for(asyncio.gather(*pending), 3)
        await _drain(ax, hub, tasks)
        assert seen.count(("mprMipConfig", "end")) == 3
        assert seen.count(("mprMipConfig", "move")) <= 1
        revisions = [response["mprRevision"] for response in replies]
        assert revisions[0] < revisions[1] < revisions[2]
        assert not ax.mpr_mip.enabled
        _assert_panes(views, frames, 0)

    asyncio.run(run())


def test_terminal_slab_follows_an_in_flight_scroll_and_precedes_subsequent_deltas(mpr, monkeypatch):
    views, hub, _, frames, tasks = mpr
    ax = views["AX"]

    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        execute = handlers._handle_view_operation_for_socket

        async def block_first_scroll(payload, workspace, kind):
            if payload.op_type == "scroll" and not started.is_set():
                started.set()
                await release.wait()
            return await execute(payload, workspace, kind)

        monkeypatch.setattr(handlers, "_handle_view_operation_for_socket", block_first_scroll)
        delta = {"viewId": ax.view_id, "opType": "scroll", "delta": -1}
        first = await _post(hub, delta)
        await asyncio.wait_for(started.wait(), 2)
        legacy = _config(ax, 20)
        del legacy["actionType"]
        pending = await _post(hub, legacy)
        following = [await _post(hub, {**delta, "delta": i}) for i in (1, -1)]
        premature = pending.done() or ax.mpr_mip.enabled
        release.set()
        replies = await asyncio.wait_for(asyncio.gather(first, pending, *following), 3)
        await _drain(ax, hub, tasks)
        assert not premature
        revisions = [item["mprRevision"] for item in replies]
        assert all(a < b for a, b in zip(revisions, revisions[1:]))
        assert revisions[-1] == ax.view_group.mpr_revision
        _assert_panes(views, frames, 20)

    asyncio.run(run())


def test_cancelled_slab_waiter_does_not_apply_after_a_newer_operation(mpr, monkeypatch):
    views, hub, send, frames, tasks = mpr
    ax = views["AX"]

    async def run():
        started, resume = _hold_first(monkeypatch)
        await send("AX", "pan", "start", 0, 0, enqueue_only=True)
        await asyncio.wait_for(started.wait(), 2)
        await send("AX", "pan", "end", 10, -8, enqueue_only=True)
        cancelled = await _post(hub, _config(ax, 20))
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)
        previous = ax.view_group.mpr_revision
        latest = await _post(hub, _config(ax, 5))
        resume.set()
        receipt = await asyncio.wait_for(latest, 3)
        await _drain(ax, hub, tasks)
        assert receipt["ok"] and receipt["mprRevision"] == previous + 1
        assert ax.offset_x != 0
        _assert_panes(views, frames, 5)

    asyncio.run(run())
