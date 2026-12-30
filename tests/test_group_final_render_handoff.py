"""A delayed group still must not swallow a subsequent resize or rebind."""
import asyncio
from types import SimpleNamespace

import pytest

from app.sockets import runtime
from app.sockets.runtime import ViewSocketHub


class _Socket:
    def __init__(self):
        self.events = []
        self.errors = []

    async def emit(self, event, payload, to):
        if event == "image_error":
            self.errors.append((to, payload["viewId"]))
        if event in {"image_update", "slice_result"}:
            meta, data = payload[:2]
            self.events.append((to, meta["viewId"], meta["renderRevision"], data, event))


class _Meta:
    def __init__(self, view_id):
        self.view_id = view_id
        self.metadata = {}

    def model_dump(self, **_):
        return {"viewId": self.view_id, **self.metadata}


class _Race:
    def __init__(self, monkeypatch, group_type):
        self.hub, self.socket = ViewSocketHub(), _Socket()
        self.hub.attach_server(self.socket)
        self.views = ("AX", "COR", "SAG") if group_type == "mpr" else ("CT", "PT", "overlay", "MIP")
        group = SimpleNamespace(group_id="test", group_type=group_type)
        self.views_state = {
            key: SimpleNamespace(view_group=group, view_type=key, view_id=key, width=100)
            for key in self.views
        }
        for key in self.views:
            self.hub.bind_view("before", key)
        self.entered, self.release = asyncio.Event(), asyncio.Event()
        self.failure = None
        monkeypatch.setattr(runtime.view_registry, "get", self.views_state.__getitem__)
        monkeypatch.setattr(
            self.hub, "_capture_view_snapshot", lambda key: SimpleNamespace(**vars(self.views_state[key]))
        )
        monkeypatch.setattr(self.hub, "_should_render_on_main_thread", lambda key: False)
        monkeypatch.setattr(runtime.asyncio, "to_thread", self.render)

    async def render(self, func, *args, **_):
        snapshot = args[-1]
        if snapshot.width == 100:
            self.entered.set()
            await self.release.wait()
            if snapshot.view_id == self.failure:
                raise ValueError("test render failure")
        meta = _Meta(snapshot.view_id)
        data = str(snapshot.width).encode()
        return SimpleNamespace(meta=meta, image_bytes=data, header=meta, pixels=data)

    async def start(self, preview=False):
        self.owner = asyncio.create_task(self.hub.schedule_render_batch(
            self.views, image_format="jpeg" if preview else "png", fast_preview=preview,
            mpr_revision=1, mpr_batch_id="first", mpr_batch_final=not preview,
        ))
        await asyncio.wait_for(self.entered.wait(), 1)

    async def resize(self, sid, width, *, numeric=False, views=None):
        for key in views or self.views:
            self.views_state[key].width = width
            self.hub.bind_view(sid, key)
            self.hub.set_slice_transport(sid, key, numeric)
            await self.hub.emit_render_for_view(key, image_format="png", target_sids=(sid,))

    async def finish(self):
        self.release.set()
        await asyncio.wait_for(self.owner, 1)
        for task in list(self.hub._mpr_preview_worker_tasks.values()):
            await asyncio.wait_for(task, 1)
        assert not self.hub._pending_render_requests
        assert all(not lock.locked() for lock in self.hub._render_locks.values())


@pytest.mark.parametrize("group_type", ["fusion", "mpr"])
@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("numeric", [False, True])
def test_resize_during_locked_group_delivers_only_latest_to_live_subscribers(monkeypatch, group_type, preview, numeric):
    async def run():
        race = _Race(monkeypatch, group_type)
        await race.start(preview=preview)
        await race.resize("before", 200)
        await race.resize("second", 300, numeric=numeric)
        await race.resize("third", 400)
        race.hub.unbind_sid("before")
        race.hub.close_view(race.views[-1])
        await race.finish()
        assert set(race.socket.events) == {
            (sid, key, 4, b"400", event)
            for key in race.views[:-1]
            for sid, event in [("second", "slice_result" if numeric else "image_update"), ("third", "image_update")]
        }
        assert len(race.socket.events) == (len(race.views) - 1) * 2
        await race.resize("second", 500, numeric=numeric, views=race.views[:1])
        assert race.socket.events[-1][3] == b"500"
        assert len(race.socket.events) == (len(race.views) - 1) * 2 + 1

    asyncio.run(run())


@pytest.mark.parametrize("group_type", ["fusion", "mpr"])
@pytest.mark.parametrize("batch_last", [False, True])
def test_interleaved_finals_never_emit_an_older_snapshot_after_resize(monkeypatch, group_type, batch_last):
    async def run():
        race = _Race(monkeypatch, group_type)
        race.failure = race.views[0]
        await race.start()
        if batch_last:
            await race.resize("before", 200)
        for view in race.views_state.values():
            view.width = 300
        second = asyncio.create_task(race.hub.schedule_render_batch(race.views, image_format="png", mpr_revision=2))
        await asyncio.sleep(0)
        if not batch_last:
            await race.resize("before", 400)
        await race.finish()
        await asyncio.wait_for(second, 1)
        for key in race.views:
            results = [(rev, data) for _, name, rev, data, _ in race.socket.events if name == key]
            assert results == sorted(set(results))
            assert results[-1] == (3, b"300" if batch_last else b"400")

    asyncio.run(run())


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize("disconnect", [False, True])
def test_rebind_during_binary_send_wait_cannot_inherit_the_previous_transport(monkeypatch, numeric, disconnect):
    async def run():
        race = _Race(monkeypatch, "fusion")
        key = race.views[0]
        old_sid = "before"
        new_sid = "new" if disconnect else old_sid
        blocked = asyncio.Event()

        class BlockedSend(asyncio.Lock):
            async def acquire(self):
                blocked.set()
                return await super().acquire()

        lock = BlockedSend()
        await lock.acquire()
        blocked.clear()
        race.hub._binary_emit_locks[old_sid] = lock
        old = asyncio.create_task(race.resize(old_sid, 200, numeric=numeric, views=[key]))
        await asyncio.wait_for(blocked.wait(), 1)
        if disconnect:
            race.hub.unbind_sid(old_sid)
        await race.resize(new_sid, 300, numeric=not numeric, views=[key])
        lock.release()
        await asyncio.wait_for(old, 1)
        assert race.socket.events == [(new_sid, key, 2, b"300", "image_update" if numeric else "slice_result")]

    asyncio.run(run())


def test_failed_group_does_not_clear_a_new_subscription(monkeypatch):
    async def run():
        race = _Race(monkeypatch, "mpr")
        race.failure = race.views[0]
        await race.start()
        race.hub.unbind_sid("before")
        await race.resize("after", 500)
        await race.finish()
        assert not race.socket.errors
        assert len(race.socket.events) == len(race.views)
        assert all(item[0] == "after" and item[3] == b"500" for item in race.socket.events)

    asyncio.run(run())


@pytest.mark.parametrize("later", ["single", "batch"])
def test_delayed_old_final_cannot_replace_newer_mpr_size(monkeypatch, later):
    async def run():
        race = _Race(monkeypatch, "mpr")
        key = race.views[0]
        delayed = race.hub.schedule_delayed_final_render_for_view(key, delay_seconds=0.01)
        race.release.set()
        if later == "single":
            await race.resize("before", 200, views=(key,))
        else:
            race.views_state[key].width = 200
            await race.hub.schedule_render_batch((key,), image_format="png")
        await delayed
        assert race.socket.events == [("before", key, 2, b"200", "image_update")]

    asyncio.run(run())


@pytest.mark.parametrize("group_type", ["mpr", "fusion"])
def test_new_drag_cannot_cancel_an_entered_timer_owning_a_sibling_rebind(monkeypatch, group_type):
    async def run():
        race = _Race(monkeypatch, group_type)
        current, sibling = race.views[:2]
        race.hub.mark_view_interaction(current, "old")
        task = race.hub.schedule_delayed_final_render_for_view(current, delay_seconds=0, interaction_id="old")
        await asyncio.wait_for(race.entered.wait(), 1)
        await race.resize("after", 500, views=(sibling,))
        race.hub.mark_view_interaction(current, "new")
        race.release.set()
        await asyncio.wait_for(task, 1)
        assert not race.hub._pending_render_requests
        assert race.socket.events == [("after", sibling, 1, b"500", "image_update")]

    asyncio.run(run())
