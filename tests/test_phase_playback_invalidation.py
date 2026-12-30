"""An HTTP registration may complete even if its caller stopped waiting."""

import asyncio
from shutil import copyfile
from threading import Event
from uuid import uuid4

import pytest
import socketio

from app.services.series_registry import series_registry
from app.sockets import four_d_playback, handlers
from app.sockets.runtime import ViewSocketHub
from tests.test_archive_conflicts import altered, local
from tests.test_phase_conflicts import ordered_ids
from tests.test_phase_patient_evidence import create_cycle
from tests.test_retained_upload import files, upload  # noqa: F401


@pytest.fixture
def playback(monkeypatch):
    server = socketio.AsyncServer(async_mode="asgi")
    log = []

    async def emit(event, payload, *, to):
        log.append((to, event, payload))

    hub = four_d_playback.FourDPlaybackHub()
    monkeypatch.setattr(server, "emit", emit)
    monkeypatch.setattr(handlers, "view_socket_hub", ViewSocketHub())
    monkeypatch.setattr(handlers, "four_d_playback_hub", hub)
    monkeypatch.setattr(four_d_playback, "four_d_playback_hub", hub)
    handlers.register_socket_handlers(server)
    for sid in ("active", "paused", "disconnected", "peer", "foreign"):
        handlers.view_socket_hub.bind_sid_workspace(sid, "other" if sid == "foreign" else "owner")
    return server.handlers["/"], hub, log


async def start(events, sid, key):
    await events["four_d_playback_start"](sid, dict(tabKey=key, phaseIndex=0, phaseCount=3, fps=20))


def notice(sid, key):
    return sid, "four_d_playback_state", dict(tabKey=key, isPlaying=False, code="phase-source-conflict")


async def wait_for(log, item):
    async with asyncio.timeout(1):
        while item not in log:
            await asyncio.sleep(0.005)


def test_publication_stops_only_matching_sessions_even_if_http_result_is_ignored(files, tmp_path, playback):
    events, hub, log = playback
    first = upload(files)
    root = ordered_ids(first)[0]
    key = root + "::4D"
    other = "other-cycle::4D"
    edited = altered(files[-1], tmp_path)

    async def run():
        for sid in ("active", "paused", "disconnected", "foreign"):
            await start(events, sid, key)
        await start(events, "peer", other)
        await events["four_d_playback_stop"]("paused", {"tabKey": key})
        await hub.unbind_sid("disconnected")
        assert sum(payload.get("isPlaying") is True for _, _, payload in log) == 5
        log.clear()
        await asyncio.to_thread(upload, [edited], sequence=1, revision="0", expected=409)
        assert not any(p.get("code") for _, _, p in log)
        await asyncio.to_thread(upload, [edited], sequence=3, revision=first["registrationRevision"])
        await wait_for(log, notice("active", key))
        await wait_for(log, notice("paused", key))
        await asyncio.sleep(.12)
        for sid in ("active", "paused"):
            assert log.count(notice(sid, key)) == 1
            assert not any(event[0] == sid for event in log[log.index(notice(sid, key)) + 1:])
        assert not any(s == "disconnected" for s, _, _ in log)
        for s in ("foreign", "peer"):
            assert any(sid == s and typ == "four_d_phase_index" for sid, typ, _ in log)
            assert not any(sid == s and payload.get("code") for sid, _, payload in log)
        log.clear()
        await start(events, "active", key)
        assert [e for e in log if e[0] == "active"] == [notice("active", key)]
        for sid in ("active", "paused", "peer", "foreign"):
            await hub.unbind_sid(sid)
        assert not hub._sessions

    asyncio.run(run())


@pytest.mark.parametrize("single", [True, False])
def test_start_checks_live_source_after_disconnect_and_accepts_verified_repair(files, tmp_path, playback, single):
    events, hub, log = playback
    folder = tmp_path / "cycle"
    create_cycle(folder, "", single, count=3)
    first = local(folder, "0", 1)
    key = ordered_ids(first)[0] + "::4D"
    alias = folder / "alias.dcm"
    copyfile(altered(sorted(folder.glob("*.dcm"))[-1], tmp_path), alias)
    update = local(folder, first["registrationRevision"], 2)

    async def run():
        await start(events, "active", key)
        assert log == [notice("active", key)]
        await hub.unbind_sid("active")
        log.clear()
        await start(events, "peer", key)
        assert log == [notice("peer", key)]
        alias.unlink()
        await asyncio.to_thread(local, folder, update["registrationRevision"], 3)
        log.clear()
        await start(events, "peer", key)
        assert log == [("peer", "four_d_playback_state",
                        dict(tabKey=key, isPlaying=True, fps=20, phaseIndex=0))]
        await hub.unbind_sid("peer")

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["publication", "disconnect", "restart"])
def test_pending_start_cannot_revive_a_replaced_timer(playback, monkeypatch, outcome):
    events, hub, log = playback
    reading, resume = Event(), Event()
    seen = []

    def check(workspace_id, root):
        seen.append((workspace_id, root))
        if len(seen) == 1:
            reading.set()
            assert resume.wait(3)
        return False

    monkeypatch.setattr(series_registry, "phase_source_conflicted", check)
    key = "root::4D"

    async def run():
        pending = asyncio.create_task(start(events, "active", key))
        try:
            assert await asyncio.to_thread(reading.wait, 2)
            await events["four_d_playback_fps"]("active", {"tabKey": key, "fps": 18})
            assert not log
            if outcome == "disconnect":
                await hub.unbind_sid("active")
            else:
                hub.invalidate_sources("owner", {"root"})
                hub.invalidate_sources("owner", {"root"})
                if outcome == "restart":
                    # A fresh start after repair must not inherit the queued stop.
                    await start(events, "active", key)
        finally:
            resume.set()
        await pending
        await asyncio.sleep(.12)
        if outcome == "restart":
            assert len(seen) == 2
            assert sum(t == "four_d_phase_index" for _, t, _ in log) >= 1
            assert [p for _, t, p in log if t == "four_d_playback_state"] == [
                dict(tabKey=key, isPlaying=True, fps=20, phaseIndex=0)
            ]
        else:
            assert log == ([notice("active", key)] if outcome == "publication" else [])
            assert seen == [("owner", "root")]
        await hub.unbind_sid("active")
        assert not hub._sessions and not hub._notifications

    asyncio.run(run())


def test_independent_native_key_receives_only_its_own_stop_and_legacy_key_stays_opaque(files, tmp_path, playback):
    events, hub, log = playback
    first = upload(files)
    root = ordered_ids(first)[0]
    old_key, new_key = str(uuid4()), str(uuid4())
    other = altered(files[-1], tmp_path)

    async def run():
        async def begin(key):
            await events["four_d_playback_start"]("active", {
                "tabKey": key, "phaseCount": 3, "phaseIndex": 0, "fps": 20, "sourceSeriesId": root,
            })

        await begin(old_key)
        await events["four_d_playback_stop"]("active", {"tabKey": old_key})
        await begin(new_key)
        await start(events, "peer", "old-native")
        assert sum(p.get("isPlaying") is True for _, _, p in log) == 3
        log.clear()
        await asyncio.to_thread(upload, [other], sequence=2, revision=first["registrationRevision"])
        await wait_for(log, notice("active", old_key))
        await wait_for(log, notice("active", new_key))
        await asyncio.sleep(.12)
        assert [p for s, t, p in log if s == "peer" and t == "four_d_phase_index"]
        assert not any(s == "peer" and p.get("code") for s, _, p in log)
        await hub.unbind_sid("peer")
        log.clear()
        await begin(new_key)
        assert log == [notice("active", new_key)]
        await hub.unbind_sid("active")

    asyncio.run(run())


def test_explicit_source_must_exist_in_this_workspace_and_match_embedded_root(files, playback):
    events, hub, log = playback
    primary, second, _ = ordered_ids(upload(files))
    key = primary + "::4D"

    async def run():
        cases = [
            ("active", "independent", str(uuid4())), ("foreign", "independent", primary),
            ("active", key, second), ("active", key, ""), ("active", key, None),
        ]
        for sid, tab, source in cases:
            log.clear()
            await events["four_d_playback_start"](sid, {
                "tabKey":tab, "phaseCount":3, "phaseIndex":0, "fps":20, "sourceSeriesId":source,
            })
            assert log == [(sid, "four_d_playback_state", {"tabKey": tab, "isPlaying": False})]
            assert not hub._sessions
        await events["four_d_playback_start"]("active", {
            "tabKey":key, "phaseCount":3, "phaseIndex":0, "fps":20, "sourceSeriesId":primary,
        })
        assert log[-1][2]["isPlaying"] is True
        await hub.unbind_sid("active")

    asyncio.run(run())
