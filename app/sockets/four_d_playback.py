from __future__ import annotations

import asyncio
from dataclasses import dataclass
from threading import Lock

import socketio

from app.core.logging import get_logger
from app.schemas.dicom import (
    FourDPlaybackFpsRequest,
    FourDPlaybackPhaseEvent,
    FourDPlaybackStartRequest,
    FourDPlaybackStateEvent,
    FourDPlaybackStopRequest,
)


logger = get_logger(__name__)

FOUR_D_FPS_MIN = 1
FOUR_D_FPS_MAX = 30
FOUR_D_DEFAULT_FPS = 2


def _normalize_phase_count(value: int) -> int:
    return max(1, int(value))


def _normalize_fps(value: int | None) -> int:
    try:
        numeric_value = int(value or 0)
    except (TypeError, ValueError):
        numeric_value = 0
    return max(FOUR_D_FPS_MIN, min(FOUR_D_FPS_MAX, numeric_value or FOUR_D_DEFAULT_FPS))


def _normalize_phase_index(value: int, phase_count: int) -> int:
    normalized_phase_count = _normalize_phase_count(phase_count)
    try:
        numeric_value = int(value)
    except (TypeError, ValueError):
        numeric_value = 0
    return max(0, min(numeric_value, normalized_phase_count - 1))


@dataclass
class FourDPlaybackSession:
    sid: str
    tab_key: str
    phase_count: int
    fps: int
    workspace_id: str | None
    source_id: str | None
    loop: asyncio.AbstractEventLoop
    current_phase_index: int = 0
    is_playing: bool = False
    invalidated: bool = False
    task: asyncio.Task[None] | None = None


class FourDPlaybackHub:
    def __init__(self) -> None:
        self._server: socketio.AsyncServer | None = None
        self._sessions: dict[tuple[str, str], FourDPlaybackSession] = {}
        # Publication can run in a worker thread. Only the owning event loop
        # cancels timers and writes socket events.
        self._index_lock = Lock()
        self._notifications: set[asyncio.Task[None]] = set()

    def attach_server(self, server: socketio.AsyncServer) -> None:
        self._server = server

    @staticmethod
    def _get_session_key(sid: str, tab_key: str) -> tuple[str, str]:
        return sid, tab_key

    def invalidate_sources(self, workspace_id: str, series_ids: set[str]) -> None:
        with self._index_lock:
            for session in self._sessions.values():
                if (session.workspace_id != workspace_id or session.source_id not in series_ids
                        or session.invalidated):
                    continue
                session.invalidated = True
                try:
                    session.loop.call_soon_threadsafe(self._schedule_stop, session)
                except RuntimeError:
                    # A closed event loop cannot own an active browser connection.
                    continue

    def _schedule_stop(self, session: FourDPlaybackSession) -> None:
        task = asyncio.create_task(self._stop_invalidated(session))
        self._notifications.add(task)
        task.add_done_callback(self._notifications.discard)

    async def _stop_invalidated(self, session: FourDPlaybackSession, *, conflict: bool = True) -> None:
        key = self._get_session_key(session.sid, session.tab_key)
        with self._index_lock:
            # A reconnect, explicit restart or second notification may already
            # have replaced this exact session.
            if self._sessions.get(key) is not session:
                return
            self._sessions.pop(key)
        self._cancel_session_task(session)
        session.is_playing = False
        if self._server is not None:
            payload = FourDPlaybackStateEvent(
                tabKey=session.tab_key, isPlaying=False, code="phase-source-conflict" if conflict else None,
            )
            try:
                await self._server.emit("four_d_playback_state", payload.model_dump(by_alias=True, exclude_none=True),
                                        to=session.sid)
            except Exception as exc:
                logger.warning("4D playback stop notification failed error_type=%s", type(exc).__name__)

    @staticmethod
    def _cancel_session_task(session: FourDPlaybackSession) -> None:
        task = session.task
        if task is None:
            return
        if not task.done():
            task.cancel()
        session.task = None

    async def _emit_phase_event(self, session: FourDPlaybackSession) -> None:
        if self._server is None:
            return
        payload = FourDPlaybackPhaseEvent(
            tabKey=session.tab_key,
            phaseIndex=session.current_phase_index,
        )
        logger.info(
            "socket four_d_phase_index sid=%s phase_index=%s",
            session.sid,
            session.current_phase_index,
        )
        await self._server.emit("four_d_phase_index", payload.model_dump(by_alias=True), to=session.sid)

    async def _emit_playback_state_event(
        self,
        sid: str,
        tab_key: str,
        *,
        is_playing: bool,
        fps: int | None = None,
        phase_index: int | None = None,
    ) -> None:
        if self._server is None:
            return
        payload = FourDPlaybackStateEvent(
            tabKey=tab_key,
            isPlaying=is_playing,
            fps=fps,
            phaseIndex=phase_index,
        )
        logger.info(
            "socket four_d_playback_state sid=%s is_playing=%s fps=%s phase_index=%s",
            sid,
            is_playing,
            fps,
            phase_index,
        )
        await self._server.emit("four_d_playback_state", payload.model_dump(by_alias=True, exclude={"code"}), to=sid)

    async def _emit_session_playback_state(self, session: FourDPlaybackSession) -> None:
        if session.invalidated:
            return
        await self._emit_playback_state_event(
            session.sid,
            session.tab_key,
            is_playing=session.is_playing,
            fps=session.fps,
            phase_index=session.current_phase_index,
        )

    async def _run_playback_loop(self, session: FourDPlaybackSession) -> None:
        session_key = self._get_session_key(session.sid, session.tab_key)

        def current() -> bool:
            return (self._sessions.get(session_key) is session and not session.invalidated
                    and session.is_playing and session.phase_count > 1)

        try:
            while current():
                await asyncio.sleep(1.0 / max(session.fps, 1))
                if not current():
                    return

                session.current_phase_index = (session.current_phase_index + 1) % max(session.phase_count, 1)
                await self._emit_phase_event(session)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("4D playback loop failed error_type=%s", type(exc).__name__)
            if not current():
                return
            session.is_playing = False
            session.task = None
            await self._emit_session_playback_state(session)

    async def start(
        self, sid: str, payload: FourDPlaybackStartRequest, *, workspace_id: str | None = None,
    ) -> None:
        key = self._get_session_key(sid, payload.tab_key)
        root, separator, kind = payload.tab_key.rpartition("::")
        embedded_id = root if separator and kind == "4D" and root else None
        explicit = "source_series_id" in payload.model_fields_set
        source_id = payload.source_series_id if explicit else embedded_id
        session = FourDPlaybackSession(
            sid=sid, tab_key=payload.tab_key, workspace_id=workspace_id, source_id=source_id,
            loop=asyncio.get_running_loop(), phase_count=_normalize_phase_count(payload.phase_count),
            fps=_normalize_fps(payload.fps),
            current_phase_index=_normalize_phase_index(payload.phase_index, payload.phase_count),
            is_playing=payload.phase_count > 1,
        )
        with self._index_lock:
            previous = self._sessions.get(key)
            self._sessions[key] = session
        if previous is not None:
            self._cancel_session_task(previous)
        if explicit and (not workspace_id or not source_id or (embedded_id and embedded_id != source_id)):
            await self._stop_invalidated(session, conflict=False)
            return
        if workspace_id and source_id:
            # Subscribe before checking so a publication during validation
            # cannot be missed. Do not touch the registry on timer ticks.
            from app.services.series_registry import series_registry

            blocked = await asyncio.to_thread(series_registry.phase_source_conflicted, workspace_id, source_id)
            if self._sessions.get(key) is not session:
                return
            if blocked or session.invalidated:
                await self._stop_invalidated(session)
                return
            if explicit and blocked is None:
                await self._stop_invalidated(session, conflict=False)
                return
        if session.is_playing:
            session.task = asyncio.create_task(self._run_playback_loop(session))

        await self._emit_session_playback_state(session)

    async def stop(self, sid: str, payload: FourDPlaybackStopRequest) -> None:
        session = self._sessions.get(self._get_session_key(sid, payload.tab_key))
        if session is None:
            await self._emit_playback_state_event(sid, payload.tab_key, is_playing=False)
            return

        self._cancel_session_task(session)
        session.is_playing = False
        await self._emit_session_playback_state(session)

    async def update_fps(self, sid: str, payload: FourDPlaybackFpsRequest) -> None:
        session = self._sessions.get(self._get_session_key(sid, payload.tab_key))
        if session is None:
            return

        session.fps = _normalize_fps(payload.fps)
        if session.is_playing and session.task is None:
            return
        await self._emit_session_playback_state(session)

    async def unbind_sid(self, sid: str) -> None:
        with self._index_lock:
            for session_key, session in list(self._sessions.items()):
                if session.sid != sid:
                    continue
                self._cancel_session_task(session)
                self._sessions.pop(session_key, None)


four_d_playback_hub = FourDPlaybackHub()
