from __future__ import annotations

import asyncio
from concurrent.futures import Future
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from time import monotonic
from uuid import uuid4
from weakref import WeakValueDictionary

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from app.core.logging import get_logger
from app.core.workspace import DEFAULT_WORKSPACE_ID, normalize_workspace_id

logger = get_logger(__name__)


@dataclass(slots=True)
class _Lease:
    session: bool
    active: int = 0
    idle_since: float = 0
    releasing: Future | None = None
    epoch: int = 0


def _registered(workspace_id: str) -> bool:
    """Also preserve registrations created without an HTTP or socket owner."""
    from app.services.series_registry import series_registry
    from app.services.view_registry import view_registry
    from app.services.view_group_registry import view_group_registry

    return bool(series_registry.list_all(workspace_id=workspace_id)
                or view_registry.list_all(workspace_id=workspace_id)
                or view_group_registry.list_all(workspace_id=workspace_id))


class WorkspaceActivityService:
    def __init__(self) -> None:
        self._last_seen_by_workspace: dict[str, datetime] = {}
        self._socket_generations: dict[str, str] = {}
        self._lock = RLock()
        self._release_locks = WeakValueDictionary()
        self._leases: dict[str, _Lease] = {}
        self._request: ContextVar[tuple[str, _Lease, int] | None] = ContextVar("workspace_request", default=None)

    @asynccontextmanager
    async def http_request(self, workspace_id: str, *, session: bool | None):
        # Capture before reading the body. FastAPI copies this context into
        # synchronous handlers, including the registration and job routes.
        admission = await self._acquire(workspace_id, session=session)
        token = self._request.set(admission)
        try:
            yield
        finally:
            self._request.reset(token)
            self.leave(admission[0])

    def require_current_request(self, workspace_id: str) -> None:
        admission = self._request.get()
        if admission is not None:
            key, lease, epoch = admission
            if key == workspace_id and lease.epoch != epoch:
                raise HTTPException(409, "Workspace released. Start the request again.")

    async def enter(self, workspace_id: str, *, session: bool | None) -> str:
        key, _, _ = await self._acquire(workspace_id, session=session)
        return key

    async def _acquire(self, workspace_id: str, *, session: bool | None) -> tuple[str, _Lease, int]:
        """Pin from HTTP admission through the final byte, or for a socket's lifetime.

        Only the first, explicitly temporary owner can opt in. A passive image
        request (None) can renew that lease but cannot establish one.
        """
        key = normalize_workspace_id(workspace_id)
        while True:
            with self._lock:
                lease = self._leases.get(key)
                if lease is None:
                    fresh = (session is True and key != DEFAULT_WORKSPACE_ID
                             and key not in self._last_seen_by_workspace)
                    lease = self._leases[key] = _Lease(session=fresh)
                else:
                    fresh = False
                barrier = lease.releasing
                if barrier is None:
                    if session is False:
                        lease.session = False
                    lease.active += 1
                    epoch = lease.epoch
                    break
            # The old lifetime has committed to teardown. Never attach a new
            # request to it or hold the lock while waiting for another owner.
            await asyncio.shield(asyncio.wrap_future(barrier))
        if fresh:
            # Registry locks are acquired only outside the lease mutex.
            try:
                occupied = _registered(key)
            except Exception as exc:
                logger.warning("workspace ownership uncertain error_type=%s", type(exc).__name__)
                occupied = True
            if occupied:
                with self._lock:
                    lease.session = False
        return key, lease, epoch

    def leave(self, workspace_id: str) -> None:
        with self._lock:
            lease = self._leases[workspace_id]
            lease.active -= 1
            if not lease.active:
                if not lease.session or workspace_id not in self._last_seen_by_workspace:
                    self._leases.pop(workspace_id)
                else:
                    lease.idle_since = monotonic()

    def protect(self, workspace_id: str, future) -> None:
        """A queued job can outlive its originating HTTP or socket request."""
        with self._lock:
            lease = self._leases.get(workspace_id)
            if lease is None or not lease.session or lease.releasing is not None:
                return
            lease.active += 1
        future.add_done_callback(lambda _: self.leave(workspace_id))

    def collect_idle(self, seconds: int) -> int:
        """Release only expired opt-ins. The existing file lease policy owns disk cleanup."""
        from app.services.local_ai.jobs import has_pending_workspace_job
        from app.services.segmentation.statistics import mask_statistics

        if seconds <= 0:
            return 0
        released = 0
        cutoff = monotonic() - seconds
        with self._lock:
            candidates = tuple(self._leases.items())
        for key, lease in candidates:
            with self._lock:
                if (self._leases.get(key) is not lease or not lease.session or lease.active
                        or lease.releasing is not None or lease.idle_since > cutoff):
                    continue
                barrier = lease.releasing = Future()
            done = False
            try:
                if has_pending_workspace_job(key) or mask_statistics.workspace_busy(key):
                    continue
                self.release(key)
                released += 1
                done = True
            except Exception as exc:
                logger.error("session release failed error_type=%s", type(exc).__name__)
            finally:
                with self._lock:
                    if done:
                        self._leases.pop(key)
                    else:
                        lease.releasing = None
                        lease.idle_since = monotonic()
                barrier.set_result(None)
        return released

    async def reap(self, stop: asyncio.Event, seconds: int) -> None:
        if seconds <= 0:
            return
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=min(60, seconds))
            except TimeoutError:
                await run_in_threadpool(self.collect_idle, seconds)

    def touch(self, workspace_id: str) -> str:
        normalized_workspace_id = normalize_workspace_id(workspace_id)
        with self._lock:
            self.require_current_request(normalized_workspace_id)
            self._last_seen_by_workspace[normalized_workspace_id] = datetime.now(timezone.utc)
        return normalized_workspace_id

    def socket_generation(self, workspace_id: str) -> str:
        """Opaque reconnect hint for the live workspace. Never an access credential."""
        with self._lock:
            key = self.touch(workspace_id)
            if key not in self._socket_generations:
                self._socket_generations[key] = uuid4().hex
            return self._socket_generations[key]

    def release(self, workspace_id: str) -> dict[str, object]:
        normalized_workspace_id = normalize_workspace_id(workspace_id)
        with self._lock:
            release_lock = self._release_locks.setdefault(normalized_workspace_id, RLock())
        # Serialize releases of this workspace, never unrelated workspace work.
        with release_lock:
            # An explicit release can race a slow POST or a socket reconnect.
            # Retire admissions in progress and let new ones wait for teardown.
            # The idle collector already owns its own barrier.
            barrier = None
            with self._lock:
                self.require_current_request(normalized_workspace_id)
                lease = self._leases.get(normalized_workspace_id)
                if lease is not None and lease.releasing is None:
                    lease.epoch += 1
                    lease.active += 1
                    barrier = lease.releasing = Future()
            try:
                return self._release(normalized_workspace_id)
            finally:
                if barrier is not None:
                    with self._lock:
                        lease.releasing = None
                        self.leave(normalized_workspace_id)
                    barrier.set_result(None)

    def _release(self, normalized_workspace_id: str) -> dict[str, object]:
        from app.services.dicom_deidentify_job_service import dicom_deidentify_job_service
        from app.services.dicom_tag_job_service import dicom_tag_job_service
        from app.services.pacs_dimse_job_service import pacs_dimse_download_job_service
        from app.services.pacs_wado_job_service import pacs_wado_download_job_service
        from app.services.segmentation.store import segmentation_store
        from app.services.series_registry import series_registry
        from app.services.view_group_registry import view_group_registry
        from app.services.view_registry import view_registry
        from app.services.viewer_service import viewer_service
        from app.sockets.runtime import view_socket_hub
        from app.services.local_ai.jobs import release_local_ai_workspace
        from app.services.segmentation.sampling import mask_sampling

        # Invalidate the old epoch before joins; reopen only after all teardown
        # succeeds. No authorization/registry locks span waits or joins.
        with mask_sampling.release(normalized_workspace_id), release_local_ai_workspace(normalized_workspace_id):
            # PACS validates the live job and registers the whole batch under
            # this same workspace guard. A publisher already past validation
            # finishes before we clear its sources. Later arrivals find no job.
            with segmentation_store.publication_guard(normalized_workspace_id):
                pacs_dimse_download_job_service.clear(normalized_workspace_id)
                pacs_wado_download_job_service.clear(normalized_workspace_id)
            workspace_views = view_registry.list_all(workspace_id=normalized_workspace_id)
            released_view_count = 0
            for view in workspace_views:
                try:
                    view_socket_hub.close_view(view.view_id)
                    viewer_service.close_view_by_id(view.view_id, workspace_id=normalized_workspace_id)
                    released_view_count += 1
                except Exception:
                    continue
            view_group_registry.delete_workspace(normalized_workspace_id)
            series_registry.clear(workspace_id=normalized_workspace_id)
            dicom_tag_job_service.clear(normalized_workspace_id)
            dicom_deidentify_job_service.clear(normalized_workspace_id)
            segmentation_store.release(normalized_workspace_id)
            with self._lock:
                self._last_seen_by_workspace.pop(normalized_workspace_id, None)
                self._socket_generations.pop(normalized_workspace_id, None)
        return {
            "workspaceId": normalized_workspace_id,
            "releasedViewCount": released_view_count,
        }

    def stats(self, workspace_id: str) -> dict[str, object]:
        normalized_workspace_id = normalize_workspace_id(workspace_id)
        from app.services.dicom_cache import dicom_cache
        from app.services.series_registry import series_registry
        from app.services.view_group_registry import view_group_registry
        from app.services.view_registry import view_registry
        from app.services.viewer_service import viewer_service

        series = series_registry.list_all(workspace_id=normalized_workspace_id)
        views = view_registry.list_all(workspace_id=normalized_workspace_id)
        groups = view_group_registry.list_all(workspace_id=normalized_workspace_id)
        with self._lock:
            last_seen = self._last_seen_by_workspace.get(normalized_workspace_id)
        return {
            "workspaceId": normalized_workspace_id,
            "lastSeenAt": last_seen.isoformat() if last_seen is not None else None,
            "series": {
                "total": len(series),
                "real": len([item for item in series if not item.is_virtual]),
                "virtual": len([item for item in series if item.is_virtual]),
            },
            "views": {
                "total": len(views),
                "groups": len(groups),
            },
            "cache": {
                "dicom": dicom_cache.stats(),
                "volume": viewer_service.get_volume_cache_stats(),
            },
        }


workspace_activity_service = WorkspaceActivityService()
