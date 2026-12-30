import asyncio
from collections import defaultdict, deque
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from weakref import WeakValueDictionary

import socketio

from app.core.workspace import DEFAULT_WORKSPACE_ID, normalize_workspace_id
from app.core.logging import get_logger
from app.models.viewer import ViewRecord
from app.schemas.view import ViewSetSizeRequest
from app.services.legacy_export_frames import ExportFrame
from app.services.view_reanchor import require_current_revision
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from app.services.slice_service import sample_view
from app.services.volume_rendering.vtk_threading import should_run_3d_view_on_main_thread
from app.services.webrtc_3d_transport import webrtc_3d_transport_manager

MPR_PREVIEW_BATCH_MIN_INTERVAL_SECONDS = 0.08
_RECENT_VIEW_LIMIT = 16
logger = get_logger(__name__)


def build_view_error_payload(exc: Exception) -> dict[str, object]:
    detail = getattr(exc, "detail", str(exc))
    if detail == {"code": "source-changed"}:
        return {"code": "source-changed", "message": "View source changed. Reload the series."}
    return {"message": detail}


def _resolve_mpr_batch_viewport_key(view_id: str) -> str | None:
    try:
        view_type = str(view_registry.get(view_id).view_type).upper()
    except Exception:
        return None
    if view_type == "COR":
        return "mpr-cor"
    if view_type == "SAG":
        return "mpr-sag"
    if view_type in {"MPR", "AX"}:
        return "mpr-ax"
    return None


@dataclass
class RenderRequest:
    image_format: str = "webp"
    fast_preview: bool = False
    fast_preview_full_resolution: bool = False
    metadata_mode: str = "full"
    target_sids: tuple[str, ...] | None = None
    mpr_revision: int | None = None
    render_revision: int | None = None
    interaction_id: str | None = None
    mpr_batch_id: str | None = None
    mpr_batch_viewport_keys: tuple[str, ...] = ()
    mpr_batch_final: bool = False
    view_snapshot: ViewRecord | None = None
    queued_at: float = field(default_factory=perf_counter)
    mip_preview: bool = False


class ViewSocketHub:
    def __init__(self) -> None:
        self._server: socketio.AsyncServer | None = None
        self._view_sids: dict[str, set[str]] = defaultdict(set)
        self._sid_views: dict[str, set[str]] = defaultdict(set)
        self._sid_workspaces: dict[str, str] = {}
        # Only remember recent closures on the connection that actually
        # viewed them. Do not reveal global tombstones to another workspace.
        self._retired_sid_views: dict[str, deque[str]] = {}
        self._numeric_bindings: set[tuple[str, str]] = set()
        # The HTTP background task owns this reservation. A response abandoned
        # before its task runs must not suppress a future reconnect indefinitely.
        self._initial_resizes: WeakValueDictionary[str, ViewSetSizeRequest] = WeakValueDictionary()
        # A silent bind can arrive *after* the first HTTP render has chosen
        # its recipients. Membership alone does not prove it got a frame.
        # None means queued, before the renderer has selected the format.
        # A bool records the selected transport (True for numeric slices).
        self._initial_frames: dict[str, dict[str, bool | None]] = {}
        # The sync HTTP handler runs in a worker. Its replacement must not
        # slip between the socket loop's identity check and removal.
        self._initial_resize_lock = Lock()
        self._binary_emit_locks: dict[str, asyncio.Lock] = {}
        self._render_locks: dict[str, asyncio.Lock] = {}
        self._pending_render_requests: dict[str, dict[str, RenderRequest]] = {}
        self._preview_worker_tasks: dict[str, asyncio.Task[None]] = {}
        self._mpr_preview_worker_tasks: dict[str, asyncio.Task[None]] = {}
        self._last_mpr_preview_batch_started_at: dict[str, float] = {}
        self._mpr_final_preemption_tokens: dict[str, int] = {}
        self._mpr_final_preemption_revisions: dict[str, int] = {}
        self._view_final_render_revisions: dict[str, int] = {}
        self._render_revisions: dict[str, int] = defaultdict(int)
        self._view_active_interaction_ids: dict[str, str] = {}
        # One entry per completed gesture/command, never per move or rendered
        # frame. Keep it across reconnects, only for the life of the 3D view.
        self._retired_volume_interactions: dict[str, set[str]] = {}
        self._mpr_group_active_interaction_ids: dict[str, str] = {}
        self._mpr_group_final_interaction_ids: dict[str, str] = {}
        self._phase_syncs: dict[str, asyncio.Future] = {}
        self._settled_group_drags: dict[str, tuple[str, str]] = {}
        self._last_preview_emitted_at: dict[str, float] = {}
        self._delayed_final_render_tasks: dict[str, asyncio.Task[None]] = {}
        self._closed_view_ids: set[str] = set()
        self._dropped_preview_counts: dict[str, int] = defaultdict(int)

    def attach_server(self, server: socketio.AsyncServer) -> None:
        self._server = server

    def bind_sid_workspace(self, sid: str, workspace_id: str | None) -> str:
        normalized_workspace_id = normalize_workspace_id(workspace_id)
        if sid in self._sid_workspaces and self._sid_workspaces[sid] != normalized_workspace_id:
            retired = deque(self._sid_views.get(sid, ()), maxlen=_RECENT_VIEW_LIMIT)
            self.unbind_sid(sid)
            self._retired_sid_views[sid] = retired
        self._sid_workspaces[sid] = normalized_workspace_id
        return normalized_workspace_id

    def get_sid_workspace(self, sid: str) -> str:
        return self._sid_workspaces.get(sid, DEFAULT_WORKSPACE_ID)

    def is_retired_view(self, sid: str, workspace_id: str, view_id: str) -> bool:
        return self._sid_workspaces.get(sid) != workspace_id or view_id in self._retired_sid_views.get(sid, ())

    def is_view_bound(self, sid: str, workspace_id: str, view_id: str) -> bool:
        return self._sid_workspaces.get(sid) == workspace_id and sid in self._view_sids.get(view_id, ())

    def bind_view(self, sid: str, view_id: str) -> None:
        if view_id in self._closed_view_ids:
            return
        retired = self._retired_sid_views.get(sid)
        if retired and view_id in retired:
            retired.remove(view_id)
        self._view_sids[view_id].add(sid)
        self._sid_views[sid].add(view_id)

    def get_view_sids(self, view_id: str, target_sids: tuple[str, ...] | None = None) -> tuple[str, ...]:
        return self._resolve_target_sids(view_id, target_sids)

    def reserve_initial_resize(self, request: ViewSetSizeRequest) -> None:
        with self._initial_resize_lock:
            self._initial_resizes[request.view_id] = request

    def release_initial_resize(
        self, request: ViewSetSizeRequest, *, rendering: bool = False,
    ) -> tuple[str, ...] | None:
        with self._initial_resize_lock:
            if self._initial_resizes.get(request.view_id) is request:
                self._initial_resizes.pop(request.view_id, None)
                if rendering:
                    targets = self.get_view_sids(request.view_id)
                    self._initial_frames[request.view_id] = dict.fromkeys(targets)
                    return targets
        return None

    def shares_initial_frame(self, sid: str, view_id: str, *, numeric: bool) -> bool:
        if sid not in self._view_sids.get(view_id, ()):
            return False
        # Before the first HTTP task starts, it will include existing
        # subscribers. Ordinary, already-sized views keep that behaviour.
        frames = self._initial_frames.get(view_id)
        return frames is None or (sid in frames and frames[sid] in (None, numeric))

    @contextmanager
    def socket_first_frame(self, sid: str, view_id: str) -> Iterator[None]:
        # A queued socket size (older clients) or explicit bind can precede
        # the conditional bind on the wire but yield before scheduling pixels.
        frames = self._initial_frames.get(view_id)
        if frames is None or self.shares_initial_frame(sid, view_id, numeric=(sid, view_id) in self._numeric_bindings):
            yield
            return
        frames[sid] = None
        try:
            yield
        except BaseException:
            # Do not suppress a retry after a failed or cancelled resize.
            if frames.get(sid) is None:
                frames.pop(sid, None)
            raise

    def has_initial_resize(self, view_id: str) -> bool:
        with self._initial_resize_lock:
            return view_id in self._initial_resizes

    def set_slice_transport(self, sid: str, view_id: str, enabled: bool) -> None:
        # A late bind can be ignored when the view is already closed.
        if enabled and sid in self.get_view_sids(view_id):
            self._numeric_bindings.add((sid, view_id))
        else:
            self._numeric_bindings.discard((sid, view_id))

    def has_slice_clients(self, view_id: str) -> bool:
        return any(bound_view == view_id for _, bound_view in self._numeric_bindings)

    def _owns_initial_frame(self, sid: str, view_id: str, *, numeric: bool) -> bool:
        # The view's render queue is serial. A replacement bind resets the
        # slot to None until its own render selects a format, even if the
        # client switches back while the old pixels are still in flight.
        frames = self._initial_frames.get(view_id)
        return (
            frames is not None
            and frames.get(sid) is numeric
            and ((sid, view_id) in self._numeric_bindings) == numeric
        )

    def binary_sender(self, sid: str) -> asyncio.Lock | None:
        # Only a connected reader or a current view subscriber can own a
        # sender. A worker completing after unbind_sid must not recreate it.
        if sid not in self._sid_workspaces and sid not in self._sid_views:
            return None
        lock = self._binary_emit_locks.get(sid)
        if lock is None:
            lock = self._binary_emit_locks[sid] = asyncio.Lock()
        return lock

    def owns_binary_sender(self, sid: str, lock: asyncio.Lock) -> bool:
        # A reconnect or a workspace change can reuse the SID but never the lock.
        return self._binary_emit_locks.get(sid) is lock

    async def _check_publication(self, sid: str, view_id: str, revision: int | None) -> None:
        """Revalidate after queueing, not merely when sampling finishes.

        The loader can replace a registered source while another binary
        attachment occupies this connection. Do not block the event loop
        behind a rescan, or pin a publication guard across a network await.
        """
        if revision is None:
            return
        guard = view_registry.publication_guard()

        def wait_until_free():
            with guard:
                pass

        while not guard.acquire(blocking=False):
            await asyncio.to_thread(wait_until_free)
        try:
            require_current_revision(view_id, self.get_sid_workspace(sid), revision)
        finally:
            guard.release()

    async def emit_numeric_slice(
        self, sid: str, frame, *, initial_view_id: str | None = None, bound_view_id: str | None = None,
    ) -> None:
        # Socket.IO binary headers and attachments must not interleave with a
        # concurrent numeric or legacy image response on this connection.
        lock = self.binary_sender(sid)
        if lock is None:
            return
        async with lock:
            if not self.owns_binary_sender(sid, lock):
                return
            if self._server is None:
                return
            # Serializing a numeric plane can overlap a source replacement on
            # a loader thread. Validate the completed message just before handoff.
            message = frame.header.model_dump(by_alias=True), frame.pixels
            revision = getattr(frame, "source_revision", None)
            if revision is not None:
                await self._check_publication(sid, frame.header.view_id, revision)
                if not self.owns_binary_sender(sid, lock):
                    return
            if bound_view_id is not None and (sid, bound_view_id) not in self._numeric_bindings:
                return
            if initial_view_id is not None and not self._owns_initial_frame(sid, initial_view_id, numeric=True):
                return
            if self._server is not None:
                await self._server.emit("slice_result", message, to=sid)

    async def emit_image_update(
        self, server, sid: str, message, *, initial_view_id: str | None = None, bound_view_id: str | None = None,
        source_revision: int | None = None,
    ) -> None:
        lock = self.binary_sender(sid)
        if lock is None:
            return
        async with lock:
            if not self.owns_binary_sender(sid, lock):
                return
            if source_revision is not None:
                await self._check_publication(sid, message[0]["viewId"], source_revision)
                if not self.owns_binary_sender(sid, lock):
                    return
            if bound_view_id is not None and (
                sid not in self._view_sids.get(bound_view_id, ()) or (sid, bound_view_id) in self._numeric_bindings
            ):
                return
            if initial_view_id is not None and not self._owns_initial_frame(sid, initial_view_id, numeric=False):
                return
            await server.emit("image_update", message, to=sid)

    def unbind_sid(self, sid: str) -> None:
        self._numeric_bindings = {item for item in self._numeric_bindings if item[0] != sid}
        self._binary_emit_locks.pop(sid, None)
        self._sid_workspaces.pop(sid, None)
        self._retired_sid_views.pop(sid, None)
        view_ids = self._sid_views.pop(sid, set())
        for queue_key, pending in tuple(self._pending_render_requests.items()):
            for view_id in view_ids.intersection(pending):
                request = pending[view_id]
                if request.target_sids is None:
                    continue
                request.target_sids = tuple(target for target in request.target_sids if target != sid)
                if not request.target_sids:
                    pending.pop(view_id)
            if not pending:
                self._pending_render_requests.pop(queue_key)
        for view_id in view_ids:
            if (frames := self._initial_frames.get(view_id)) is not None:
                frames.pop(sid, None)
            sids = self._view_sids.get(view_id)
            if sids is None:
                continue
            sids.discard(sid)
            if not sids:
                self._view_sids.pop(view_id, None)

    def unbind_view(self, view_id: str) -> None:
        with self._initial_resize_lock:
            self._initial_resizes.pop(view_id, None)
            self._initial_frames.pop(view_id, None)
        self._numeric_bindings = {item for item in self._numeric_bindings if item[1] != view_id}
        webrtc_3d_transport_manager.schedule_close_view(view_id)
        sids = self._view_sids.pop(view_id, set())
        for sid in sids:
            views = self._sid_views.get(sid)
            if views is None:
                continue
            views.discard(view_id)
            if not views:
                self._sid_views.pop(sid, None)
        for queue_key in tuple(self._pending_render_requests.keys()):
            pending_requests = self._pending_render_requests[queue_key]
            pending_requests.pop(view_id, None)
            if not pending_requests:
                self._pending_render_requests.pop(queue_key, None)
        view_queue_key = f"view:{view_id}"
        self._render_locks.pop(view_queue_key, None)
        self._view_final_render_revisions.pop(view_id, None)
        self._view_active_interaction_ids.pop(view_id, None)
        for key, (owner, _) in tuple(self._settled_group_drags.items()):
            if owner == view_id:
                self._settled_group_drags.pop(key, None)
        self._retired_volume_interactions.pop(view_id, None)
        self._last_preview_emitted_at.pop(view_id, None)
        preview_task = self._preview_worker_tasks.pop(view_queue_key, None)
        if preview_task is not None and not preview_task.done():
            preview_task.cancel()
        self._cancel_delayed_final_render(view_id)

    def close_view(self, view_id: str) -> None:
        if not view_id:
            return
        for sid in self._view_sids.get(view_id, ()):
            self._retired_sid_views.setdefault(sid, deque(maxlen=_RECENT_VIEW_LIMIT)).append(view_id)
        self._closed_view_ids.add(view_id)
        self._dropped_preview_counts.pop(view_id, None)
        self.unbind_view(view_id)

    def is_view_closed(self, view_id: str) -> bool:
        return view_id in self._closed_view_ids

    def _get_render_lock(self, queue_key: str) -> asyncio.Lock:
        lock = self._render_locks.get(queue_key)
        if lock is None:
            lock = asyncio.Lock()
            self._render_locks[queue_key] = lock
        return lock

    @staticmethod
    def _resolve_render_queue_key(view_id: str) -> str:
        try:
            view = view_registry.get(view_id)
        except Exception:
            return f"view:{view_id}"
        if view.view_group is not None and str(view.view_group.group_type).lower() in {"mpr", "fusion"}:
            return f"mpr-group:{view.view_group.group_id}"
        return f"view:{view_id}"

    @staticmethod
    def _should_render_on_main_thread(view_id: str) -> bool:
        try:
            view = view_registry.get(view_id)
        except Exception:
            return False
        view_type = getattr(view, "view_type", None)
        return should_run_3d_view_on_main_thread(view_type) if view_type is not None else False

    @staticmethod
    def _is_mpr_group_queue(queue_key: str) -> bool:
        return queue_key.startswith("mpr-group:")

    @staticmethod
    def _is_preview_render_request(request: RenderRequest) -> bool:
        return request.image_format == "jpeg" or request.fast_preview

    @staticmethod
    def _is_final_render_request(request: RenderRequest) -> bool:
        return request.image_format in {"png", "webp"} and not request.fast_preview

    @classmethod
    def _is_preview_render_batch(cls, request_batch: dict[str, RenderRequest]) -> bool:
        return bool(request_batch) and all(cls._is_preview_render_request(request) for request in request_batch.values())

    @classmethod
    def _has_final_render_request(cls, request_batch: dict[str, RenderRequest] | None) -> bool:
        return bool(request_batch) and any(cls._is_final_render_request(request) for request in request_batch.values())

    @staticmethod
    def _merge_render_request(current: RenderRequest, incoming: RenderRequest) -> RenderRequest:
        if current.target_sids is None or incoming.target_sids is None:
            target_sids = None
        else:
            target_sids = tuple(dict.fromkeys((*current.target_sids, *incoming.target_sids)))

        current_is_final = ViewSocketHub._is_final_render_request(current)
        incoming_is_final = ViewSocketHub._is_final_render_request(incoming)
        incoming_is_newer = (
            current.mpr_revision is not None
            and incoming.mpr_revision is not None
            and int(incoming.mpr_revision) > int(current.mpr_revision)
        )
        if current_is_final and not incoming_is_final and not incoming_is_newer:
            chosen = current
        else:
            chosen = incoming

        return RenderRequest(
            image_format=chosen.image_format,
            fast_preview=chosen.fast_preview,
            fast_preview_full_resolution=chosen.fast_preview_full_resolution,
            metadata_mode=chosen.metadata_mode,
            target_sids=target_sids,
            mpr_revision=chosen.mpr_revision
            if chosen.mpr_revision is not None
            else ViewSocketHub._choose_render_mpr_revision(current.mpr_revision, incoming.mpr_revision),
            render_revision=chosen.render_revision,
            interaction_id=chosen.interaction_id,
            mpr_batch_id=chosen.mpr_batch_id,
            mpr_batch_viewport_keys=chosen.mpr_batch_viewport_keys,
            mpr_batch_final=chosen.mpr_batch_final,
            view_snapshot=chosen.view_snapshot,
            queued_at=chosen.queued_at,
            mip_preview=chosen.mip_preview,
        )

    def next_render_revision(self, view_id: str) -> int:
        self._render_revisions[view_id] += 1
        return self._render_revisions[view_id]

    @staticmethod
    def _capture_view_snapshot(view_id: str) -> ViewRecord | None:
        try:
            return viewer_service.snapshot_view_by_id_for_render(view_id)
        except Exception:
            return None

    def _cancel_delayed_final_render(self, view_id: str) -> None:
        task = self._delayed_final_render_tasks.pop(view_id, None)
        if task is not None and not task.done():
            task.cancel()

    def volume_interaction_retired(self, view_id: str, interaction_id: str | None) -> bool:
        return bool(interaction_id) and interaction_id in self._retired_volume_interactions.get(view_id, ())

    def accept_volume_interaction(
        self, view_id: str, interaction_id: str | None, *, begin: bool, end: bool,
    ) -> bool:
        """Gate camera mutations separately from delivery of a drag's final still."""
        active = self._view_active_interaction_ids.get(view_id)
        retired = self._retired_volume_interactions.setdefault(view_id, set())
        if self.volume_interaction_retired(view_id, interaction_id):
            return False
        if not begin and interaction_id and active is not None and interaction_id != active:
            return False
        if begin:
            if active and active != interaction_id:
                retired.add(active)
            if interaction_id:
                self.mark_view_interaction(view_id, interaction_id)
            elif active:
                # Untagged web buttons must also supersede tagged drags. Never
                # invent an interactionId for the client.
                self._view_active_interaction_ids[view_id] = ""
                self._cancel_delayed_final_render(view_id)
        if end and interaction_id:
            # No further input for this ID, but the delayed final may still
            # publish until the next gesture or standalone command arrives.
            retired.add(interaction_id)
        return True

    def reserve_phase_sync(self, view_id: str, reply: asyncio.Future) -> None:
        # A phase command has an acknowledgement but no drag-start event.
        # Do not displace the last usable gesture until the source check passes.
        key = self._resolve_render_queue_key(view_id)
        self._phase_syncs[key] = reply

        def release(completed: asyncio.Future) -> None:
            if self._phase_syncs.get(key) is completed:
                del self._phase_syncs[key]

        reply.add_done_callback(release)

    def phase_sync_current(self, view_id: str, reply: asyncio.Future) -> bool:
        return not reply.done() and self._phase_syncs.get(self._resolve_render_queue_key(view_id)) is reply

    def mark_view_interaction(
        self, view_id: str, interaction_id: str | None, *, keep_settled: bool = False,
    ) -> None:
        if not interaction_id:
            return
        normalized_interaction_id = str(interaction_id)
        self._view_active_interaction_ids[view_id] = normalized_interaction_id
        self._cancel_delayed_final_render(view_id)
        queue_key = self._resolve_render_queue_key(view_id)
        if self._is_mpr_group_queue(queue_key):
            self._phase_syncs.pop(queue_key, None)
            if not keep_settled:
                self._settled_group_drags.pop(queue_key, None)
            self._mpr_group_active_interaction_ids[queue_key] = normalized_interaction_id
            if self._mpr_group_final_interaction_ids.get(queue_key) != normalized_interaction_id:
                self._mpr_group_final_interaction_ids.pop(queue_key, None)
        pending_requests = self._pending_render_requests.get(queue_key)
        if not pending_requests:
            return
        pending_request = pending_requests.get(view_id)
        if (pending_request is not None and pending_request.interaction_id != normalized_interaction_id
                and not self._is_settled_group_drag(queue_key, view_id, pending_request)):
            pending_requests.pop(view_id, None)
        if not pending_requests:
            self._pending_render_requests.pop(queue_key, None)

    def accept_linked_drag(
        self, view_id: str, interaction_id: str | None, *, begin: bool, end: bool,
    ) -> bool:
        # MPR window and fusion drags each control a whole render group.
        # Reject stale tails before they mutate shared values.
        if not interaction_id:
            return True
        key = self._resolve_render_queue_key(view_id)
        if self._mpr_group_final_interaction_ids.get(key) == interaction_id:
            return False
        if begin:
            # Pressing down dispatches no frame. Keep the previous drop
            # deliverable until a newer revision actually covers it.
            self.mark_view_interaction(view_id, interaction_id, keep_settled=True)
            return True
        if (self._view_active_interaction_ids.get(view_id) != interaction_id
                or self._mpr_group_active_interaction_ids.get(key) != interaction_id):
            return False
        if end:
            self.mark_mpr_interaction_final(view_id, interaction_id)
            self._settled_group_drags[key] = (view_id, interaction_id)
        return True

    def _is_settled_group_drag(self, key: str, view_id: str, request: RenderRequest) -> bool:
        # One-pane MPR transforms do not refresh their siblings. A new
        # fusion gesture may also end without changing the display.
        settled = self._settled_group_drags.get(key)
        return bool(settled and request.interaction_id == settled[1]
                    and self._is_final_render_request(request)
                    and request.render_revision is not None
                    and request.render_revision >= self._view_final_render_revisions.get(view_id, -1)
                    and request.mpr_revision is not None
                    and request.mpr_revision >= self._mpr_final_preemption_revisions.get(key, -1))

    def mark_mpr_interaction_final(self, view_id: str, interaction_id: str | None) -> None:
        if not interaction_id:
            return
        self.mark_view_interaction(view_id, interaction_id)
        queue_key = self._resolve_render_queue_key(view_id)
        if not self._is_mpr_group_queue(queue_key):
            return
        self._mpr_group_final_interaction_ids[queue_key] = str(interaction_id)
        self._mark_mpr_final_preemption(queue_key)
        self._discard_pending_preview_requests(queue_key)

    def adaptive_final_render_delay(
        self,
        view_id: str,
        *,
        target_preview_spacing_seconds: float,
        minimum_delay_seconds: float,
    ) -> float:
        target = max(0.0, float(target_preview_spacing_seconds))
        minimum = max(0.0, min(float(minimum_delay_seconds), target))
        last_preview_at = self._last_preview_emitted_at.get(view_id)
        if last_preview_at is None:
            return minimum
        elapsed = max(0.0, perf_counter() - last_preview_at)
        return max(minimum, min(target, target - elapsed))

    def make_render_request(
        self,
        view_id: str,
        *,
        image_format: str = "webp",
        fast_preview: bool = False,
        fast_preview_full_resolution: bool = False,
        metadata_mode: str = "full",
        target_sids: tuple[str, ...] | None = None,
        mpr_revision: int | None = None,
        render_revision: int | None = None,
        interaction_id: str | None = None,
        mpr_batch_id: str | None = None,
        mpr_batch_viewport_keys: tuple[str, ...] = (),
        mpr_batch_final: bool = False,
    ) -> RenderRequest:
        return RenderRequest(
            image_format=image_format,
            fast_preview=fast_preview,
            fast_preview_full_resolution=fast_preview_full_resolution,
            metadata_mode=metadata_mode,
            target_sids=target_sids,
            mpr_revision=mpr_revision,
            render_revision=render_revision if render_revision is not None else self.next_render_revision(view_id),
            interaction_id=interaction_id,
            mpr_batch_id=mpr_batch_id,
            mpr_batch_viewport_keys=mpr_batch_viewport_keys,
            mpr_batch_final=mpr_batch_final,
            view_snapshot=self._capture_view_snapshot(view_id),
        )

    @staticmethod
    def _choose_render_mpr_revision(current: int | None, incoming: int | None) -> int | None:
        if current is None:
            return incoming
        if incoming is None:
            return current
        return max(int(current), int(incoming))

    def _queue_pending_render(self, queue_key: str, view_id: str, incoming_request: RenderRequest) -> None:
        if self.is_view_closed(view_id):
            return
        if (
            self._is_stale_preview_after_final(queue_key, view_id, incoming_request)
            or self._is_stale_interaction_request(view_id, incoming_request)
        ):
            self._record_dropped_preview(view_id, incoming_request)
            return
        pending_requests = self._pending_render_requests.setdefault(queue_key, {})
        current_request = pending_requests.get(view_id)
        if current_request is not None:
            if self._is_preview_render_request(current_request):
                self._record_dropped_preview(view_id, current_request)
            elif self._is_preview_render_request(incoming_request):
                self._record_dropped_preview(view_id, incoming_request)
        pending_requests[view_id] = (
            incoming_request
            if current_request is None
            else self._merge_render_request(current_request, incoming_request)
        )

    def _pop_pending_render_batch(self, queue_key: str) -> dict[str, RenderRequest]:
        return self._pending_render_requests.pop(queue_key, {})

    async def _coalesce_mpr_preview_batch(
        self,
        queue_key: str,
        request_batch: dict[str, RenderRequest],
    ) -> dict[str, RenderRequest]:
        if not self._is_mpr_group_queue(queue_key) or not self._is_preview_render_batch(request_batch):
            return request_batch

        request_batch = {
            view_id: request
            for view_id, request in request_batch.items()
            if not self._is_stale_preview_after_final(queue_key, view_id, request)
        }
        if not request_batch:
            return {}

        preemption_token = self._mpr_final_preemption_tokens.get(queue_key, 0)
        latest_pending_batch = self._pending_render_requests.get(queue_key)
        if self._has_final_render_request(latest_pending_batch):
            return self._pop_pending_render_batch(queue_key)

        last_started_at = self._last_mpr_preview_batch_started_at.get(queue_key)
        if last_started_at is not None:
            elapsed_seconds = perf_counter() - last_started_at
            delay_seconds = MPR_PREVIEW_BATCH_MIN_INTERVAL_SECONDS - elapsed_seconds
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

        if self._mpr_final_preemption_tokens.get(queue_key, 0) != preemption_token:
            return {}

        latest_pending_batch = self._pending_render_requests.get(queue_key)
        if latest_pending_batch:
            request_batch = self._pop_pending_render_batch(queue_key)

        self._last_mpr_preview_batch_started_at[queue_key] = perf_counter()
        return request_batch

    def _pop_sibling_pending_render_batch(
        self,
        queue_key: str,
        current_batch: dict[str, RenderRequest],
    ) -> dict[str, RenderRequest]:
        pending_requests = self._pending_render_requests.get(queue_key)
        if not pending_requests:
            return {}

        sibling_batch: dict[str, RenderRequest] = {}
        for pending_view_id in tuple(pending_requests.keys()):
            if pending_view_id in current_batch:
                continue
            sibling_batch[pending_view_id] = pending_requests.pop(pending_view_id)

        if not pending_requests:
            self._pending_render_requests.pop(queue_key, None)
        return sibling_batch

    def _discard_pending_preview_requests(self, queue_key: str) -> None:
        pending_requests = self._pending_render_requests.get(queue_key)
        if not pending_requests:
            return

        for pending_view_id, pending_request in tuple(pending_requests.items()):
            if self._is_preview_render_request(pending_request):
                pending_requests.pop(pending_view_id, None)
                self._record_dropped_preview(pending_view_id, pending_request)

        if not pending_requests:
            self._pending_render_requests.pop(queue_key, None)

    def _record_dropped_preview(self, view_id: str, request: RenderRequest) -> None:
        if self._is_preview_render_request(request):
            self._dropped_preview_counts[view_id] += 1

    def _replace_pending_preview_batch(self, queue_key: str, request_batch: dict[str, RenderRequest]) -> bool:
        self._discard_pending_preview_requests(queue_key)
        if self._has_final_render_request(self._pending_render_requests.get(queue_key)):
            return False
        for view_id, request in tuple(request_batch.items()):
            if self._is_stale_preview_after_final(queue_key, view_id, request):
                request_batch.pop(view_id, None)
                continue
            self._queue_pending_render(queue_key, view_id, request)
        return bool(request_batch)

    def _cancel_mpr_preview_worker(self, queue_key: str) -> None:
        task = self._mpr_preview_worker_tasks.pop(queue_key, None)
        if task is not None and not task.done():
            task.cancel()

    def _cancel_preview_worker(self, queue_key: str) -> None:
        task = self._preview_worker_tasks.pop(queue_key, None)
        if task is not None and not task.done():
            task.cancel()

    def _ensure_mpr_preview_worker(self, queue_key: str) -> None:
        task = self._mpr_preview_worker_tasks.get(queue_key)
        if task is not None and not task.done():
            return
        self._mpr_preview_worker_tasks[queue_key] = asyncio.create_task(self._run_mpr_preview_worker(queue_key))

    def _ensure_preview_worker(self, queue_key: str) -> None:
        task = self._preview_worker_tasks.get(queue_key)
        if task is not None and not task.done():
            return
        self._preview_worker_tasks[queue_key] = asyncio.create_task(self._run_preview_worker(queue_key))

    def _mark_mpr_final_preemption(self, queue_key: str) -> None:
        if not self._is_mpr_group_queue(queue_key):
            return
        self._mpr_final_preemption_tokens[queue_key] = self._mpr_final_preemption_tokens.get(queue_key, 0) + 1

    def _remember_mpr_final_revision(self, queue_key: str, request: RenderRequest) -> None:
        if not self._is_mpr_group_queue(queue_key) or request.mpr_revision is None:
            return
        self._mpr_final_preemption_revisions[queue_key] = max(
            int(request.mpr_revision),
            self._mpr_final_preemption_revisions.get(queue_key, -1),
        )

    def _remember_view_final_revision(self, view_id: str, request: RenderRequest) -> None:
        if request.render_revision is None:
            return
        self._view_final_render_revisions[view_id] = max(
            int(request.render_revision),
            self._view_final_render_revisions.get(view_id, -1),
        )

    def _is_stale_mpr_preview_after_final(self, queue_key: str, request: RenderRequest) -> bool:
        if not self._is_mpr_group_queue(queue_key) or not self._is_preview_render_request(request):
            return False
        final_revision = self._mpr_final_preemption_revisions.get(queue_key)
        if final_revision is None or request.mpr_revision is None:
            return False
        request_revision = int(request.mpr_revision)
        final_revision_value = int(final_revision)
        # A change of window does not resample the MPR plane. Equal geometry
        # can still carry new pixels, but only during the current window drag.
        if (request_revision == final_revision_value and request.metadata_mode == "mpr-pixel-preview"
                and request.interaction_id and request.interaction_id == self._mpr_group_active_interaction_ids.get(queue_key)
                and request.interaction_id != self._mpr_group_final_interaction_ids.get(queue_key)):
            return False
        return request_revision <= final_revision_value

    def _is_stale_view_preview_after_final(self, view_id: str, request: RenderRequest) -> bool:
        if not self._is_preview_render_request(request) or request.render_revision is None:
            return False
        final_revision = self._view_final_render_revisions.get(view_id)
        if final_revision is None:
            return False
        return int(request.render_revision) < int(final_revision)

    def _is_stale_preview_after_final(self, queue_key: str, view_id: str, request: RenderRequest) -> bool:
        return (
            self._is_stale_mpr_preview_after_final(queue_key, request)
            or self._is_stale_view_preview_after_final(view_id, request)
        )

    def _is_stale_interaction_request(self, view_id: str, request: RenderRequest) -> bool:
        if request.interaction_id is None:
            return False
        queue_key = self._resolve_render_queue_key(view_id)
        if self._is_settled_group_drag(queue_key, view_id, request):
            return False
        active_interaction_id = self._mpr_group_active_interaction_ids.get(queue_key)
        if active_interaction_id is None:
            active_interaction_id = self._view_active_interaction_ids.get(view_id)
        return active_interaction_id is not None and request.interaction_id != active_interaction_id

    def _is_preview_after_interaction_end(self, view_id: str, request: RenderRequest) -> bool:
        if not self._is_preview_render_request(request) or request.interaction_id is None:
            return False
        queue_key = self._resolve_render_queue_key(view_id)
        return self._mpr_group_final_interaction_ids.get(queue_key) == request.interaction_id

    def _resolve_target_sids(self, view_id: str, target_sids: tuple[str, ...] | None) -> tuple[str, ...]:
        if self.is_view_closed(view_id):
            return ()
        if target_sids is not None:
            if view_id in self._initial_frames:
                # A snapshot is an upper bound. A queued frame must not
                # resubscribe a disconnected client as a WebP viewer.
                live = self._view_sids.get(view_id, ())
                return tuple(sid for sid in target_sids if sid in live)
            return target_sids
        return tuple(self._view_sids.get(view_id, ()))

    def _should_suppress_preview_emit(self, view_id: str, request: RenderRequest, preemption_token: int) -> bool:
        if self._is_stale_interaction_request(view_id, request):
            return True
        if self._is_preview_after_interaction_end(view_id, request):
            return True
        if not self._is_preview_render_request(request):
            return False

        queue_key = self._resolve_render_queue_key(view_id)
        if self._is_stale_preview_after_final(queue_key, view_id, request):
            return True
        if not self._is_mpr_group_queue(queue_key):
            return False

        if self._has_final_render_request(self._pending_render_requests.get(queue_key)):
            return True

        return self._mpr_final_preemption_tokens.get(queue_key, 0) != preemption_token

    async def _sleep_until_next_mpr_preview_batch(self, queue_key: str) -> None:
        last_started_at = self._last_mpr_preview_batch_started_at.get(queue_key)
        if last_started_at is None:
            return
        elapsed_seconds = perf_counter() - last_started_at
        delay_seconds = MPR_PREVIEW_BATCH_MIN_INTERVAL_SECONDS - elapsed_seconds
        if delay_seconds > 0:
            await asyncio.sleep(delay_seconds)

    def _filter_stale_preview_batch(
        self,
        queue_key: str,
        request_batch: dict[str, RenderRequest],
    ) -> dict[str, RenderRequest]:
        return {
            view_id: request
            for view_id, request in request_batch.items()
            if not self._is_stale_preview_after_final(queue_key, view_id, request)
            and not self._is_stale_interaction_request(view_id, request)
            and not self._is_preview_after_interaction_end(view_id, request)
        }

    async def _run_mpr_preview_worker(self, queue_key: str) -> None:
        current_task = asyncio.current_task()
        try:
            while True:
                # A final queued behind an active lock owner belongs to that
                # owner. Never take it into a throttle sleep or drop it on preemption.
                if self._has_final_render_request(self._pending_render_requests.get(queue_key)):
                    return
                request_batch = self._pop_pending_render_batch(queue_key)
                request_batch = self._filter_stale_preview_batch(queue_key, request_batch)
                if not request_batch:
                    return

                preemption_token = self._mpr_final_preemption_tokens.get(queue_key, 0)
                await self._sleep_until_next_mpr_preview_batch(queue_key)
                if self._mpr_final_preemption_tokens.get(queue_key, 0) != preemption_token:
                    return

                latest_batch = self._pop_pending_render_batch(queue_key)
                if latest_batch:
                    request_batch = latest_batch
                request_batch = self._filter_stale_preview_batch(queue_key, request_batch)
                if not request_batch:
                    continue

                self._last_mpr_preview_batch_started_at[queue_key] = perf_counter()
                lock = self._get_render_lock(queue_key)
                async with lock:
                    if self._mpr_final_preemption_tokens.get(queue_key, 0) != preemption_token:
                        for view_id, request in request_batch.items():
                            self._record_dropped_preview(view_id, request)
                        return
                    request_batch = self._filter_stale_preview_batch(queue_key, request_batch)
                    if not request_batch:
                        return
                    await asyncio.gather(
                        *(
                            self._emit_render_message_safely(view_id, request)
                            for view_id, request in request_batch.items()
                        )
                    )
                    if self._has_final_render_request(self._pending_render_requests.get(queue_key)):
                        await self._drain_render_batches(queue_key, self._pop_pending_render_batch(queue_key))
        except asyncio.CancelledError:
            return
        finally:
            if self._mpr_preview_worker_tasks.get(queue_key) is current_task:
                self._mpr_preview_worker_tasks.pop(queue_key, None)

    async def _run_preview_worker(self, queue_key: str) -> None:
        current_task = asyncio.current_task()
        try:
            while True:
                request_batch = self._pop_pending_render_batch(queue_key)
                if not request_batch:
                    return
                await asyncio.gather(
                    *(
                        self.emit_render_for_view(
                            view_id,
                            image_format=request.image_format,
                            fast_preview=request.fast_preview,
                            fast_preview_full_resolution=request.fast_preview_full_resolution,
                            metadata_mode=request.metadata_mode,
                            target_sids=request.target_sids,
                            mpr_revision=request.mpr_revision,
                            render_revision=request.render_revision,
                            interaction_id=request.interaction_id,
                        )
                        for view_id, request in request_batch.items()
                    )
                )
        except asyncio.CancelledError:
            return
        finally:
            if self._preview_worker_tasks.get(queue_key) is current_task:
                self._preview_worker_tasks.pop(queue_key, None)

    @staticmethod
    def _resolve_render_intent(request: RenderRequest) -> str:
        if request.metadata_mode in {"stack-pixel-preview", "mpr-pixel-preview"}:
            return "pixel-only"
        if request.metadata_mode in {
            "stack-geometry-preview",
            "stack-zoom-preview",
            "mpr-pan-zoom-preview",
            "mpr-zoom-preview",
            "mpr-crosshair-preview",
            "stack-preview-lite",
            "fusion-zoom-preview",
        }:
            return "geometry-preview"
        if request.metadata_mode in {
            "mpr-segmentation-preview",
            "mpr-model-rotate-preview",
            "fusion-registration-layer-preview",
        }:
            return "overlay-preview"
        if request.fast_preview:
            return "geometry-preview"
        return "full"

    @classmethod
    def build_image_update_payload(cls, result_meta, request: RenderRequest) -> dict[str, object]:
        payload = result_meta.model_dump(by_alias=True)
        payload["fastPreview"] = bool(request.fast_preview)
        payload["fastPreviewFullResolution"] = bool(request.fast_preview_full_resolution)
        payload["metadataMode"] = request.metadata_mode
        payload["renderIntent"] = cls._resolve_render_intent(request)
        if request.render_revision is not None:
            payload["renderRevision"] = int(request.render_revision)
        if request.interaction_id is not None:
            payload["interactionId"] = request.interaction_id
        if request.mpr_batch_id is not None:
            payload["mprBatchId"] = request.mpr_batch_id
            payload["mprBatchViewportKeys"] = list(request.mpr_batch_viewport_keys)
            payload["mprBatchFinal"] = bool(request.mpr_batch_final)

        if request.metadata_mode in {"stack-preview-lite", "stack-pixel-preview"}:
            payload.pop("measurements", None)
            payload.pop("annotations", None)
        elif request.metadata_mode == "mpr-pixel-preview":
            payload.pop("measurements", None)
            payload.pop("annotations", None)
            payload.pop("mprSegmentationOverlay", None)
            payload.pop("mpr_segmentation_overlay", None)
        elif request.metadata_mode in {"mpr-pan-zoom-preview", "mpr-zoom-preview"}:
            payload.pop("cornerInfo", None)
            payload.pop("orientation", None)
        elif request.metadata_mode == "mpr-model-rotate-preview":
            payload.pop("cornerInfo", None)
            payload.pop("orientation", None)
            payload.pop("scaleBar", None)
        elif request.metadata_mode == "mpr-crosshair-preview":
            payload.pop("cornerInfo", None)
            payload.pop("orientation", None)
            payload.pop("scaleBar", None)
            payload.pop("measurements", None)
            payload.pop("annotations", None)
            payload.pop("mprSegmentationOverlay", None)
            payload.pop("mpr_segmentation_overlay", None)
        elif request.metadata_mode == "fusion-registration-layer-preview":
            payload.pop("cornerInfo", None)
            payload.pop("orientation", None)
            payload.pop("scaleBar", None)
            payload.pop("measurements", None)
            payload.pop("annotations", None)
            payload.pop("fusionProjection", None)
        elif request.metadata_mode == "fusion-zoom-preview":
            payload.pop("cornerInfo", None)
            payload.pop("orientation", None)
        return payload

    @staticmethod
    def _build_image_update_payload(result_meta, request: RenderRequest) -> dict[str, object]:
        return ViewSocketHub.build_image_update_payload(result_meta, request)

    @classmethod
    def build_still_payload(cls, view_id, result, request: RenderRequest):
        payload = cls.build_image_update_payload(result.meta, request)
        if (not request.fast_preview and request.metadata_mode == "full"
                and not getattr(result, "extra_image_bytes", None) and result.image_bytes):
            export_bytes = getattr(result, "export_image_bytes", result.image_bytes)
            frame = ExportFrame.from_still(view_id, payload, export_bytes)
            if frame is not None:
                token = view_registry.publish_export_frame(frame)
                if token is not None:
                    payload["exportFrameToken"] = token
        return payload

    async def _emit_progress_message(self, view_id: str, sids: tuple[str, ...], payload: dict[str, object]) -> None:
        if self._server is None or not sids or self.is_view_closed(view_id):
            return

        message = {"viewId": view_id, **payload}
        for sid in sids:
            await self._server.emit("view_progress", message, to=sid)

    @staticmethod
    def _consume_progress_future(future: Future[None]) -> None:
        try:
            future.result()
        except Exception:
            pass

    async def _emit_render_error_message(self, view_id: str, request: RenderRequest, exc: Exception) -> None:
        if self._server is None or self.is_view_closed(view_id):
            return

        sids = self._resolve_target_sids(view_id, request.target_sids)
        if not sids:
            return

        error: dict[str, object] = {
            **build_view_error_payload(exc),
            "viewId": view_id,
        }
        if request.interaction_id is not None:
            error["interactionId"] = request.interaction_id
        if request.mpr_revision is not None:
            error["mprRevision"] = int(request.mpr_revision)
        if request.mpr_batch_id is not None:
            error["mprBatchId"] = request.mpr_batch_id
            error["mprBatchViewportKeys"] = list(request.mpr_batch_viewport_keys)
            error["mprBatchFinal"] = bool(request.mpr_batch_final)
        for sid in sids:
            await self._server.emit("image_error", error, to=sid)
            await self._server.emit("render_error", error, to=sid)

    async def _emit_render_message(self, view_id: str, request: RenderRequest) -> bool:
        if self._server is None or self.is_view_closed(view_id):
            return False

        sids = self._resolve_target_sids(view_id, request.target_sids)
        if not sids:
            return False

        queue_key = self._resolve_render_queue_key(view_id)
        preemption_token = self._mpr_final_preemption_tokens.get(queue_key, 0)
        if self._should_suppress_preview_emit(view_id, request, preemption_token):
            self._record_dropped_preview(view_id, request)
            return False

        bound_sids = set(sids).intersection(self._view_sids.get(view_id, ()))
        numeric_sids = tuple(sid for sid in sids if (sid, view_id) in self._numeric_bindings)
        frames = self._initial_frames.get(view_id)
        initial_view_id = view_id if frames is not None else None
        if frames is not None:
            for sid in sids:
                frames[sid] = (sid, view_id) in self._numeric_bindings
        if numeric_sids:
            snapshot = request.view_snapshot or viewer_service.snapshot_view_by_id_for_render(view_id)
            if not viewer_service._is_3d_view_type(snapshot.view_type):
                frame = await asyncio.to_thread(sample_view, viewer_service, snapshot)
                if self.is_view_closed(view_id) or self._should_suppress_preview_emit(view_id, request, preemption_token):
                    return False
                frame.header.metadata.update({
                    "renderRevision": request.render_revision,
                    "interactionId": request.interaction_id,
                    "mprRevision": request.mpr_revision if request.mpr_revision is not None else frame.header.metadata.get("mprRevision"),
                    "mprBatchId": request.mpr_batch_id,
                    "mprBatchViewportKeys": list(request.mpr_batch_viewport_keys),
                    "mprBatchFinal": request.mpr_batch_final,
                })
                # Without an interaction ID, both slab previews and the final
                # image omit the batch ID. Mark the preview so consumers can
                # show its pixels without committing a transient thickness.
                if request.mip_preview and request.fast_preview:
                    frame.header.metadata["renderIntent"] = self._resolve_render_intent(request)
                for sid in numeric_sids:
                    if (sid, view_id) in self._numeric_bindings:
                        await self.emit_numeric_slice(sid, frame, initial_view_id=initial_view_id, bound_view_id=view_id)
                sids = tuple(sid for sid in sids if sid not in numeric_sids)
                if not sids:
                    return True

        should_emit_progress = not request.fast_preview
        if should_emit_progress:
            await self._emit_progress_message(view_id, sids, {"phase": "queued", "progressPercent": 2})
        loop = asyncio.get_running_loop()

        def progress_callback(payload: dict[str, object]) -> None:
            if self._server is None or not should_emit_progress:
                return
            if self._should_suppress_preview_emit(view_id, request, preemption_token):
                return
            future = asyncio.run_coroutine_threadsafe(
                self._emit_progress_message(view_id, sids, payload),
                loop,
            )
            future.add_done_callback(self._consume_progress_future)

        render_started_at = perf_counter()
        queue_ms = max(0.0, (render_started_at - request.queued_at) * 1000.0)
        webrtc_sids = webrtc_3d_transport_manager.get_active_sids(view_id, sids)
        webp_sids = tuple(sid for sid in sids if sid not in webrtc_sids)
        # WebRTC is the low-latency transport for every interactive 3D preview
        # (rotate, pan, zoom, and future preview operations). Settled frames use
        # a lossless WebP still so video compression cannot soften the final view.
        webrtc_preview_sids = webrtc_sids if request.fast_preview else ()
        webrtc_final_sids = webrtc_sids if not request.fast_preview else ()
        render_kwargs = {
            "image_format": request.image_format,
            "fast_preview": request.fast_preview,
            "fast_preview_full_resolution": request.fast_preview_full_resolution,
            "metadata_mode": request.metadata_mode,
            "progress_callback": progress_callback if should_emit_progress else None,
            "raw_3d_output": bool(webrtc_preview_sids) and not webp_sids,
        }
        if request.view_snapshot is None:
            if self._should_render_on_main_thread(view_id):
                result = viewer_service.render_view_by_id(view_id, **render_kwargs)
            else:
                result = await asyncio.to_thread(viewer_service.render_view_by_id, view_id, **render_kwargs)
        elif self._should_render_on_main_thread(view_id):
            result = viewer_service.render_view_snapshot(request.view_snapshot, **render_kwargs)
        else:
            result = await asyncio.to_thread(viewer_service.render_view_snapshot, request.view_snapshot, **render_kwargs)
        render_ms = (perf_counter() - render_started_at) * 1000.0
        if self.is_view_closed(view_id) or self._should_suppress_preview_emit(view_id, request, preemption_token):
            self._record_dropped_preview(view_id, request)
            return False
        payload = self.build_still_payload(view_id, result, request)
        extra_image_bytes = getattr(result, "extra_image_bytes", None) or {}
        message = (payload, result.image_bytes, extra_image_bytes) if extra_image_bytes else (payload, result.image_bytes)
        source_revision = getattr(result, "source_revision", None)
        emit_started_at = perf_counter()
        for sid in webp_sids:
            if frames is not None and not self._owns_initial_frame(sid, view_id, numeric=False):
                continue
            await self.emit_image_update(
                self._server, sid, message, initial_view_id=initial_view_id,
                bound_view_id=view_id if sid in bound_sids else None, source_revision=source_revision,
            )
        if webrtc_final_sids:
            final_payload = {**payload, "imageTransport": "webp-final"}
            final_message = (
                (final_payload, result.image_bytes, extra_image_bytes)
                if extra_image_bytes
                else (final_payload, result.image_bytes)
            )
            for sid in webrtc_final_sids:
                await self.emit_image_update(self._server, sid, final_message, source_revision=source_revision)
                # The settled still hides the video decoder. Make the next
                # interactive frame independent from the previous VR/surface
                # or clip state before the client reveals video again.
                webrtc_3d_transport_manager.request_keyframe(
                    sid,
                    view_id,
                    burst_frames=2,
                )
        webrtc_publish_ms = 0.0
        raw_image = getattr(result, "raw_image", None)
        if raw_image is not None:
            webrtc_payload = {**payload, "imageTransport": "webrtc",
                              "maskPlane": None, "maskPlaneUnavailable": "webrtc-unconfirmed"}
            for sid in webrtc_preview_sids:
                # Announce the frame before handing it to WebRTC. The client
                # keeps its settled WebP visible until the corresponding video
                # frame is actually presented, preventing stale decoder pixels
                # from flashing after mode or clip changes.
                await self._check_publication(sid, view_id, source_revision)
                await self._server.emit("image_update_metadata", webrtc_payload, to=sid)
                await self._check_publication(sid, view_id, source_revision)
                publish_ms = webrtc_3d_transport_manager.publish(sid, view_id, raw_image)
                if publish_ms is None:
                    continue
                webrtc_publish_ms += publish_ms
        emit_ms = (perf_counter() - emit_started_at) * 1000.0
        dropped_previews = self._dropped_preview_counts.pop(view_id, 0)
        log_method = logger.debug if request.fast_preview else logger.info
        log_method(
            (
                "image pipeline timing view_id=%s revision=%s interaction_id=%s fast_preview=%s "
                "full_resolution=%s format=%s metadata_mode=%s queue_ms=%.1f render_ms=%.1f "
                "socket_send_ms=%.1f bytes=%s sids=%s dropped_previews=%s"
            ),
            view_id,
            request.render_revision,
            request.interaction_id,
            request.fast_preview,
            request.fast_preview_full_resolution,
            request.image_format,
            request.metadata_mode,
            queue_ms,
            render_ms,
            emit_ms,
            len(result.image_bytes),
            len(sids),
            dropped_previews,
        )
        performance_timings = dict(getattr(result, "performance_timings", None) or {})
        if payload.get("render3dMode"):
            performance_timings["socket_send_ms"] = emit_ms
            log_method = logger.debug if request.fast_preview else logger.info
            log_method(
                (
                    "3d pipeline timing view_id=%s mode=%s fast_preview=%s sids=%s bytes=%s "
                    "vtk_render_ms=%.1f gpu_readback_ms=%.1f webp_encode_ms=%.1f "
                    "socket_send_ms=%.1f webrtc_publish_ms=%.1f gpu_ipc_ms=%.1f total_ms=%.1f"
                ),
                view_id,
                payload.get("render3dMode"),
                request.fast_preview,
                len(sids),
                len(result.image_bytes),
                float(performance_timings.get("vtk_render_ms", 0.0)),
                float(performance_timings.get("gpu_readback_ms", 0.0)),
                float(performance_timings.get("webp_encode_ms", 0.0)),
                emit_ms,
                webrtc_publish_ms,
                float(performance_timings.get("ipc_ms", 0.0)),
                (perf_counter() - render_started_at) * 1000.0,
            )
        if request.metadata_mode == "fusion-registration-layer-preview":
            logger.info(
                (
                    "fusion registration preview socket view_id=%s sids=%s render_ms=%.1f "
                    "emit_ms=%.1f total_ms=%.1f primary_bytes=%s extra_pet_bytes=%s"
                ),
                view_id,
                len(sids),
                render_ms,
                emit_ms,
                (perf_counter() - render_started_at) * 1000.0,
                len(result.image_bytes),
                len(extra_image_bytes.get("pet", b"")) if extra_image_bytes else 0,
            )
        if request.fast_preview and payload.get("render3dMode"):
            logger.debug(
                (
                    "3d preview socket timing view_id=%s mode=%s sids=%s "
                    "format=%s metadata_mode=%s render_ms=%.1f emit_ms=%.1f total_ms=%.1f bytes=%s"
                ),
                view_id,
                payload.get("render3dMode"),
                len(sids),
                request.image_format,
                request.metadata_mode,
                render_ms,
                emit_ms,
                (perf_counter() - render_started_at) * 1000.0,
                len(result.image_bytes),
            )
        if should_emit_progress:
            await self._emit_progress_message(view_id, sids, {"phase": "complete", "progressPercent": 100})
        if request.fast_preview:
            self._last_preview_emitted_at[view_id] = perf_counter()
        return True

    async def _emit_render_message_safely(self, view_id: str, request: RenderRequest) -> bool:
        subscribed = frozenset(self._view_sids.get(view_id, ()))
        try:
            return await self._emit_render_message(view_id, request)
        except Exception as exc:
            # Do not clear a replacement subscription after an old render failed.
            if (
                self._is_stale_interaction_request(view_id, request)
                or (request.render_revision or 0) < self._view_final_render_revisions.get(view_id, -1)
            ):
                return False
            live = self._view_sids.get(view_id, ())
            if request.target_sids is None:
                request.target_sids = tuple(subscribed.intersection(live))
            else:
                request.target_sids = tuple(sid for sid in request.target_sids if sid not in subscribed or sid in live)
            await self._emit_render_error_message(view_id, request, exc)
            return False

    async def _drain_render_requests(self, queue_key: str, view_id: str, initial_request: RenderRequest) -> bool:
        return await self._drain_render_batches(queue_key, {view_id: initial_request})

    async def _drain_render_batches(self, queue_key: str, request_batch: dict[str, RenderRequest]) -> bool:
        emitted = False
        while True:
            request_batch.update(self._pop_sibling_pending_render_batch(queue_key, request_batch))
            request_batch = await self._coalesce_mpr_preview_batch(queue_key, request_batch)
            if request_batch:
                results = await asyncio.gather(
                    *(
                        self._emit_render_message_safely(next_view_id, request)
                        for next_view_id, request in request_batch.items()
                    )
                )
                emitted = any(results) or emitted
            request_batch = self._pop_pending_render_batch(queue_key)
            if not request_batch:
                return emitted

    async def _emit_final_render_batch(
        self,
        queue_key: str,
        request_batch: dict[str, RenderRequest],
    ) -> bool:
        request_batch = {
            view_id: request for view_id, request in request_batch.items()
            if not self._is_stale_interaction_request(view_id, request)
        }
        if not request_batch:
            return False
        self._mark_mpr_final_preemption(queue_key)
        for view_id, request in request_batch.items():
            self._remember_view_final_revision(view_id, request)
            self._remember_mpr_final_revision(queue_key, request)
        self._discard_pending_preview_requests(queue_key)
        lock = self._get_render_lock(queue_key)
        # All finals must enter the same ordered queue. Waiting on the lock
        # separately lets a newer one-pane rebind overtake a queued group.
        if lock.locked():
            for view_id, request in request_batch.items():
                self._queue_pending_render(queue_key, view_id, request)
            return False
        async with lock:
            return await self._drain_render_batches(queue_key, request_batch)

    async def schedule_render_batch(
        self,
        view_ids: tuple[str, ...],
        *,
        image_format: str = "webp",
        fast_preview: bool = False,
        fast_preview_full_resolution: bool = False,
        metadata_mode: str = "full",
        target_sids: tuple[str, ...] | None = None,
        mpr_revision: int | None = None,
        interaction_id: str | None = None,
        mpr_batch_id: str | None = None,
        mpr_batch_final: bool = False,
        mip_preview: bool = False,
    ) -> bool:
        if self._server is None:
            return False

        unique_view_ids = tuple(dict.fromkeys(view_ids))
        unique_view_ids = tuple(view_id for view_id in unique_view_ids if not self.is_view_closed(view_id))
        if not unique_view_ids:
            return False

        requests_by_queue: dict[str, dict[str, RenderRequest]] = {}
        mpr_batch_viewport_keys = tuple(
            viewport_key
            for view_id in unique_view_ids
            if (viewport_key := _resolve_mpr_batch_viewport_key(view_id)) is not None
        )
        for view_id in unique_view_ids:
            queue_key = self._resolve_render_queue_key(view_id)
            requests_by_queue.setdefault(queue_key, {})[view_id] = RenderRequest(
                image_format=image_format,
                fast_preview=fast_preview,
                fast_preview_full_resolution=fast_preview_full_resolution,
                metadata_mode=metadata_mode,
                target_sids=target_sids,
                mpr_revision=mpr_revision,
                render_revision=self.next_render_revision(view_id),
                interaction_id=interaction_id,
                mpr_batch_id=mpr_batch_id,
                mpr_batch_viewport_keys=mpr_batch_viewport_keys,
                mpr_batch_final=mpr_batch_final,
                view_snapshot=self._capture_view_snapshot(view_id),
                mip_preview=mip_preview,
            )

        emitted = False
        for queue_key, request_batch in requests_by_queue.items():
            is_mpr_group = self._is_mpr_group_queue(queue_key)
            is_preview_batch = self._is_preview_render_batch(request_batch)
            is_final_batch = all(self._is_final_render_request(request) for request in request_batch.values())

            if is_mpr_group and is_preview_batch:
                request_batch = self._filter_stale_preview_batch(queue_key, request_batch)
                if not request_batch:
                    continue
                if self._replace_pending_preview_batch(queue_key, request_batch):
                    self._ensure_mpr_preview_worker(queue_key)
                continue

            if is_preview_batch:
                request_batch = self._filter_stale_preview_batch(queue_key, request_batch)
                if request_batch and self._replace_pending_preview_batch(queue_key, request_batch):
                    self._ensure_preview_worker(queue_key)
                continue

            if is_mpr_group and is_final_batch:
                emitted = await self._emit_final_render_batch(queue_key, request_batch) or emitted
                continue

            results = await asyncio.gather(
                *(
                    self.emit_render_for_view(
                        view_id,
                        image_format=request.image_format,
                        fast_preview=request.fast_preview,
                        fast_preview_full_resolution=request.fast_preview_full_resolution,
                        metadata_mode=request.metadata_mode,
                        target_sids=request.target_sids,
                        mpr_revision=request.mpr_revision,
                        render_revision=request.render_revision,
                        interaction_id=request.interaction_id,
                        view_snapshot=request.view_snapshot,
                    )
                    for view_id, request in request_batch.items()
                )
            )
            emitted = any(results) or emitted

        return emitted

    async def emit_render_for_view(
        self,
        view_id: str,
        *,
        image_format: str = "webp",
        fast_preview: bool = False,
        fast_preview_full_resolution: bool = False,
        metadata_mode: str = "full",
        target_sids: tuple[str, ...] | None = None,
        mpr_revision: int | None = None,
        render_revision: int | None = None,
        interaction_id: str | None = None,
        view_snapshot: ViewRecord | None = None,
    ) -> bool:
        if self._server is None or self.is_view_closed(view_id):
            return False

        queue_key = self._resolve_render_queue_key(view_id)
        lock = self._get_render_lock(queue_key)
        incoming_request = RenderRequest(
            image_format=image_format,
            fast_preview=fast_preview,
            fast_preview_full_resolution=fast_preview_full_resolution,
            metadata_mode=metadata_mode,
            target_sids=target_sids,
            mpr_revision=mpr_revision,
            render_revision=render_revision if render_revision is not None else self.next_render_revision(view_id),
            interaction_id=interaction_id,
            view_snapshot=view_snapshot or self._capture_view_snapshot(view_id),
        )
        # An obsolete final must not drop a newer preview before being
        # discarded by the post-render check.
        if view_id in self._retired_volume_interactions and self._is_stale_interaction_request(view_id, incoming_request):
            return False
        if self._is_mpr_group_queue(queue_key) and self._is_final_render_request(incoming_request):
            if (
                self._is_stale_interaction_request(view_id, incoming_request)
                or (incoming_request.render_revision or 0) < self._view_final_render_revisions.get(view_id, -1)
            ):
                return False
            self._remember_view_final_revision(view_id, incoming_request)
            self._mark_mpr_final_preemption(queue_key)
            self._remember_mpr_final_revision(queue_key, incoming_request)
            self._discard_pending_preview_requests(queue_key)
        elif self._is_final_render_request(incoming_request):
            self._remember_view_final_revision(view_id, incoming_request)
            self._discard_pending_preview_requests(queue_key)
            # An in-flight preview can own both the lock and the only drain
            # loop for the queued still. The revision check suppresses its
            # obsolete pixels, including when the user releases a 3D drag.
            if not lock.locked():
                self._cancel_preview_worker(queue_key)
        elif self._is_stale_preview_after_final(queue_key, view_id, incoming_request):
            return False
        elif self._is_stale_interaction_request(view_id, incoming_request):
            return False

        if lock.locked():
            self._queue_pending_render(queue_key, view_id, incoming_request)
            return False

        async with lock:
            if self._is_mpr_group_queue(queue_key):
                await asyncio.sleep(0)
            return await self._drain_render_requests(queue_key, view_id, incoming_request)

    def schedule_delayed_final_render_for_view(
        self,
        view_id: str,
        *,
        delay_seconds: float,
        image_format: str = "webp",
        fast_preview_full_resolution: bool = False,
        metadata_mode: str = "full",
        target_sids: tuple[str, ...] | None = None,
        mpr_revision: int | None = None,
        interaction_id: str | None = None,
    ) -> asyncio.Task[None]:
        request = self.make_render_request(
            view_id,
            image_format=image_format,
            fast_preview=False,
            fast_preview_full_resolution=fast_preview_full_resolution,
            metadata_mode=metadata_mode,
            target_sids=target_sids,
            mpr_revision=mpr_revision,
            interaction_id=interaction_id,
        )
        self._cancel_delayed_final_render(view_id)

        async def run_delayed_render() -> None:
            try:
                await asyncio.sleep(max(0.0, float(delay_seconds)))
                if self.is_view_closed(view_id) or self._is_stale_interaction_request(view_id, request):
                    return
                # Once a delayed MPR/fusion still enters the shared queue, it
                # may own a sibling's resize. A new interaction can suppress its
                # old pixels but must not cancel the entire group's drain.
                if self._is_mpr_group_queue(self._resolve_render_queue_key(view_id)):
                    if self._delayed_final_render_tasks.get(view_id) is asyncio.current_task():
                        self._delayed_final_render_tasks.pop(view_id)
                await self.emit_render_for_view(
                    view_id,
                    image_format=request.image_format,
                    fast_preview=False,
                    fast_preview_full_resolution=request.fast_preview_full_resolution,
                    metadata_mode=request.metadata_mode,
                    target_sids=request.target_sids,
                    mpr_revision=request.mpr_revision,
                    render_revision=request.render_revision,
                    interaction_id=request.interaction_id,
                    view_snapshot=request.view_snapshot,
                )
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.error("delayed final render failed error_type=%s", type(exc).__name__)
            finally:
                if self._delayed_final_render_tasks.get(view_id) is task:
                    self._delayed_final_render_tasks.pop(view_id, None)

        task = asyncio.create_task(run_delayed_render())
        self._delayed_final_render_tasks[view_id] = task
        return task

    async def emit_error_for_view(self, view_id: str, message: str) -> bool:
        if self._server is None:
            return False

        sids = tuple(self._view_sids.get(view_id, ()))
        if not sids:
            return False

        error = {"message": message, "viewId": view_id}
        for sid in sids:
            await self._server.emit("image_error", error, to=sid)
            await self._server.emit("render_error", error, to=sid)
        return True


view_socket_hub = ViewSocketHub()
