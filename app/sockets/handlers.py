import asyncio
from collections import deque
from dataclasses import dataclass, field
from weakref import WeakValueDictionary
import socketio
from fastapi import HTTPException
from pydantic import ValidationError

from app.core import (
    DRAG_ACTION_END,
    DRAG_ACTION_MOVE,
    DRAG_ACTION_START,
    VIEW_OP_TYPE_CROSSHAIR,
    VIEW_OP_TYPE_FUSION_CONFIG,
    VIEW_OP_TYPE_FUSION_REGISTRATION,
    VIEW_OP_TYPE_MPR_MIP_CONFIG,
    VIEW_OP_TYPE_MPR_SEGMENTATION,
    VIEW_OP_TYPE_MPR_OBLIQUE,
    VIEW_OP_TYPE_MPR_STATE_SYNC,
    VIEW_OP_TYPE_PAN,
    VIEW_OP_TYPE_PET_CONFIG,
    VIEW_OP_TYPE_PSEUDOCOLOR,
    VIEW_OP_TYPE_RENDER_3D_MODE,
    VIEW_OP_TYPE_RESET,
    VIEW_OP_TYPE_ROTATE_3D,
    VIEW_OP_TYPE_SCROLL,
    VIEW_OP_TYPE_SURFACE_CONFIG,
    VIEW_OP_TYPE_VOLUME_CLIP,
    VIEW_OP_TYPE_VOLUME_CONFIG,
    VIEW_OP_TYPE_VOLUME_PRESET,
    VIEW_OP_TYPE_VOLUME_RENDER_OPTIONS,
    VIEW_OP_TYPE_WINDOW,
    VIEW_OP_TYPE_ZOOM,
)
from app.core.logging import get_logger
from app.services.displayed_frame import DisplayedFrameChanged
from app.services.mpr_intensity import SegmentationIntensityMismatch, require_segmentation_source, require_threshold_domain
from app.services.volume_calibration import BedRemovalUnsupported, SurfaceThresholdOutOfRange
from app.services.fusion_patient_interaction import ManualRegistrationRejected, expired_canvas_drag
from app.schemas.dicom import (
    FourDPlaybackFpsRequest,
    FourDPlaybackStartRequest,
    FourDPlaybackStopRequest,
)
from app.schemas.view import ViewHoverRequest, ViewOperationRequest, ViewSetSizeRequest, normalize_image_format
from app.sockets.four_d_playback import four_d_playback_hub
from app.sockets.runtime import view_socket_hub
from app.services.view_registry import view_registry
from app.services.series_registry import series_registry
from app.services.window_target import WindowSourceChanged, check_window_target
from app.services.viewer_service import viewer_service
from app.services.volume_rendering.vtk_threading import should_run_3d_view_on_main_thread
from app.services.webrtc_3d_transport import (
    get_webrtc_3d_client_config,
    webrtc_3d_transport_manager,
)
from app.services.workspace_activity import workspace_activity_service

logger = get_logger(__name__)

# Scroll deltas and their rendered frames must retain socket arrival order.
# Weak references release idle locks without accumulating closed view IDs.
_scroll_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
_volume_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

# A standalone PET volume also accepts intensity drags. Their images
# supersede camera frames on this view, and vice versa.
_VOLUME_DRAGS = {VIEW_OP_TYPE_ROTATE_3D, VIEW_OP_TYPE_PAN, VIEW_OP_TYPE_ZOOM, VIEW_OP_TYPE_WINDOW}
_VOLUME_COMMANDS = {
    VIEW_OP_TYPE_RENDER_3D_MODE, VIEW_OP_TYPE_RESET, VIEW_OP_TYPE_SURFACE_CONFIG,
    VIEW_OP_TYPE_VOLUME_CLIP, VIEW_OP_TYPE_VOLUME_CONFIG, VIEW_OP_TYPE_VOLUME_PRESET,
    VIEW_OP_TYPE_VOLUME_RENDER_OPTIONS,
}
_VOLUME_OPERATIONS = _VOLUME_DRAGS | _VOLUME_COMMANDS | {VIEW_OP_TYPE_PET_CONFIG}


MPR_LOW_LATENCY_OPERATION_TYPES = {
    VIEW_OP_TYPE_CROSSHAIR,
    VIEW_OP_TYPE_MPR_MIP_CONFIG,
    VIEW_OP_TYPE_MPR_SEGMENTATION,
    VIEW_OP_TYPE_MPR_OBLIQUE,
    VIEW_OP_TYPE_PAN,
    VIEW_OP_TYPE_ROTATE_3D,
    VIEW_OP_TYPE_WINDOW,
    VIEW_OP_TYPE_ZOOM,
}
MPR_CROSSHAIR_STATE_OPERATION_TYPES = {
    VIEW_OP_TYPE_CROSSHAIR,
    VIEW_OP_TYPE_MPR_OBLIQUE,
}
MPR_VIEW_TYPES = {"MPR", "AX", "COR", "SAG"}
STACK_DRAG_VIEW_TYPES = {"Stack", "PET"}
FUSION_VIEW_TYPES = {
    "FusionCTAxial",
    "FusionPETAxial",
    "FusionOverlayAxial",
    "FusionPETCoronalMip",
}
FUSION_LOW_LATENCY_OPERATION_TYPES = {
    VIEW_OP_TYPE_FUSION_CONFIG,
    VIEW_OP_TYPE_FUSION_REGISTRATION,
    VIEW_OP_TYPE_PAN,
    VIEW_OP_TYPE_PSEUDOCOLOR,
    VIEW_OP_TYPE_SCROLL,
    VIEW_OP_TYPE_WINDOW,
    VIEW_OP_TYPE_ZOOM,
}
ROTATE3D_FINAL_RENDER_TARGET_SPACING_SECONDS = 0.05
ROTATE3D_FINAL_RENDER_MIN_DELAY_SECONDS = 0.01
PAN_ZOOM_FINAL_RENDER_TARGET_SPACING_SECONDS = 0.035
PAN_ZOOM_FINAL_RENDER_MIN_DELAY_SECONDS = 0.005
MPR_END_REQUIRES_PENDING_MOVE_TYPES = {
    VIEW_OP_TYPE_PAN,
    VIEW_OP_TYPE_WINDOW,
    VIEW_OP_TYPE_ZOOM,
}


@dataclass
class _QueuedMprOperation:
    payload: ViewOperationRequest
    server: socketio.AsyncServer
    sid: str
    workspace_id: str
    reply: asyncio.Future[dict[str, object]] | None = None


@dataclass
class _MprOperationQueueState:
    pending_start: _QueuedMprOperation | None = None
    pending_move: _QueuedMprOperation | None = None
    pending_end: _QueuedMprOperation | None = None
    completed: deque[_QueuedMprOperation] = field(default_factory=deque)
    registration_switches: int = 0
    sampling_commands: int = 0
    task: asyncio.Task[None] | None = None


_mpr_operation_queues: dict[str, _MprOperationQueueState] = {}
_mpr_crosshair_state_queues: dict[str, _MprOperationQueueState] = {}


def _log_operation_failure(stage: str, exc: Exception, *, count: int = 1) -> None:
    # Raw validation errors and chained decoder exceptions can include input data.
    logger.error("socket %s failed count=%d error_type=%s", stage, count, type(exc.__cause__ or exc).__name__)


def _build_error_payload(exc: Exception) -> dict[str, object]:
    return {"message": getattr(exc, "detail", str(exc))}


def _request_view_id(data: object) -> str | None:
    # Validation may fail before a request model exists. Only echo the
    # caller's own identifier to that socket, including the schema alias.
    if not isinstance(data, dict):
        return None
    value = data.get("viewId", data.get("view_id"))
    return value if isinstance(value, str) and value.strip() else None


async def _emit_errors(
    server: socketio.AsyncServer,
    sid: str,
    *,
    events: tuple[str, ...],
    exc: Exception,
    view_id: str | None = None,
    context: dict[str, object] | None = None,
) -> None:
    error = _build_error_payload(exc)
    if view_id:
        error["viewId"] = view_id
    if context:
        error.update(context)
    for event_name in events:
        await server.emit(event_name, error, to=sid)


async def _emit_render(server: socketio.AsyncServer, sid: str, view_id: str, *, image_format: str = "webp") -> None:
    # Both callers subscribed before acknowledging. The socket may have
    # disconnected while the acknowledgement was being sent.
    if sid not in view_socket_hub.get_view_sids(view_id):
        return
    workspace_id = view_socket_hub.get_sid_workspace(sid)
    view_registry.get(view_id, workspace_id=workspace_id)
    await view_socket_hub.emit_render_for_view(view_id, image_format=image_format, target_sids=(sid,))
    logger.debug("socket image_update sid=%s view_id=%s", sid, view_id)


def _schedule_render_for_view(
    server: socketio.AsyncServer,
    sid: str,
    view_id: str,
    *,
    image_format: str,
    fast_preview: bool,
    fast_preview_full_resolution: bool = False,
    metadata_mode: str = "full",
    target_sids: tuple[str, ...] | None = None,
    mpr_revision: int | None = None,
    interaction_id: str | None = None,
) -> asyncio.Task[None]:
    async def run_render() -> None:
        try:
            logger.debug(
                "socket background render scheduled sid=%s view_id=%s image_format=%s fast_preview=%s",
                sid,
                view_id,
                image_format,
                fast_preview,
            )
            await view_socket_hub.emit_render_for_view(
                view_id,
                image_format=image_format,
                fast_preview=fast_preview,
                fast_preview_full_resolution=fast_preview_full_resolution,
                metadata_mode=metadata_mode,
                target_sids=target_sids,
                mpr_revision=mpr_revision,
                interaction_id=interaction_id,
            )
            logger.debug(
                "socket background render completed sid=%s view_id=%s image_format=%s fast_preview=%s",
                sid,
                view_id,
                image_format,
                fast_preview,
            )
        except Exception as exc:
            _log_operation_failure("background render", exc)
            await _emit_errors(server, sid, events=("image_error", "render_error"), exc=exc, view_id=view_id)

    task = asyncio.create_task(run_render())
    workspace_activity_service.protect(view_socket_hub.get_sid_workspace(sid), task)
    return task


def _schedule_render_batch_for_views(
    server: socketio.AsyncServer,
    sid: str,
    view_ids: tuple[str, ...],
    *,
    image_format: str,
    fast_preview: bool,
    fast_preview_full_resolution: bool = False,
    metadata_mode: str = "full",
    target_sids: tuple[str, ...] | None = None,
    mpr_revision: int | None = None,
    interaction_id: str | None = None,
    mpr_batch_id: str | None = None,
    mpr_batch_final: bool = False,
) -> asyncio.Task[None]:
    async def run_render_batch() -> None:
        try:
            logger.debug(
                "socket background render batch scheduled sid=%s view_ids=%s image_format=%s fast_preview=%s",
                sid,
                view_ids,
                image_format,
                fast_preview,
            )
            await view_socket_hub.schedule_render_batch(
                view_ids,
                image_format=image_format,
                fast_preview=fast_preview,
                fast_preview_full_resolution=fast_preview_full_resolution,
                metadata_mode=metadata_mode,
                target_sids=target_sids,
                mpr_revision=mpr_revision,
                interaction_id=interaction_id,
                mpr_batch_id=mpr_batch_id,
                mpr_batch_final=mpr_batch_final,
            )
            logger.debug(
                "socket background render batch completed sid=%s view_ids=%s image_format=%s fast_preview=%s",
                sid,
                view_ids,
                image_format,
                fast_preview,
            )
        except Exception as exc:
            _log_operation_failure("background render batch", exc, count=len(view_ids))
            await _emit_errors(
                server, sid, events=("image_error", "render_error"), exc=exc,
                view_id=view_ids[0] if len(view_ids) == 1 else None,
            )

    task = asyncio.create_task(run_render_batch())
    workspace_activity_service.protect(view_socket_hub.get_sid_workspace(sid), task)
    return task


def _should_queue_mpr_operation(view_type: str, payload: ViewOperationRequest) -> bool:
    if view_type in MPR_VIEW_TYPES:
        allowed_operation_types = MPR_LOW_LATENCY_OPERATION_TYPES
    elif view_type in FUSION_VIEW_TYPES:
        allowed_operation_types = FUSION_LOW_LATENCY_OPERATION_TYPES
    elif view_type in STACK_DRAG_VIEW_TYPES:
        allowed_operation_types = {VIEW_OP_TYPE_WINDOW, VIEW_OP_TYPE_PAN, VIEW_OP_TYPE_ZOOM}
    else:
        return False
    if payload.op_type not in allowed_operation_types:
        return False
    # High-frequency drags preserve start/end while coalescing move events to
    # the latest payload for the view or shared MPR/fusion group.
    return payload.action_type in {DRAG_ACTION_START, DRAG_ACTION_MOVE, DRAG_ACTION_END}


def _should_queue_mpr_crosshair_state_operation(view_type: str, payload: ViewOperationRequest) -> bool:
    return (
        view_type in MPR_VIEW_TYPES
        and payload.op_type in MPR_CROSSHAIR_STATE_OPERATION_TYPES
        and payload.action_type in {DRAG_ACTION_START, DRAG_ACTION_MOVE, DRAG_ACTION_END}
    )


async def _handle_view_operation_for_socket(payload: ViewOperationRequest, workspace_id: str, view_type: str):
    if view_socket_hub.has_slice_clients(payload.view_id) and view_type != "3D":
        return await asyncio.to_thread(viewer_service.handle_view_operation, payload, workspace_id, defer_render=True)
    if should_run_3d_view_on_main_thread(view_type):
        return viewer_service.handle_view_operation(payload, workspace_id)
    return await asyncio.to_thread(viewer_service.handle_view_operation, payload, workspace_id)


def _resolve_mpr_operation_queue_key(view, workspace_id: str) -> str:
    view_group = getattr(view, "view_group", None)
    if view_group is not None:
        return f"mpr-op:{workspace_id}:{view_group.group_id}"
    return f"mpr-op:{workspace_id}:view:{view.view_id}"


def _pop_next_mpr_operation(state: _MprOperationQueueState) -> _QueuedMprOperation | None:
    if state.completed:
        return state.completed.popleft()
    if state.pending_start is not None:
        operation = state.pending_start
        state.pending_start = None
        return operation
    if (
        state.pending_end is not None
        and state.pending_move is not None
        and state.pending_move.payload.op_type in MPR_END_REQUIRES_PENDING_MOVE_TYPES
    ):
        operation = state.pending_move
        state.pending_move = None
        return operation
    if state.pending_end is not None:
        operation = state.pending_end
        state.pending_end = None
        return operation
    if state.pending_move is not None:
        operation = state.pending_move
        state.pending_move = None
        return operation
    return None


def _switches_registration(payload: ViewOperationRequest) -> bool:
    return payload.op_type == VIEW_OP_TYPE_FUSION_CONFIG and payload.fusion_manual_registration is not None


def _fusion_pet_command(payload: ViewOperationRequest) -> bool:
    # Keep intermediate drag samples coalescible. A discrete setting must wait
    # for previous units on any of the linked panes, even for idless clients.
    return (
        payload.op_type == VIEW_OP_TYPE_FUSION_CONFIG
        and payload.action_type not in {DRAG_ACTION_START, DRAG_ACTION_MOVE}
        and any(value is not None for value in (
            payload.fusion_pet_unit, payload.fusion_pet_window_min,
            payload.fusion_pet_window_max, payload.fusion_pet_control_window_max,
        ))
    )


def _orders_mpr_sampling(operation: _QueuedMprOperation) -> bool:
    return operation.reply is not None and operation.payload.op_type in {
        VIEW_OP_TYPE_MPR_MIP_CONFIG, VIEW_OP_TYPE_SCROLL, VIEW_OP_TYPE_MPR_STATE_SYNC,
    }


def _supersede_window(operation: _QueuedMprOperation | None) -> None:
    # Checked Stack drags await application, unlike legacy fire-and-forget drags.
    # A coalesced move must not leave a socket handler waiting for a render.
    if operation is not None and operation.reply is not None and not operation.reply.done():
        operation.reply.set_result({"ok": False, "code": "window-superseded"})


def _enqueue_mpr_operation(
    queue_key: str, operation: _QueuedMprOperation, *, preserve_end: bool = False,
    preserve_window_end: bool = False,
) -> None:
    state = _mpr_operation_queues.setdefault(queue_key, _MprOperationQueueState())
    action_type = operation.payload.action_type
    if _switches_registration(operation.payload):
        state.registration_switches += 1
    if _orders_mpr_sampling(operation):
        state.sampling_commands += 1
    checked_drag = (operation.payload.expected_data_version is not None
                    and operation.payload.op_type == VIEW_OP_TYPE_WINDOW and action_type is not None)
    if operation.reply is not None and not checked_drag:
        # A discrete command must follow the preceding drag and survive the next one.
        state.completed.extend(op for op in (state.pending_start, state.pending_move, state.pending_end)
                               if op is not None)
        state.pending_start = state.pending_move = state.pending_end = None
        state.completed.append(operation)
    elif action_type == DRAG_ACTION_START:
        # Stack/PET, fusion and the shared MPR window use the previous drop as their origin.
        # An idless end still needs its last pending move; an authoritative end does not.
        if state.pending_end is not None and (
            preserve_end or (preserve_window_end and state.pending_end.payload.op_type == VIEW_OP_TYPE_WINDOW)
        ):
            state.completed.extend(op for op in (state.pending_start, state.pending_move, state.pending_end)
                                   if op is not None)
        else:
            _supersede_window(state.pending_start)
            _supersede_window(state.pending_move)
            _supersede_window(state.pending_end)
        state.pending_start = operation
        state.pending_move = None
        state.pending_end = None
    elif action_type == DRAG_ACTION_END:
        has_authoritative_end_state = (
            operation.payload.interaction_id is not None
            and operation.payload.canvas_width is not None
            and operation.payload.canvas_height is not None
        )
        if has_authoritative_end_state or operation.payload.op_type not in MPR_END_REQUIRES_PENDING_MOVE_TYPES:
            _supersede_window(state.pending_move)
            state.pending_move = None
        _supersede_window(state.pending_end)
        state.pending_end = operation
    elif action_type == DRAG_ACTION_MOVE:
        if state.pending_end is None:
            _supersede_window(state.pending_move)
            state.pending_move = operation
        else:
            _supersede_window(operation)
    else:
        state.pending_move = operation

    if state.task is None or state.task.done():
        state.task = asyncio.create_task(_run_mpr_operation_queue(queue_key, state))
        workspace_activity_service.protect(operation.workspace_id, state.task)


def _enqueue_mpr_crosshair_state_operation(queue_key: str, operation: _QueuedMprOperation) -> None:
    state = _mpr_crosshair_state_queues.setdefault(queue_key, _MprOperationQueueState())
    action_type = operation.payload.action_type
    if action_type == DRAG_ACTION_START:
        state.pending_start = operation
        state.pending_move = None
        state.pending_end = None
    elif action_type == DRAG_ACTION_END:
        state.pending_move = None
        state.pending_end = operation
    elif action_type == DRAG_ACTION_MOVE:
        if state.pending_end is None:
            state.pending_move = operation
    else:
        state.pending_move = operation

    if state.task is None or state.task.done():
        state.task = asyncio.create_task(_run_mpr_crosshair_state_queue(queue_key, state))
        workspace_activity_service.protect(operation.workspace_id, state.task)


async def _emit_mpr_state_updates(
    server: socketio.AsyncServer,
    sid: str,
    view_ids: tuple[str, ...],
    *,
    mpr_revision: int | None = None,
    interaction_id: str | None = None,
    batch_id: str | None = None,
    batch_viewport_keys: tuple[str, ...] = (),
    batch_final: bool = False,
) -> None:
    if not view_ids:
        return
    workspace_id = view_socket_hub.get_sid_workspace(sid)
    state_payload_map = await asyncio.to_thread(
        viewer_service.build_mpr_state_update_payloads,
        view_ids,
        workspace_id=workspace_id,
        mpr_revision=mpr_revision,
    )
    for state_view_id in view_ids:
        state_payload = state_payload_map.get(state_view_id)
        if not state_payload:
            continue
        if interaction_id is not None:
            state_payload["interactionId"] = interaction_id
        if batch_id is not None:
            state_payload["mprBatchId"] = batch_id
            state_payload["mprBatchViewportKeys"] = list(batch_viewport_keys)
            state_payload["mprBatchFinal"] = batch_final
        for target_sid in view_socket_hub.get_view_sids(state_view_id):
            await server.emit("mpr_state_update", state_payload, to=target_sid)


async def _dispatch_operation_result(
    server: socketio.AsyncServer,
    sid: str,
    view,
    payload: ViewOperationRequest,
    result,
) -> dict[str, object]:
    if result.draft_measurement is not None:
        await server.emit("measurement_draft", result.draft_measurement, to=sid)
    if result.primary_result is not None:
        primary_request = view_socket_hub.make_render_request(
            result.primary_result.meta.view_id,
            image_format=result.primary_image_format,
            fast_preview=result.primary_fast_preview,
            fast_preview_full_resolution=result.primary_fast_preview_full_resolution,
            metadata_mode=result.primary_metadata_mode,
            mpr_revision=result.mpr_revision,
            interaction_id=payload.interaction_id,
        )
        primary_payload = view_socket_hub.build_still_payload(view.view_id, result.primary_result, primary_request)
        await view_socket_hub.emit_image_update(
            server, sid,
            (primary_payload, result.primary_result.image_bytes),
            bound_view_id=view.view_id if payload.op_type == VIEW_OP_TYPE_SCROLL else None,
            source_revision=getattr(result.primary_result, "source_revision", None),
        )
    is_mpr_view = view.view_type in MPR_VIEW_TYPES
    if result.mpr_state_view_ids:
        await _emit_mpr_state_updates(
            server,
            sid,
            result.mpr_state_view_ids,
            mpr_revision=result.mpr_revision,
            interaction_id=payload.interaction_id,
        )
    if result.broadcast_view_ids:
        broadcast_fast_preview = result.broadcast_fast_preview
        broadcast_fast_preview_full_resolution = result.broadcast_fast_preview_full_resolution
        broadcast_metadata_mode = result.broadcast_metadata_mode
        if broadcast_fast_preview or result.broadcast_image_format == "jpeg":
            mip_move = payload.op_type == VIEW_OP_TYPE_MPR_MIP_CONFIG and payload.action_type == DRAG_ACTION_MOVE
            await view_socket_hub.schedule_render_batch(
                result.broadcast_view_ids,
                image_format=result.broadcast_image_format,
                fast_preview=broadcast_fast_preview,
                fast_preview_full_resolution=broadcast_fast_preview_full_resolution,
                metadata_mode=broadcast_metadata_mode,
                mpr_revision=result.mpr_revision,
                interaction_id=payload.interaction_id,
                **({"mip_preview": True} if mip_move else {}),
            )
        else:
            _schedule_render_batch_for_views(
                server,
                sid,
                result.broadcast_view_ids,
                image_format=result.broadcast_image_format,
                fast_preview=broadcast_fast_preview,
                fast_preview_full_resolution=broadcast_fast_preview_full_resolution,
                metadata_mode=broadcast_metadata_mode,
                mpr_revision=result.mpr_revision,
                interaction_id=payload.interaction_id,
            )
    if result.deferred_view_ids:
        if result.deferred_fast_preview or result.deferred_image_format == "jpeg":
            await view_socket_hub.schedule_render_batch(
                result.deferred_view_ids,
                image_format=result.deferred_image_format,
                fast_preview=result.deferred_fast_preview,
                fast_preview_full_resolution=result.deferred_fast_preview_full_resolution,
                metadata_mode=result.deferred_metadata_mode,
                target_sids=(sid,),
                mpr_revision=result.mpr_revision,
                interaction_id=payload.interaction_id,
            )
        elif (
            payload.op_type in {VIEW_OP_TYPE_PAN, VIEW_OP_TYPE_ZOOM}
            and payload.action_type == DRAG_ACTION_END
        ):
            for view_id in result.deferred_view_ids:
                view_socket_hub.schedule_delayed_final_render_for_view(
                    view_id,
                    delay_seconds=view_socket_hub.adaptive_final_render_delay(
                        view_id,
                        target_preview_spacing_seconds=PAN_ZOOM_FINAL_RENDER_TARGET_SPACING_SECONDS,
                        minimum_delay_seconds=PAN_ZOOM_FINAL_RENDER_MIN_DELAY_SECONDS,
                    ),
                    image_format=result.deferred_image_format,
                    fast_preview_full_resolution=result.deferred_fast_preview_full_resolution,
                    metadata_mode=result.deferred_metadata_mode,
                    target_sids=(sid,),
                    mpr_revision=result.mpr_revision,
                    interaction_id=payload.interaction_id,
                )
        elif is_mpr_view:
            _schedule_render_batch_for_views(
                server,
                sid,
                result.deferred_view_ids,
                image_format=result.deferred_image_format,
                fast_preview=result.deferred_fast_preview,
                fast_preview_full_resolution=result.deferred_fast_preview_full_resolution,
                metadata_mode=result.deferred_metadata_mode,
                target_sids=(sid,),
                mpr_revision=result.mpr_revision,
                interaction_id=payload.interaction_id,
            )
        else:
            for view_id in result.deferred_view_ids:
                if (
                    view.view_type == "3D"
                    and payload.op_type == VIEW_OP_TYPE_ROTATE_3D
                    and payload.action_type == DRAG_ACTION_END
                    and not result.deferred_fast_preview
                ):
                    view_socket_hub.schedule_delayed_final_render_for_view(
                        view_id,
                        delay_seconds=view_socket_hub.adaptive_final_render_delay(
                            view_id,
                            target_preview_spacing_seconds=ROTATE3D_FINAL_RENDER_TARGET_SPACING_SECONDS,
                            minimum_delay_seconds=ROTATE3D_FINAL_RENDER_MIN_DELAY_SECONDS,
                        ),
                        image_format=result.deferred_image_format,
                        fast_preview_full_resolution=result.deferred_fast_preview_full_resolution,
                        metadata_mode=result.deferred_metadata_mode,
                        target_sids=(sid,),
                        mpr_revision=result.mpr_revision,
                        interaction_id=payload.interaction_id,
                    )
                    continue
                _schedule_render_for_view(
                    server,
                    sid,
                    view_id,
                    image_format=result.deferred_image_format,
                    fast_preview=result.deferred_fast_preview,
                    fast_preview_full_resolution=result.deferred_fast_preview_full_resolution,
                    metadata_mode=result.deferred_metadata_mode,
                    target_sids=(sid,),
                    mpr_revision=result.mpr_revision,
                    interaction_id=payload.interaction_id,
                )
    log_method = logger.debug if payload.action_type == DRAG_ACTION_MOVE else logger.info
    log_method("socket view_operation sid=%s view_id=%s op_type=%s", sid, payload.view_id, payload.op_type)
    response: dict[str, object] = {"ok": True}
    if payload.expected_frame_id is not None:
        response["frameId"] = payload.expected_frame_id
    if payload.volume_clip_token is not None:
        response["volumeClipToken"] = payload.volume_clip_token
    if result.mpr_revision is not None:
        response["mprRevision"] = result.mpr_revision
    return response


async def _apply_phase_sync(operation: _QueuedMprOperation, view) -> dict[str, object]:
    """Accept a confirmed phase as the new owner of the target group's three frames."""
    payload, reply = operation.payload, operation.reply
    assert reply is not None
    stale = {"ok": False, "code": "stale-interaction"}

    def current() -> bool:
        return (view_socket_hub.phase_sync_current(view.view_id, reply)
                and view_socket_hub.is_view_bound(operation.sid, operation.workspace_id, view.view_id))

    key = _resolve_mpr_operation_queue_key(view, operation.workspace_id)
    async with _scroll_locks.setdefault(key, asyncio.Lock()):
        if not current():
            return stale
        try:
            result = await _handle_view_operation_for_socket(payload, operation.workspace_id, view.view_type)
        except Exception:
            if not current():
                return stale
            raise
        if not current() or not result.broadcast_view_ids:
            return stale
        # A previous window, pan or zoom would otherwise suppress all three
        # replies. A later gesture can still retire any frames in flight.
        view_socket_hub.mark_mpr_interaction_final(view.view_id, payload.interaction_id)
    return await _dispatch_operation_result(operation.server, operation.sid, view, payload, result)


async def _process_queued_mpr_operation(operation: _QueuedMprOperation) -> None:
    reply = operation.reply
    if reply is not None and reply.cancelled():
        return
    try:
        view = view_registry.get(operation.payload.view_id, workspace_id=operation.workspace_id)
        if operation.payload.op_type == VIEW_OP_TYPE_MPR_STATE_SYNC and reply is not None:
            response = await _apply_phase_sync(operation, view)
            if not reply.done():
                reply.set_result(response)
            return
        render_options = {"defer_render": True} if view_socket_hub.has_slice_clients(view.view_id) else {}
        pet_edit = (
            (view.view_type in STACK_DRAG_VIEW_TYPES and operation.payload.op_type == VIEW_OP_TYPE_PET_CONFIG)
            or (view.view_type in FUSION_VIEW_TYPES and _fusion_pet_command(operation.payload))
        )
        if pet_edit or operation.payload.expected_data_version is not None or _orders_mpr_sampling(operation):
            # Wait for any scroll already in progress on this group. A checked
            # window also rechecks its actual source domain after waiting.
            key = _resolve_mpr_operation_queue_key(view, operation.workspace_id)
            async with _scroll_locks.setdefault(key, asyncio.Lock()):
                if pet_edit and not view_socket_hub.is_view_bound(operation.sid, operation.workspace_id, view.view_id):
                    if reply is not None and not reply.done():
                        reply.set_result({"ok": False, "code": "stale-interaction"})
                    return
                result = await _handle_view_operation_for_socket(operation.payload, operation.workspace_id, view.view_type)
        elif (view.view_type in FUSION_VIEW_TYPES or view.view_type in STACK_DRAG_VIEW_TYPES
                or operation.payload.op_type == VIEW_OP_TYPE_PET_CONFIG):
            result = await asyncio.to_thread(viewer_service.handle_view_operation, operation.payload, operation.workspace_id, **render_options)
        else:
            result = viewer_service.handle_view_operation(operation.payload, operation.workspace_id, **render_options)
        response = await _dispatch_operation_result(operation.server, operation.sid, view, operation.payload, result)
        if reply is not None and not reply.done():
            reply.set_result(response)
    except Exception as exc:
        if operation.payload.expected_data_version is not None and reply is not None and reply.cancelled():
            # A disconnected gesture cannot clear the image for a later binding.
            return
        if reply is not None and not reply.done():
            # The waiting socket handler emits one error and returns the failure acknowledgement.
            reply.set_exception(exc)
            return
        if (operation.payload.op_type == VIEW_OP_TYPE_MPR_SEGMENTATION
                and isinstance(exc, HTTPException) and exc.status_code in (404, 409)):
            # A displaced preview has no reply slot. Keep the newer image.
            return
        _log_operation_failure("queued MPR operation", exc)
        await _emit_errors(
            operation.server, operation.sid, events=("image_error", "render_error"), exc=exc,
            view_id=operation.payload.view_id,
        )


async def _run_mpr_operation_queue(queue_key: str, state: _MprOperationQueueState) -> None:
    current_task = asyncio.current_task()
    try:
        while True:
            operation = _pop_next_mpr_operation(state)
            if operation is None:
                return
            try:
                await _process_queued_mpr_operation(operation)
            finally:
                if _switches_registration(operation.payload):
                    state.registration_switches -= 1
                if _orders_mpr_sampling(operation):
                    state.sampling_commands -= 1
    finally:
        if state.task is current_task:
            if not state.completed and state.pending_start is None and state.pending_move is None and state.pending_end is None:
                _mpr_operation_queues.pop(queue_key, None)
            else:
                state.task = asyncio.create_task(_run_mpr_operation_queue(queue_key, state))


async def _process_queued_mpr_crosshair_state_operation(queue_key: str, operation: _QueuedMprOperation) -> None:
    batch_id: str | None = None
    batch_viewport_keys: tuple[str, ...] = ()
    batch_final = operation.payload.action_type == DRAG_ACTION_END
    mpr_revision: int | None = None
    try:
        view = view_registry.get(operation.payload.view_id, workspace_id=operation.workspace_id)
        render_options = {"defer_render": True} if view_socket_hub.has_slice_clients(view.view_id) else {}
        result = viewer_service.handle_view_operation(operation.payload, operation.workspace_id, **render_options)
        mpr_revision = result.mpr_revision
        batch_kind = "final" if batch_final else "preview"
        batch_id = (
            f"{operation.payload.interaction_id}:{result.mpr_revision}:{batch_kind}"
            if operation.payload.interaction_id is not None and result.mpr_revision is not None
            else None
        )
        batch_viewport_keys = tuple(
            str(viewer_service._resolve_mpr_viewport(view_registry.get(view_id, workspace_id=operation.workspace_id)))
            for view_id in result.broadcast_view_ids
        )
        await _emit_mpr_state_updates(
            operation.server,
            operation.sid,
            result.mpr_state_view_ids,
            mpr_revision=result.mpr_revision,
            interaction_id=operation.payload.interaction_id,
            batch_id=batch_id,
            batch_viewport_keys=batch_viewport_keys,
            batch_final=batch_final,
        )
        if operation.payload.action_type == DRAG_ACTION_MOVE and result.broadcast_view_ids:
            await view_socket_hub.schedule_render_batch(
                result.broadcast_view_ids,
                image_format=result.broadcast_image_format,
                fast_preview=result.broadcast_fast_preview,
                fast_preview_full_resolution=result.broadcast_fast_preview_full_resolution,
                metadata_mode=result.broadcast_metadata_mode,
                mpr_revision=result.mpr_revision,
                interaction_id=operation.payload.interaction_id,
                mpr_batch_id=batch_id,
                mpr_batch_final=False,
            )
        if operation.payload.action_type == DRAG_ACTION_END:
            if result.broadcast_view_ids:
                await view_socket_hub.schedule_render_batch(
                    result.broadcast_view_ids,
                    image_format=result.broadcast_image_format,
                    fast_preview=result.broadcast_fast_preview,
                    fast_preview_full_resolution=result.broadcast_fast_preview_full_resolution,
                    metadata_mode=result.broadcast_metadata_mode,
                    mpr_revision=result.mpr_revision,
                    interaction_id=operation.payload.interaction_id,
                    mpr_batch_id=batch_id,
                    mpr_batch_final=True,
                )
        logger.debug(
            "socket mpr_crosshair_state sid=%s view_id=%s action=%s",
            operation.sid,
            operation.payload.view_id,
            operation.payload.action_type,
        )
    except Exception as exc:
        _log_operation_failure("queued MPR crosshair state", exc)
        error_context: dict[str, object] = {
            "viewId": operation.payload.view_id,
            "interactionId": operation.payload.interaction_id,
            "mprBatchFinal": batch_final,
        }
        if batch_id is not None:
            error_context["mprBatchId"] = batch_id
            error_context["mprBatchViewportKeys"] = list(batch_viewport_keys)
        if mpr_revision is not None:
            error_context["mprRevision"] = mpr_revision
        await _emit_errors(
            operation.server,
            operation.sid,
            events=("image_error", "render_error"),
            exc=exc,
            context=error_context,
        )


async def _run_mpr_crosshair_state_queue(queue_key: str, state: _MprOperationQueueState) -> None:
    current_task = asyncio.current_task()
    try:
        while True:
            operation = _pop_next_mpr_operation(state)
            if operation is None:
                return
            await _process_queued_mpr_crosshair_state_operation(queue_key, operation)
    finally:
        if state.task is current_task:
            if state.pending_start is None and state.pending_move is None and state.pending_end is None:
                _mpr_crosshair_state_queues.pop(queue_key, None)
            else:
                state.task = asyncio.create_task(_run_mpr_crosshair_state_queue(queue_key, state))


def _bind_implicit_view(
    sid: str, view_type: str, payload: ViewOperationRequest | ViewSetSizeRequest, data: dict,
) -> None:
    view_socket_hub.bind_view(sid, payload.view_id)
    # A palette or resize can reach us before bind_view. Negotiate on this
    # connection before HTTP resize can send a still to the new subscriber.
    # Unlike an explicit bind, an omitted or unknown protocol changes nothing.
    if data.get("sliceProtocol") != "slice-v1" or view_type not in {"Stack", "PET"}:
        return
    if isinstance(payload, ViewOperationRequest):
        palette = payload.op_type == VIEW_OP_TYPE_PSEUDOCOLOR
        pet_config = view_type == "PET" and payload.op_type == VIEW_OP_TYPE_PET_CONFIG
        if not payload.pseudocolor_preset or not (palette or pet_config):
            return
    view_socket_hub.set_slice_transport(sid, payload.view_id, True)


async def _handle_volume_operation(
    server: socketio.AsyncServer, sid: str, view, payload: ViewOperationRequest, workspace_id: str,
) -> dict[str, object]:
    # Serialize only the state changes. 3D rendering itself remains deferred.
    # Otherwise a slow earlier operation can overwrite a newer camera pose.
    lock = _volume_locks.setdefault(view.view_id, asyncio.Lock())
    async with lock:
        if view_socket_hub.is_view_closed(view.view_id) or view_socket_hub.get_sid_workspace(sid) != workspace_id:
            return {"ok": False, "code": "stale-interaction"}
        sub_op = (payload.sub_op_type or "").strip().lower()
        orientation = payload.op_type == VIEW_OP_TYPE_ROTATE_3D and sub_op.startswith("orientation:")
        if orientation and sub_op.split(":", 1)[1].strip() not in {"a", "p", "l", "r", "s", "i"}:
            return {"ok": False, "code": "invalid-orientation"}
        if payload.volume_clip_token is not None:
            # Discard a stale stroke before it can retire an unrelated pending render.
            # The operation checks the target again when publishing the selection.
            viewer_service.checked_volume_camera(view, payload)
        if payload.op_type == VIEW_OP_TYPE_VOLUME_RENDER_OPTIONS:
            # A refused filter cannot retire the previous frame while it is in flight.
            viewer_service.checked_bed_removal(view, payload)
        if payload.op_type == VIEW_OP_TYPE_SURFACE_CONFIG:
            # The first check for a volume can scan its entire scalar range.
            # Only accept the new interaction after validation succeeds.
            await asyncio.to_thread(viewer_service.check_surface_threshold, view, payload)
            if view_socket_hub.is_view_closed(view.view_id) or view_socket_hub.get_sid_workspace(sid) != workspace_id:
                return {"ok": False, "code": "stale-interaction"}
        if payload.op_type == VIEW_OP_TYPE_PET_CONFIG:
            # Unit conversion may take longer than the next range edit. Keep
            # both in receipt order, but leave a pending still alone when the
            # settings are unchanged or validation fails.
            if view_socket_hub.volume_interaction_retired(view.view_id, payload.interaction_id):
                return {"ok": False, "code": "stale-interaction"}
            result = await _handle_view_operation_for_socket(payload, workspace_id, view.view_type)
            if not view_socket_hub.is_view_bound(sid, workspace_id, view.view_id):
                return {"ok": False, "code": "stale-interaction"}
            if result.deferred_view_ids and not view_socket_hub.accept_volume_interaction(
                view.view_id, payload.interaction_id, begin=True, end=True,
            ):
                return {"ok": False, "code": "stale-interaction"}
            return await _dispatch_operation_result(server, sid, view, payload, result)
        # A face button is complete even if a legacy sender marks it as
        # 'start'. Mode and configuration changes may share one ID.
        command = orientation or payload.op_type in _VOLUME_COMMANDS
        if not view_socket_hub.accept_volume_interaction(
            view.view_id, payload.interaction_id,
            begin=command or payload.action_type == DRAG_ACTION_START,
            end=orientation or (not command and payload.action_type == DRAG_ACTION_END),
        ):
            return {"ok": False, "code": "stale-interaction"}
        result = await _handle_view_operation_for_socket(payload, workspace_id, view.view_type)
        return await _dispatch_operation_result(server, sid, view, payload, result)


async def _handle_operation(server: socketio.AsyncServer, sid: str, data: dict) -> dict[str, object]:
    """Apply an interactive viewer operation and push any resulting frames.

    This is the realtime counterpart to the REST APIs: high-frequency operations
    such as scroll, window, pan, zoom, MPR crosshair, 3D rotation, and measurement
    edits enter here so the client can receive image_update events without polling.
    """
    checking_window = False
    segmentation = None
    checking_clip = isinstance(data, dict) and ("volumeClipToken" in data or "volume_clip_token" in data)
    checking_pose = isinstance(data, dict) and ("expectedRegistration" in data or "expected_registration" in data)
    try:
        try:
            payload = ViewOperationRequest.model_validate(data)
        except ValidationError as exc:
            for error in exc.errors(include_input=False):
                if error["type"] in {"invalid-threshold-range", "invalid-region-geometry"}:
                    return {"ok": False, "code": error["type"]}
                if "box" in error["loc"] and {"thresholdRegions", "threshold_regions"}.intersection(error["loc"]):
                    return {"ok": False, "code": "invalid-region-geometry"}
            if isinstance(data, dict) and (
                    "expectedSegmentationDataVersion" in data or "expected_segmentation_data_version" in data):
                return {"ok": False, "code": "stale-interaction"}
            if isinstance(data, dict) and data.get("opType", data.get("op_type")) in (
                VIEW_OP_TYPE_WINDOW, VIEW_OP_TYPE_PET_CONFIG,
            ):
                # Before binding or queueing, keep every pane on its last valid image.
                return {"ok": False, "code": "invalid-window"}
            raise
        checking_window = payload.expected_data_version is not None
        if payload.op_type == VIEW_OP_TYPE_MPR_SEGMENTATION:
            segmentation = payload.mpr_segmentation_config
        checking_interval = segmentation is not None and segmentation.has_hu_interval
        workspace_id = view_socket_hub.get_sid_workspace(sid)
        if payload.op_type == VIEW_OP_TYPE_SCROLL and view_socket_hub.is_retired_view(sid, workspace_id, payload.view_id):
            # HTTP close can overtake a slider release still in the socket queue.
            return {"ok": False, "code": "stale-interaction"}
        workspace_activity_service.protect(workspace_id, asyncio.current_task())
        view = view_registry.get(payload.view_id, workspace_id=workspace_id)
        if payload.expected_segmentation_data_version is not None:
            # A stale preview must not displace one for the current source.
            series = series_registry.get(view.series_id, workspace_id=workspace_id)
            require_segmentation_source(view, series, payload.expected_segmentation_data_version)
        if checking_interval and (view.view_type not in MPR_VIEW_TYPES or view.view_group is None):
            raise SegmentationIntensityMismatch()
        if checking_window:
            # Reject an already stale gesture before it can displace a pending move.
            series = series_registry.get(view.series_id, workspace_id=workspace_id)
            check_window_target(view, series, payload, version=series.volume_cache_key)
        if checking_clip and view.view_type != "3D":
            raise DisplayedFrameChanged()
        if checking_pose and (view.view_type not in FUSION_VIEW_TYPES or view.view_group is None):
            return {"ok": False, "code": "fusion-registration-changed"}
        _bind_implicit_view(sid, view.view_type, payload, data)
        if view.view_type == "3D" and payload.op_type in _VOLUME_OPERATIONS:
            return await _handle_volume_operation(server, sid, view, payload, workspace_id)
        # Pan, zoom and window all render the whole fusion group. A new
        # gesture must replace the previous owner's token before the first
        # preview, and a late tail must not change any linked values.
        fusion = view.view_type in FUSION_VIEW_TYPES
        fusion_drag = fusion and payload.op_type in {VIEW_OP_TYPE_WINDOW, VIEW_OP_TYPE_PAN, VIEW_OP_TYPE_ZOOM}
        shared_window = view.view_type in MPR_VIEW_TYPES and payload.op_type == VIEW_OP_TYPE_WINDOW
        if (shared_window or fusion_drag) and payload.action_type:
            if not view_socket_hub.accept_linked_drag(
                payload.view_id, payload.interaction_id,
                begin=payload.action_type == DRAG_ACTION_START, end=payload.action_type == DRAG_ACTION_END,
            ):
                return {"ok": False, "code": "stale-interaction"}
        elif (
            payload.op_type in {VIEW_OP_TYPE_PAN, VIEW_OP_TYPE_ZOOM, VIEW_OP_TYPE_ROTATE_3D}
            and payload.action_type == DRAG_ACTION_START
        ):
            if view.view_type in MPR_VIEW_TYPES and payload.op_type in {VIEW_OP_TYPE_PAN, VIEW_OP_TYPE_ZOOM}:
                view_socket_hub.mark_view_interaction(payload.view_id, payload.interaction_id, keep_settled=True)
            else:
                view_socket_hub.mark_view_interaction(payload.view_id, payload.interaction_id)
        # Legacy clients send registration commands as 'end'. A queued drag can
        # acknowledge receipt, but loading, saving and resetting require the result.
        # One MPR group shares a PET unit. Older clients send a configuration
        # per pane, which must never interleave with each other or an ROI edit.
        phase_sync = (view.view_type in MPR_VIEW_TYPES and payload.op_type == VIEW_OP_TYPE_MPR_STATE_SYNC
                      and bool(payload.interaction_id))
        # A 2D conversion can also take longer than the next unit or range edit.
        # Queue it with this view's window gestures and acknowledge after application.
        command = phase_sync or (
            payload.op_type == VIEW_OP_TYPE_PET_CONFIG
            and (view.view_type in MPR_VIEW_TYPES or view.view_type in STACK_DRAG_VIEW_TYPES)
        )
        if view.view_type in MPR_VIEW_TYPES and payload.op_type == VIEW_OP_TYPE_MPR_MIP_CONFIG:
            # A slab drop changes the samples for all panes. Acknowledge it
            # only after application, outside the replaceable preview slot.
            command = payload.action_type not in {DRAG_ACTION_START, DRAG_ACTION_MOVE}
        if view.view_type in MPR_VIEW_TYPES and payload.op_type == VIEW_OP_TYPE_SCROLL:
            # Keep subsequent deltas behind the pending slab drop. Ordinary
            # scrolling continues to use the per-group lock directly.
            queue = _mpr_operation_queues.get(_resolve_mpr_operation_queue_key(view, workspace_id))
            command = bool(queue and queue.sampling_commands)
        if (view.view_type in MPR_VIEW_TYPES and payload.op_type == VIEW_OP_TYPE_MPR_SEGMENTATION
                and payload.mpr_segmentation_config is not None and view.view_group is not None):
            # Do not acknowledge an invalid drag before it reaches the coalescing
            # queue. The actual edit checks again in case the source has changed.
            command = payload.action_type not in {DRAG_ACTION_START, DRAG_ACTION_MOVE}
            if (not command and view.view_group.mpr_cursor is not None
                    and view.view_group.pending_mpr_reanchor is None):
                require_threshold_domain(payload.mpr_segmentation_config, view.mpr_segmentation.intensity_context)
            elif checking_interval:
                # No confirmed domain to preflight yet. Wait for the actual
                # result instead of acknowledging a guessed CT source.
                command = True
        if view.view_type in FUSION_VIEW_TYPES:
            command = _switches_registration(payload) or _fusion_pet_command(payload)
            if payload.op_type == VIEW_OP_TYPE_FUSION_REGISTRATION:
                group = getattr(view, "view_group", None)
                queue = _mpr_operation_queues.get(_resolve_mpr_operation_queue_key(view, workspace_id))
                # A drag racing a switch needs its actual result, not an early receipt.
                command = (
                    (payload.sub_op_type or "").strip().lower() in {"load", "save", "reset"}
                    or getattr(group, "fusion_manual_registration", None) is False
                    or expired_canvas_drag(group, payload)
                    or bool(queue and queue.registration_switches)
                )
                if not command and payload.action_type == DRAG_ACTION_START and payload.interaction_id:
                    # A patient-space gesture is tagged even when canvas
                    # registration is idless. Retain an accepted window final
                    # until there is a newer render, also if the start fails.
                    view_socket_hub.mark_view_interaction(payload.view_id, payload.interaction_id, keep_settled=True)
        if command or checking_window or _should_queue_mpr_operation(view.view_type, payload):
            reply = asyncio.get_running_loop().create_future() if command or checking_window else None
            if phase_sync:
                view_socket_hub.reserve_phase_sync(view.view_id, reply)
            stack_drag = view.view_type in STACK_DRAG_VIEW_TYPES
            _enqueue_mpr_operation(
                f"stack-op:{workspace_id}:{view.view_id}" if stack_drag else _resolve_mpr_operation_queue_key(view, workspace_id),
                _QueuedMprOperation(
                    payload=payload,
                    server=server,
                    sid=sid,
                    workspace_id=workspace_id,
                    reply=reply,
                ),
                preserve_end=stack_drag or fusion,
                preserve_window_end=view.view_type in MPR_VIEW_TYPES,
            )
            if reply is None:
                return {"ok": True}
            result = await reply
            if payload.expected_registration is not None and result.get("ok"):
                result["registrationChecked"] = True
            return result
        if payload.op_type == VIEW_OP_TYPE_SCROLL:
            key = _resolve_mpr_operation_queue_key(view, workspace_id)
            lock = _scroll_locks.setdefault(key, asyncio.Lock())

            def retired() -> bool:
                return not view_socket_hub.is_view_bound(sid, workspace_id, view.view_id)

            async with lock:
                stale = {"ok": False, "code": "stale-interaction"}
                if retired():
                    return stale
                try:
                    result = await _handle_view_operation_for_socket(payload, workspace_id, view.view_type)
                    if retired():
                        return stale
                    reply = await _dispatch_operation_result(server, sid, view, payload, result)
                except HTTPException as exc:
                    # The lookup or the publication guard can race close.
                    # Keep reporting failures for an active subscription.
                    if exc.status_code in (404, 409) and retired():
                        return stale
                    raise
                return stale if retired() else reply
        result = await _handle_view_operation_for_socket(payload, workspace_id, view.view_type)
        return await _dispatch_operation_result(server, sid, view, payload, result)
    except (DisplayedFrameChanged, WindowSourceChanged, ManualRegistrationRejected, BedRemovalUnsupported,
            SurfaceThresholdOutOfRange, SegmentationIntensityMismatch) as exc:
        # Reject the operation without replacing a valid image with a render error.
        return {"ok": False, **exc.detail}
    except Exception as exc:
        if segmentation is not None and isinstance(exc, HTTPException) and exc.status_code in (404, 409):
            return {"ok": False, "code": "stale-interaction"}
        if checking_clip and isinstance(exc, (HTTPException, ValidationError)):
            return {"ok": False, "code": "displayed-frame-changed"}
        if checking_window and isinstance(exc, HTTPException) and exc.status_code in (404, 409):
            return {"ok": False, "code": "window-source-changed"}
        if checking_window and isinstance(exc, HTTPException) and exc.status_code in (400, 422):
            return {"ok": False, "code": "invalid-window"}
        if checking_pose and isinstance(exc, (HTTPException, ValidationError)):
            # A refused save must not clear a valid frame or expose raw request fields.
            return {"ok": False, "code": "fusion-registration-changed"}
        _log_operation_failure("view_operation", exc)
        await _emit_errors(server, sid, events=("image_error", "render_error"), exc=exc, view_id=_request_view_id(data))
        return {"ok": False, "message": _build_error_payload(exc)["message"]}


async def _handle_mpr_crosshair_state(server: socketio.AsyncServer, sid: str, data: dict) -> dict[str, object]:
    try:
        payload = ViewOperationRequest.model_validate(data)
        workspace_id = view_socket_hub.get_sid_workspace(sid)
        view = view_registry.get(payload.view_id, workspace_id=workspace_id)
        view_socket_hub.bind_view(sid, payload.view_id)
        if payload.action_type == DRAG_ACTION_END:
            view_socket_hub.mark_mpr_interaction_final(payload.view_id, payload.interaction_id)
        else:
            view_socket_hub.mark_view_interaction(payload.view_id, payload.interaction_id)
        if not _should_queue_mpr_crosshair_state_operation(view.view_type, payload):
            message = "mpr_crosshair_state requires an MPR crosshair or mprOblique start/move/end payload"
            await server.emit("render_error", {"message": message, "viewId": payload.view_id}, to=sid)
            return {"ok": False, "message": message}
        queue_key = _resolve_mpr_operation_queue_key(view, workspace_id)
        _enqueue_mpr_crosshair_state_operation(
            queue_key,
            _QueuedMprOperation(
                payload=payload,
                server=server,
                sid=sid,
                workspace_id=workspace_id,
            ),
        )
        return {"ok": True}
    except Exception as exc:
        _log_operation_failure("mpr_crosshair_state", exc)
        await _emit_errors(server, sid, events=("image_error", "render_error"), exc=exc, view_id=_request_view_id(data))
        return {"ok": False, "message": _build_error_payload(exc)["message"]}


async def _handle_hover(server: socketio.AsyncServer, sid: str, data: dict) -> None:
    try:
        payload = ViewHoverRequest.model_validate(data)
        workspace_id = view_socket_hub.get_sid_workspace(sid)
        view_registry.get(payload.view_id, workspace_id=workspace_id)
        view_socket_hub.bind_view(sid, payload.view_id)
        result = await asyncio.to_thread(viewer_service.handle_view_hover, payload, workspace_id)
        await server.emit("hover_info", result.model_dump(by_alias=True), to=sid)
    except Exception as exc:
        _log_operation_failure("view_hover", exc)
        await _emit_errors(server, sid, events=("image_error",), exc=exc, view_id=_request_view_id(data))


async def _handle_set_size(server: socketio.AsyncServer, sid: str, data: dict) -> None:
    try:
        payload = ViewSetSizeRequest.model_validate(data)
        workspace_id = view_socket_hub.get_sid_workspace(sid)
        view = view_registry.get(payload.view_id, workspace_id=workspace_id)
        _bind_implicit_view(sid, view.view_type, payload, data)
        with view_socket_hub.socket_first_frame(sid, payload.view_id):
            result = await asyncio.to_thread(viewer_service.set_view_size, payload, workspace_id)
            await server.emit("view_ack", result.model_dump(by_alias=True), to=sid)
            await _emit_render(server, sid, payload.view_id, image_format=payload.image_format)
        logger.info("socket set_view_size sid=%s view_id=%s", sid, payload.view_id)
    except Exception as exc:
        _log_operation_failure("set_view_size", exc)
        await _emit_errors(server, sid, events=("image_error", "render_error"), exc=exc, view_id=_request_view_id(data))


async def _handle_four_d_playback_start(server: socketio.AsyncServer, sid: str, data: dict) -> None:
    try:
        payload = FourDPlaybackStartRequest.model_validate(data)
        await four_d_playback_hub.start(sid, payload, workspace_id=view_socket_hub.get_sid_workspace(sid))
        logger.info(
            "socket four_d_playback_start sid=%s phase_index=%s fps=%s",
            sid,
            payload.phase_index,
            payload.fps,
        )
    except Exception as exc:
        _log_operation_failure("four_d_playback_start", exc)
        await _emit_errors(server, sid, events=("image_error", "render_error"), exc=exc)


async def _handle_four_d_playback_stop(server: socketio.AsyncServer, sid: str, data: dict) -> None:
    try:
        payload = FourDPlaybackStopRequest.model_validate(data)
        await four_d_playback_hub.stop(sid, payload)
        logger.info("socket four_d_playback_stop sid=%s", sid)
    except Exception as exc:
        _log_operation_failure("four_d_playback_stop", exc)
        await _emit_errors(server, sid, events=("image_error", "render_error"), exc=exc)


async def _handle_four_d_playback_fps(server: socketio.AsyncServer, sid: str, data: dict) -> None:
    try:
        payload = FourDPlaybackFpsRequest.model_validate(data)
        await four_d_playback_hub.update_fps(sid, payload)
        logger.info("socket four_d_playback_fps sid=%s fps=%s", sid, payload.fps)
    except Exception as exc:
        _log_operation_failure("four_d_playback_fps", exc)
        await _emit_errors(server, sid, events=("image_error", "render_error"), exc=exc)


# Match the client's reconnect window. Expiry releases the ACK only, never
# the render, even if a subscriber disappears without sending a disconnect.
_FIRST_FRAME_SYNC_SECONDS = 15.0


@dataclass
class _RebindRender:
    attempt_id: int
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    waiting: bool = False
    expiry: asyncio.TimerHandle | None = None


def register_socket_handlers(server: socketio.AsyncServer) -> None:
    view_socket_hub.attach_server(server)
    four_d_playback_hub.attach_server(server)
    rebinds: dict[tuple[str, str], _RebindRender] = {}
    leases: dict[str, str] = {}
    generations: dict[str, str] = {}

    def unbind(sid: str) -> None:
        view_socket_hub.unbind_sid(sid)
        generations.pop(sid, None)
        if (workspace_id := leases.pop(sid, None)) is not None:
            workspace_activity_service.leave(workspace_id)

    def release_rebind(key: tuple[str, str], render: _RebindRender | None = None) -> None:
        current = rebinds.get(key)
        if current is None or (render is not None and current is not render):
            return
        del rebinds[key]
        if current.expiry is not None:
            current.expiry.cancel()
        current.finished.set()

    @server.event
    async def connect(sid: str, environ: dict, auth: dict | None = None) -> None:
        workspace_id = await workspace_activity_service.enter(
            str((auth or {}).get("workspaceId") or ""),
            session=(auth or {}).get("workspaceLifetime") == "session",
        )
        try:
            leases[sid] = workspace_id
            view_socket_hub.bind_sid_workspace(sid, workspace_id)
            generations[sid] = workspace_activity_service.socket_generation(workspace_id)
            logger.info("socket connected sid=%s", sid)
            await server.emit("connected", {
                "sid": sid, "workspaceId": workspace_id,
                "workspaceGeneration": generations[sid],
                "capabilities": ["slice-v1", "conditional-first-frame-v1", "first-frame-sync-v1", "first-frame-sync-v2"],
            }, to=sid)
        except BaseException:
            unbind(sid)
            raise

    @server.event
    async def disconnect(sid: str) -> None:
        for key in tuple(rebinds):
            if key[0] == sid:
                release_rebind(key)
        try:
            await four_d_playback_hub.unbind_sid(sid)
            await webrtc_3d_transport_manager.close_sid(sid)
        finally:
            unbind(sid)
        logger.info("socket disconnected sid=%s", sid)
        return None

    @server.on("first_frame_sync")
    async def first_frame_sync(sid: str, data: dict | None = None) -> dict[str, bool]:
        # V1 only flushes already queued data. For V2, queue the ACK behind
        # this exact render too. Never wait on the view lock or other panes.
        if isinstance(data, dict) and isinstance(view_id := data.get("viewId"), str):
            render = rebinds.get((sid, view_id))
            attempt = data.get("firstFrameAttemptId")
            if (render and type(attempt) is int and attempt == render.attempt_id and not render.waiting
                    and sid in view_socket_hub.get_view_sids(view_id)):
                render.waiting = True
                await render.finished.wait()
        return {"ok": True}

    @server.on("webrtc_3d_config")
    async def webrtc_3d_config(sid: str, _data: dict | None = None) -> dict[str, object]:
        return get_webrtc_3d_client_config()

    @server.on("webrtc_3d_offer")
    async def webrtc_3d_offer(sid: str, data: dict) -> dict[str, object]:
        view_id = str(data.get("viewId") or "")
        workspace_id = view_socket_hub.get_sid_workspace(sid)
        try:
            view = view_registry.get(view_id, workspace_id=workspace_id)
            if view.view_type != "3D":
                return {"ok": False, "message": "WebRTC transport is only available for 3D views"}
            view_socket_hub.bind_view(sid, view_id)
            return await webrtc_3d_transport_manager.create_answer(
                sid,
                view_id,
                str(data.get("sdp") or ""),
                str(data.get("type") or ""),
            )
        except Exception as exc:
            _log_operation_failure("3d WebRTC offer", exc)
            return {"ok": False, "message": _build_error_payload(exc)["message"]}

    @server.on("webrtc_3d_close")
    async def webrtc_3d_close(sid: str, data: dict) -> dict[str, object]:
        view_id = str(data.get("viewId") or "")
        if view_id:
            await webrtc_3d_transport_manager.close(sid, view_id)
        return {"ok": True, "viewId": view_id}

    @server.on("bind_view")
    async def bind_view(sid: str, data: dict) -> dict[str, object] | None:
        """Subscribe this Socket connection to a view's image_update events."""
        view_id = str(data.get("viewId") or data.get("view_id") or "")
        if not view_id:
            await server.emit("image_error", {"message": "viewId is required"}, to=sid)
            return {"ok": False, "message": "viewId is required"}
        should_render = bool(data.get("render", True))
        image_format = normalize_image_format(data.get("imageFormat") or data.get("image_format"))
        workspace_id = view_socket_hub.get_sid_workspace(sid)
        try:
            view = view_registry.get(view_id, workspace_id=workspace_id)
        except Exception as exc:
            _log_operation_failure("bind_view", exc)
            # Echo the requesting connection's original generation, even if a
            # reconnect or release completes while this error is being sent.
            # An absent view and one from another workspace remain indistinguishable.
            generation = generations.get(sid)
            requested = _request_view_id(data)
            if generation and requested and isinstance(exc, HTTPException) and exc.status_code == 404:
                error = {
                    **_build_error_payload(exc), "code": "view-unavailable",
                    "viewId": requested, "workspaceGeneration": generation,
                }
                await server.emit("render_error", error, to=sid)
                return {"ok": False, **error}
            await _emit_errors(server, sid, events=("render_error",), exc=exc, view_id=_request_view_id(data))
            return {"ok": False, "message": _build_error_payload(exc)["message"]}
        # A late silent bind may have missed the first HTTP frame. Share it
        # only if it covers this connection and transport.
        # Ordinary reconnects and lost-frame retries still request a fresh frame.
        conditional = data.get("renderIfUnbound") is True
        numeric = data.get("sliceProtocol") == "slice-v1" and view.view_type != "3D"
        if conditional and view_socket_hub.shares_initial_frame(sid, view_id, numeric=numeric):
            should_render = False
        view_socket_hub.bind_view(sid, view_id)
        view_socket_hub.set_slice_transport(sid, view_id, numeric)
        # A new Stack/PET subscriber shares the first HTTP render until it
        # starts. Capture the decision before view_bound yields: the resize
        # can both assign dimensions and deliver pixels during that await.
        share_resize = numeric or conditional or data.get("shareInitialResize") is True
        opening_stack = should_render and share_resize and view.view_type in {"Stack", "PET"}
        # The HTTP worker reserves before assigning dimensions. Read in
        # reverse order so a concurrent first resize cannot escape both tests.
        awaiting_size = opening_stack and not (view.width and view.height)
        shared_resize = opening_stack and view_socket_hub.has_initial_resize(view_id)
        logger.info("socket bind_view sid=%s view_id=%s", sid, view_id)
        # A correlated subscription notification is a second confirmation
        # when a silent bind succeeds but its Socket.IO ACK is lost.
        bound: dict[str, object] = {"viewId": view_id}
        binding_id = data.get("bindingId")
        if not should_render and type(binding_id) is int and 0 < binding_id < 2**53:
            bound["bindingId"] = binding_id
        key = (sid, view_id)
        release_rebind(key)
        if shared_resize or not should_render or awaiting_size:
            await server.emit("view_bound", bound, to=sid)
            # Keep the lost-frame retry if this rebind shared the HTTP resize.
            return {"ok": True, "sharedInitialResize": True} if shared_resize else {"ok": True}
        # Only independent Stack/PET reconnects opt in. Register before
        # view_bound yields, and retain at most one attempt per subscription.
        attempt = data.get("firstFrameAttemptId")
        render = None
        if opening_stack and not conditional and type(attempt) is int and 0 < attempt < 2**53:
            render = rebinds[key] = _RebindRender(attempt)
            render.expiry = asyncio.get_running_loop().call_later(_FIRST_FRAME_SYNC_SECONDS, release_rebind, key, render)
        try:
            with view_socket_hub.socket_first_frame(sid, view_id):
                await server.emit("view_bound", bound, to=sid)
                if view.width and view.height:
                    await _emit_render(server, sid, view_id, image_format=image_format)
            return {"ok": True}
        except Exception as exc:
            _log_operation_failure("bind_view initial render", exc)
            await _emit_errors(server, sid, events=("render_error",), exc=exc, view_id=view_id)
            return {"ok": False, "message": _build_error_payload(exc)["message"]}
        finally:
            if render is not None:
                release_rebind(key, render)

    @server.on("set_view_size")
    async def set_view_size(sid: str, data: dict) -> None:
        await _handle_set_size(server, sid, data)

    @server.on("slice_request")
    async def slice_request(sid: str, data: dict) -> dict[str, object]:
        from app.schemas.slice import SliceRequest
        from app.services.slice_service import request_slice

        stale = {"ok": False, "code": "stale-interaction"}
        sender = view_socket_hub.binary_sender(sid)
        if sender is None:
            return stale
        try:
            payload = SliceRequest.model_validate(data)
            frame = await asyncio.to_thread(request_slice, viewer_service, payload, view_socket_hub.get_sid_workspace(sid))
            if not view_socket_hub.owns_binary_sender(sid, sender):
                return stale
            await view_socket_hub.emit_numeric_slice(sid, frame)
            if not view_socket_hub.owns_binary_sender(sid, sender):
                return stale
            return {"ok": True, "requestId": payload.request_id}
        except Exception as exc:
            if not view_socket_hub.owns_binary_sender(sid, sender):
                return stale
            request = data if isinstance(data, dict) else {}
            error = {
                **_build_error_payload(exc), "viewId": _request_view_id(request),
                "requestId": request.get("requestId", request.get("request_id")), "generation": request.get("generation"),
            }
            await server.emit("slice_error", error, to=sid)
            return {"ok": False, **error}

    @server.on("view_hover")
    async def view_hover(sid: str, data: dict) -> None:
        await _handle_hover(server, sid, data)

    @server.on("view_operation")
    async def view_operation(sid: str, data: dict) -> dict[str, object]:
        return await _handle_operation(server, sid, data)

    @server.on("mpr_crosshair_state")
    async def mpr_crosshair_state(sid: str, data: dict) -> dict[str, object]:
        return await _handle_mpr_crosshair_state(server, sid, data)

    @server.on("image_operation")
    async def image_operation(sid: str, data: dict) -> dict[str, object]:
        return await _handle_operation(server, sid, data)

    @server.on("four_d_playback_start")
    async def four_d_playback_start(sid: str, data: dict) -> None:
        await _handle_four_d_playback_start(server, sid, data)

    @server.on("four_d_playback_stop")
    async def four_d_playback_stop(sid: str, data: dict) -> None:
        await _handle_four_d_playback_stop(server, sid, data)

    @server.on("four_d_playback_fps")
    async def four_d_playback_fps(sid: str, data: dict) -> None:
        await _handle_four_d_playback_fps(server, sid, data)
