"""Bind remote image coordinates to the geometry and source the viewer presented."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

from fastapi import HTTPException

from app.core.source_file import FileStamp
from app.models.viewer import ViewRecord
from app.schemas.view import ViewOperationRequest
from app.services.drawing_source import current_drawing, source_version
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.viewer_fusion import FUSION_VIEW_TYPES

if TYPE_CHECKING:
    from app.services.viewer_operation_handlers import OperationHandler, RenderDecision
    from app.services.viewer_service import ViewerService


class DisplayedFrameChanged(HTTPException):
    def __init__(self, message: str = "The displayed image changed. Wait for the current image and retry."):
        super().__init__(409, detail={
            "code": "displayed-frame-changed",
            "message": message,
        })


class DisplayedFrame:
    """Use a private canvas while sampling and revalidate the live image before publishing."""

    def __init__(self, service, view: ViewRecord, expected: str):
        fusion = view.view_type in FUSION_VIEW_TYPES
        if not fusion and view.view_type not in {"Stack", "PET", "MPR", "AX", "COR", "SAG"}:
            raise DisplayedFrameChanged()
        self.owner = view
        self.image = deepcopy(replace(view, measurements=[], annotations=[]))
        self.series = series_registry.get(self.image.series_id, workspace_id=self.image.workspace_id)
        self.sources = (self.series,)
        if fusion:
            drawing = self.image.fusion_drawing_frame
            if drawing is None or drawing.frame_id != expected:
                raise DisplayedFrameChanged()
            _, ct, pet = service._resolve_fusion_group_series(self.image)
            self.sources = (ct, pet)
        self.expected = expected
        self._identity = service._build_remote_frame_identity
        if not self.image.width or not self.image.height or self._identity(self.image, self.series)[0] != expected:
            raise DisplayedFrameChanged()

    @contextmanager
    def publish(self, *, check_files: bool = True):
        if check_files:
            # Check the one original stack layer, or all contributors to a resampled plane.
            items = (item for source in self.sources for item in source.instances)
            if self.image.view_type in {"Stack", "PET"}:
                items = (self.series.instances[self.image.current_index],)
            try:
                if any(i.registered_stamp is not None and FileStamp.from_path(i.path) != i.registered_stamp for i in items):
                    raise DisplayedFrameChanged()
            except OSError as exc:
                raise DisplayedFrameChanged() from exc

        # Never hold publication locks across image reads, ROI calculations or rendering.
        with series_registry.publication_guard(), view_registry.publication_guard():
            try:
                view = view_registry.get(self.image.view_id, workspace_id=self.image.workspace_id)
                for source in self.sources:
                    if series_registry.get(source.series_id, workspace_id=self.image.workspace_id) is not source:
                        raise DisplayedFrameChanged()
            except HTTPException as exc:
                raise DisplayedFrameChanged() from exc
            if view is not self.owner or self._identity(view, self.series)[0] != self.expected:
                raise DisplayedFrameChanged()
            yield


def check_legacy_drawing_target(service, view, series, payload):
    """Old clients may omit frame IDs, but must not overwrite a superseded record."""
    if payload.op_type == "annotation":
        key = (payload.annotation_id or payload.measurement_id or "").strip()
        record = next((a for a in view.annotations if a.annotation_id == key), None)
    else:
        key = (payload.measurement_id or "").strip()
        record = next((m for m in view.measurements if m.measurement_id == key), None)
    if record is not None and record.slice_context.source_version is not None:
        if (record.slice_context.source_version != source_version(service, series)
                and current_drawing(service, view, record, series) is None):
            raise DisplayedFrameChanged()


def checked_drawing(
    service: "ViewerService", view: ViewRecord, payload: ViewOperationRequest, handler: "OperationHandler",
    is_mpr: bool,
) -> "RenderDecision":
    frame = DisplayedFrame(service, view, payload.expected_frame_id)
    annotation = payload.op_type == "annotation"
    collection = "annotations" if annotation else "measurements"
    field = "annotation_id" if annotation else "measurement_id"
    target = ((payload.annotation_id if annotation else None) or payload.measurement_id or "").strip()

    def find(items, key):
        return next((item for item in items if getattr(item, field) == key), None)

    # Stage only the affected immutable record. Never replace another completed gesture.
    original = find(getattr(view, collection), target)
    index = service._resolve_current_measurement_slice_index(frame.image)
    if original is not None:
        if (frame.image.fusion_drawing_frame is not None and
                not frame.image.fusion_drawing_frame.matches(original.slice_context, original.scope)):
            raise DisplayedFrameChanged()
        current = current_drawing(service, frame.image, original, frame.series)
        if current is None or (original.scope != "series" and current.slice_context.slice_index != index):
            raise DisplayedFrameChanged()
        getattr(frame.image, collection).append(original)
    if payload.slice_index is not None and payload.slice_index != index:
        if (original is None or original.scope != "series" or payload.scope == "image"
                or payload.slice_index != original.slice_context.slice_index):
            raise DisplayedFrameChanged()

    # A supplied index is a check, never an instruction to relabel pixels or a source SOP.
    decision = handler(service, frame.image, frame.series, payload.model_copy(update={"slice_index": None}), is_mpr)
    preview = payload.action_type in {"start", "move"}
    with frame.publish(check_files=not preview):
        if preview:
            if decision.draft_measurement is not None:
                draft = dict(decision.draft_measurement, frameId=frame.expected)
                if payload.measurement_id:
                    draft["measurementId"] = payload.measurement_id
                if payload.interaction_id:
                    draft["interactionId"] = payload.interaction_id
                return replace(decision, draft_measurement=draft)
            return decision
        live = getattr(view, collection)
        if find(live, target) is not original or decision.mode == "none":
            raise DisplayedFrameChanged()
        if payload.action_type == "delete":
            live.remove(original)
        else:
            record, = getattr(frame.image, collection)
            if original is None:
                live.append(record)
            else:
                if annotation and record.scope == original.scope == "series":
                    record = replace(record, slice_context=original.slice_context)
                live[live.index(original)] = record
        view.is_initialized = True
        return decision
