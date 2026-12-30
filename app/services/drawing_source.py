"""Keep server-owned drawings tied to the pixels from which they were made."""
from __future__ import annotations

from dataclasses import replace
from typing import TypeVar

from fastapi import HTTPException

from app.models.measurement import MeasurementRecord
from app.models.viewer import AnnotationRecord, SeriesRecord, ViewRecord
from app.services.series_registry import series_registry

_Drawing = TypeVar("_Drawing", MeasurementRecord, AnnotationRecord)


def source_version(service, series: SeriesRecord) -> str | None:
    # Restored records may lack recorded source evidence. Do not invent it.
    if not series.instances or getattr(series.instances[0], "content_digest", None) is None:
        return None
    return service._build_series_volume_cache_key(series)


def current_drawing(
    service, view: ViewRecord, record: _Drawing, series: SeriesRecord | None = None,
) -> _Drawing | None:
    context = record.slice_context
    if context.source_version is None:
        return record
    if series is None:
        series = series_registry.get(view.series_id, workspace_id=view.workspace_id)
    if context.kind == "stack" and record.scope == "image" and context.instance_digest is not None:
        # A new slice may shift the index of the exact same original image.
        index = view.current_index
        if not 0 <= index < len(series.instances):
            return None
        current = series.instances[index]
        if current.sop_instance_uid != context.sop_instance_uid or current.content_digest != context.instance_digest:
            return None
        if index != context.slice_index:
            return replace(record, slice_context=replace(context, slice_index=index))
        return record
    # A reconstructed or series-wide result can depend on the entire source.
    return record if context.source_version == source_version(service, series) else None


def checked_export_drawings(service, view, series, overlays):
    """Reject stale IDs explicitly, without treating them as third-party outlines."""
    def checked(record):
        current = current_drawing(service, view, record, series)
        if current is None:
            raise HTTPException(409, "Drawing source changed. Reopen the original image before exporting.")
        return current

    measurements = {item.measurement_id for item in overlays.measurements}
    annotations = {item.annotation_id for item in overlays.annotations}
    return replace(
        view,
        measurements=[checked(m) if m.measurement_id in measurements else m for m in view.measurements],
        annotations=[checked(a) if a.annotation_id in annotations else a for a in view.annotations],
    )
