"""GSPS import adapter delegating DICOM presentation-state parsing to isotome_core.gsps."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from isotome_core.gsps import (
    ANNOTATION_LAYER_NAMES,
    GSPS_SOP_CLASS_UIDS,
    MEASUREMENT_LAYER_NAMES,
    is_gsps_dataset,
    parse_gsps_dataset as _parse_gsps_dataset,
)

from app.models.measurement import MeasurementPoint
from app.models.viewer import (
    PresentationAnnotationRecord,
    PresentationMeasurementRecord,
    PresentationStateRecord,
)

__all__ = [
    "ANNOTATION_LAYER_NAMES",
    "GSPS_SOP_CLASS_UIDS",
    "MEASUREMENT_LAYER_NAMES",
    "is_gsps_dataset",
    "parse_gsps_dataset",
]


def parse_gsps_dataset(dataset: Any, path: Path) -> list[PresentationStateRecord]:
    # Pre-v2 DicomVision exports used a one-based center; external GSPS uses 0.5.
    old_dicomvision = (
        getattr(dataset, "Manufacturer", "") == "DicomVision"
        and getattr(getattr(dataset, "file_meta", None), "ImplementationVersionName", "") != "DV_GSPS_2"
    )
    pixel_center = 1.0 if old_dicomvision else 0.5
    parsed = _parse_gsps_dataset(dataset, path, pixel_center=pixel_center)
    # The kernel groups graphics by SOP UID. Retain the declared series and
    # class constraints for workspace matching, including contradictory ones.
    series_by_uid = defaultdict(set)
    classes_by_uid = defaultdict(set)
    for sequence in ("ReferencedSeriesSequence", "GraphicAnnotationSequence"):
        for group in getattr(dataset, sequence, ()) or ():
            series_uid = str(getattr(group, "SeriesInstanceUID", "") or "").strip()
            for ref in getattr(group, "ReferencedImageSequence", ()) or ():
                uid = str(getattr(ref, "ReferencedSOPInstanceUID", "") or "").strip()
                class_uid = str(getattr(ref, "ReferencedSOPClassUID", "") or "").strip()
                if series_uid:
                    series_by_uid[uid].add(series_uid)
                if class_uid:
                    classes_by_uid[uid].add(class_uid)
    return [
        PresentationStateRecord(
            path=item.path,
            sop_instance_uid=item.sop_instance_uid,
            referenced_sop_instance_uid=item.referenced_sop_instance_uid,
            referenced_series_uids=frozenset(series_by_uid[item.referenced_sop_instance_uid]),
            referenced_sop_class_uids=frozenset(classes_by_uid[item.referenced_sop_instance_uid]),
            measurements=tuple(
                PresentationMeasurementRecord(
                    measurement_id=m.measurement_id,
                    tool_type=m.tool_type,
                    points=tuple(MeasurementPoint(x=p.x, y=p.y) for p in m.points),
                    label_lines=m.label_lines,
                )
                for m in item.measurements
            ),
            annotations=tuple(
                PresentationAnnotationRecord(
                    annotation_id=a.annotation_id,
                    tool_type=a.tool_type,
                    points=tuple(MeasurementPoint(x=p.x, y=p.y) for p in a.points),
                    text=a.text,
                    color=a.color,
                    size=a.size,
                )
                for a in item.annotations
            ),
        )
        for item in parsed
    ]
