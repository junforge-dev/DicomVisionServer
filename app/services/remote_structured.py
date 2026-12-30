"""Map remote canvas controls to original image coordinates for DICOM SR and GSPS."""
from __future__ import annotations

import numpy as np
from fastapi import HTTPException

from app.models.measurement import MeasurementMetrics
from app.schemas.view import ExportMeasurementQuantity
from app.services.measurement_utils import build_measurement_metrics
from app.services.measurement_geometry import open_curve_pixel_path
from app.services.pseudocolor import DEFAULT_PSEUDOCOLOR_PRESET


def measurement_quantities(metrics: MeasurementMetrics, unit: str | None, tool: str) -> list[ExportMeasurementQuantity]:
    """Keep NUM values independent of rounded or localized display labels."""
    angle = metrics.angle_degrees
    alignment = tool in {"alignment-horizontal", "alignment-vertical"}
    values = (
        ("Deviation" if alignment else "Angle", abs(angle) if alignment and angle is not None else angle, "deg"),
        ("Length", metrics.length, metrics.unit),
        ("Width", metrics.width, metrics.unit),
        ("Height", metrics.height, metrics.unit),
        ("Perimeter", metrics.perimeter, metrics.unit),
        ("Area", metrics.area, metrics.area_unit),
        ("Sample count", metrics.sample_count, "1"),
        ("Mean", metrics.mean, unit or ""),
        ("SD", metrics.standard_deviation, unit or ""),
        ("Min", metrics.minimum, unit or ""),
        ("Max", metrics.maximum, unit or ""),
    )
    return [
        ExportMeasurementQuantity(name=name, value=value, unit=units)
        for name, value, units in values if value is not None
    ]


def _outline(tool, points):
    if tool in {"rect", "ellipse"}:
        if len(points) != 2:
            raise HTTPException(422, "An ROI requires two source control points.")
        (x0, y0), (x1, y1) = points
        if tool == "rect":
            return np.asarray([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
        start, end = points
        theta = np.linspace(0, 2 * np.pi, 65)
        return (start + end) / 2 + (end - start) / 2 * np.column_stack((np.cos(theta), np.sin(theta)))
    if tool == "curve":
        return np.asarray(open_curve_pixel_path(tuple(map(tuple, points))))
    return points


def original_image_overlays(service, view, overlays, reference, export_format):
    if export_format == "dicom-gsps" and (
        int(getattr(reference, "SamplesPerPixel", 1)) != 1
        or getattr(reference, "PhotometricInterpretation", None) not in {"MONOCHROME1", "MONOCHROME2"}
        or view.pseudocolor_preset != DEFAULT_PSEUDOCOLOR_PRESET
    ):
        raise HTTPException(422, detail={
            "code": "gsps-requires-grayscale",
            "message": "GSPS requires an original grayscale display. Export DICOM Secondary Capture instead.",
        })
    if not overlays or not (overlays.measurements or overlays.annotations):
        return overlays
    cols, rows, transform, width, height = service._build_hover_mapping_context(view, workspace_id=view.workspace_id)
    if not cols or not rows or not width or not height:
        raise HTTPException(409, "No source image is available for these overlays.")
    inverse, offset = transform.inverse_components()
    current_sop = getattr(reference, "SOPInstanceUID", None)
    if not current_sop or int(getattr(reference, "NumberOfFrames", 1)) != 1:
        raise HTTPException(422, "A single original image with a SOP instance is required.")
    records = {record.measurement_id: record for record in view.measurements}
    arrows = {record.annotation_id: record for record in view.annotations}

    # Resolve at most one current source plane per export. A series drawing
    # may have been created on a different slice or with a different PET unit.
    source = None

    def resolve(item, record):
        nonlocal source
        if item.tool_type == "freeform" and hasattr(item, "measurement_id"):
            # Dedicated freeform path has already validated and sampled the saved ROI.
            return item
        graphic = None
        if record is not None:
            context = record.slice_context
            if (record.tool_type != item.tool_type or context.kind != "stack" or
                    (record.scope != "series" and (context.slice_index != view.current_index or
                                                  context.sop_instance_uid != current_sop))):
                raise HTTPException(409, "The drawing does not belong to the current source image.")
            points = np.asarray([(p.x, p.y) for p in record.points])
        elif item.points:
            # Older clients may supply controls without a server record. Invert the
            # exact settled transform, including letterboxing, spacing, flips and pan.
            canvas = np.asarray([(p.x * width, p.y * height) for p in item.points])
            points = canvas @ inverse.T + offset
        elif item.graphic_points:
            # Existing explicit DICOM PIXEL paths are already complete outlines.
            graphic = np.asarray(item.graphic_points)
        else:
            raise HTTPException(422, "Structured export requires source controls or image coordinates.")
        if graphic is None:
            graphic = _outline(item.tool_type, points) + .5
        bounds = np.array([cols, rows])
        if (not graphic.size or not np.isfinite(graphic).all() or np.any(graphic < -1e-6)
                or np.any(graphic > bounds + 1e-6)):
            raise HTTPException(422, detail={
                "code": "drawing-outside-source",
                "message": "Drawing extends beyond the source image. Export DICOM Secondary Capture instead.",
            })
        update = {"graphic_points": np.clip(graphic, 0, bounds).tolist()}
        if hasattr(item, "patient_points"):
            update.update(patient_points=None, frame_of_reference_uid=None)
        if record is not None and hasattr(item, "measurement_id"):
            if source is None:
                pixels, spacing, context = service._resolve_measurement_source_context(view)
                if (context.kind != "stack" or context.slice_index != view.current_index
                        or context.sop_instance_uid != current_sop or pixels.shape[:2] != (rows, cols)):
                    raise HTTPException(409, "Measurement source changed before export.")
                source = pixels, spacing, service._resolve_measurement_intensity_unit(view)
            pixels, spacing, unit = source
            metrics, labels = build_measurement_metrics(
                record.tool_type, record.points, pixels, spacing, intensity_unit=unit,
            )
            update.update(
                label_lines=list(labels), quantities=measurement_quantities(metrics, unit, record.tool_type),
            )
        return item.model_copy(update=update)

    return overlays.model_copy(update={
        "measurements": [resolve(item, records.get(item.measurement_id)) for item in overlays.measurements],
        "annotations": [resolve(item, arrows.get(item.annotation_id)) for item in overlays.annotations],
    })
