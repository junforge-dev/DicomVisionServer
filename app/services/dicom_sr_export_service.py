from __future__ import annotations

from fastapi import HTTPException
from pydicom.dataset import Dataset
from radforge_core.errors import RadForgeValueError
from radforge_core.sr import (
    SrDocumentMetadata,
    SrMeasurement,
    SrQuantity,
    build_measurement_sr_bytes,
)

from app.models.viewer import ViewRecord
from app.schemas.view import ViewExportOverlaysPayload
from app.services.measurement_geometry import open_curve_pixel_path

DICOMVISION_CODE_SCHEME = "99DICOMVISION"

_DICOMVISION_SR_METADATA = SrDocumentMetadata(
    manufacturer="DicomVision",
    series_description="DicomVision Measurement Report",
    coding_scheme=DICOMVISION_CODE_SCHEME,
)


def build_measurement_sr_dicom_bytes(
    view: ViewRecord,
    overlays: ViewExportOverlaysPayload | None,
    reference_dataset: Dataset | None,
) -> bytes:
    raw_measurements = list(overlays.measurements if overlays else [])
    measurements = [
        SrMeasurement(
            measurement_id=item.measurement_id,
            tool_type=item.tool_type,
            points=tuple((float(pt.x), float(pt.y)) for pt in item.points),
            label_lines=tuple(item.label_lines),
            graphic_points=None if item.graphic_points is None else tuple(item.graphic_points),
            patient_points=None if item.patient_points is None else tuple(item.patient_points),
            frame_of_reference_uid=item.frame_of_reference_uid,
            quantities=(
                None
                if item.quantities is None
                else tuple(SrQuantity(name=q.name, value=float(q.value), unit=q.unit) for q in item.quantities)
            ),
        )
        for item in raw_measurements
    ]
    fallback_size = (int(view.width or 0), int(view.height or 0))
    try:
        return build_measurement_sr_bytes(
            measurements,
            reference_dataset,
            reference_size=fallback_size,
            metadata=_DICOMVISION_SR_METADATA,
            curve_flattener=open_curve_pixel_path,
        )
    except RadForgeValueError as exc:
        if exc.code == "sr.noMeasurements":
            raise HTTPException(status_code=400, detail="No measurements available for DICOM SR export") from exc
        raise
