from __future__ import annotations

import io

from fastapi import HTTPException
from pydicom import dcmread, dcmwrite
from pydicom.sequence import Sequence
from pydicom.dataset import Dataset
from isotome_core.errors import IsotomeValueError
from isotome_core.sr import (
    SrDocumentMetadata,
    SrMeasurement,
    SrQuantity,
    build_measurement_sr_bytes,
)

from app.core.patient_identity import derived_image_reference, is_linkable_uid
from app.models.viewer import SeriesRecord, ViewRecord
from app.schemas.view import ViewExportOverlaysPayload
from app.services.measurement_geometry import open_curve_pixel_path

DICOMVISION_CODE_SCHEME = "99DICOMVISION"

_DICOMVISION_SR_METADATA = SrDocumentMetadata(
    manufacturer="DicomVision",
    series_description="DicomVision Measurement Report",
    coding_scheme=DICOMVISION_CODE_SCHEME,
)


def with_volume_evidence(content: bytes, series: SeriesRecord) -> bytes:
    # A resampled SCOORD3D item belongs to the volume's patient frame. The
    # first source file supplies the report header, not unique plane evidence.
    report = dcmread(io.BytesIO(content))
    studies = getattr(report, "CurrentRequestedProcedureEvidenceSequence", ())
    if len(studies) != 1 or studies[0].StudyInstanceUID != series.study_instance_uid:
        raise HTTPException(409, "The report study does not match the sampled volume.")
    sources = studies[0].ReferencedSeriesSequence
    if len(sources) != 1 or sources[0].SeriesInstanceUID != series.series_instance_uid:
        raise HTTPException(409, "The report series does not match the sampled volume.")
    references = []
    seen = set()
    for instance in series.instances:
        if (instance.sop_instance_uid in seen or not all(
            is_linkable_uid(uid)
            for uid in (instance.sop_class_uid, instance.sop_instance_uid)
        )):
            raise HTTPException(409, "The volume has ambiguous or missing source references.")
        seen.add(instance.sop_instance_uid)
        item = Dataset()
        item.ReferencedSOPClassUID = instance.sop_class_uid
        item.ReferencedSOPInstanceUID = instance.sop_instance_uid
        references.append(item)
    sources[0].ReferencedSOPSequence = Sequence(references)
    output = io.BytesIO()
    dcmwrite(output, report, enforce_file_format=True)
    return output.getvalue()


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
            derived_image_reference(reference_dataset),
            reference_size=fallback_size,
            metadata=_DICOMVISION_SR_METADATA,
            curve_flattener=open_curve_pixel_path,
        )
    except IsotomeValueError as exc:
        if exc.code == "sr.noMeasurements":
            raise HTTPException(status_code=400, detail="No measurements available for DICOM SR export") from exc
        raise
