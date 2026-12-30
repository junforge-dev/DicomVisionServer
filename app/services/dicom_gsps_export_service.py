"""GSPS export adapter delegating DICOM presentation-state serialization to isotome_core.gsps."""
from __future__ import annotations

from io import BytesIO

from fastapi import HTTPException
from pydicom import dcmread
from pydicom.dataset import Dataset
from isotome_core.dicom_loader import source_voi_lut
from isotome_core.errors import IsotomeValueError
from isotome_core.gsps import (
    GSPS_ANNOTATION_LAYER,
    GSPS_MEASUREMENT_LAYER,
    GspsOverlayInput,
    build_gsps_dicom_bytes as _build_gsps_dicom_bytes,
)

from app.core.patient_identity import (
    PATIENT_ID_NAMESPACE as _NAMESPACE,
    PATIENT_ID_NAMESPACE_TAGS as _NAMESPACE_TAGS,
    derived_image_reference,
    patient_id_scope,
)
from app.models.viewer import ViewRecord
from app.schemas.view import ViewExportOverlaysPayload
from app.services.measurement_geometry import open_curve_pixel_path

__all__ = ["GSPS_ANNOTATION_LAYER", "GSPS_MEASUREMENT_LAYER", "build_gsps_dicom_bytes"]

def build_gsps_dicom_bytes(
    view: ViewRecord,
    overlays: ViewExportOverlaysPayload | None,
    reference_dataset: Dataset | None,
    *,
    use_source_voi: bool | None = None,
) -> bytes:
    if view.view_type != "Stack":
        raise HTTPException(status_code=400, detail="DICOM GSPS export is only supported for Stack views")

    measurements = list(overlays.measurements if overlays else [])
    annotations = list(overlays.annotations if overlays else [])
    if not measurements and not annotations:
        raise HTTPException(status_code=400, detail="No annotations or measurements available for DICOM GSPS export")

    mapped_measurements = [
        GspsOverlayInput(
            overlay_id=item.measurement_id,
            tool_type=item.tool_type,
            points=tuple((float(pt.x), float(pt.y)) for pt in item.points),
            graphic_points=tuple((float(p[0]), float(p[1])) for p in item.graphic_points) if item.graphic_points else None,
            label_lines=tuple(item.label_lines),
        )
        for item in measurements
    ]
    mapped_annotations = [
        GspsOverlayInput(
            overlay_id=item.annotation_id,
            tool_type=item.tool_type,
            points=tuple((float(pt.x), float(pt.y)) for pt in item.points),
            graphic_points=tuple((float(p[0]), float(p[1])) for p in item.graphic_points) if item.graphic_points else None,
            text=item.text,
        )
        for item in annotations
    ]

    if use_source_voi is None:
        use_source_voi = view.prefer_voi_lut
    reference_dataset = derived_image_reference(reference_dataset)
    try:
        data = _build_gsps_dicom_bytes(
            voi_lut=source_voi_lut(reference_dataset) if use_source_voi else None,
            measurements=mapped_measurements,
            annotations=mapped_annotations,
            reference_dataset=reference_dataset,
            fallback_size=(int(view.width or 1), int(view.height or 1)),
            manufacturer="DicomVision",
            content_label="DICOMVISION",
            content_description="DicomVision annotations and measurements",
            content_creator_name="DicomVision",
            series_description="DicomVision Presentation State",
            implementation_version_name="DV_GSPS_2",
            curve_sampler=open_curve_pixel_path,
        )
        # Older kernels copy PatientID but omit its namespace. Only carry
        # qualifiers from the actual reference and never infer a missing ID.
        if reference_dataset is None or _NAMESPACE_TAGS.isdisjoint(reference_dataset.keys()):
            return data
        scope = patient_id_scope(reference_dataset)
        if scope is None:
            raise HTTPException(422, "Cannot export GSPS with ambiguous patient ID qualifiers.")
        result = dcmread(BytesIO(data))
        if (result.get("PatientID") != reference_dataset.PatientID
                or str(result.get("PatientIdentityRemoved", "")).strip().upper() == "YES"):
            return data
        if all(result.get(name) == reference_dataset.get(name) for name in _NAMESPACE):
            return data
        for name in _NAMESPACE:
            if name in reference_dataset:
                setattr(result, name, reference_dataset.get(name))
        output = BytesIO()
        result.save_as(output, enforce_file_format=True)
        return output.getvalue()
    except IsotomeValueError as exc:
        if exc.code == "gsps.missing_reference":
            raise HTTPException(status_code=400, detail="DICOM GSPS export requires a source DICOM image reference") from exc
        if exc.code == "gsps.missing_study_or_series_uid":
            raise HTTPException(status_code=400, detail="Source DICOM image is missing StudyInstanceUID or SeriesInstanceUID") from exc
        raise HTTPException(status_code=400, detail=str(exc)) from exc
