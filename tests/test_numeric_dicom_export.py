import io
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread
from pydicom.uid import Comprehensive3DSRStorage, EnhancedSRStorage, GrayscaleSoftcopyPresentationStateStorage

from app.schemas.slice import SliceRequest
from app.schemas.view import NumericViewExportSnapshot, ExportMeasurementQuantity, NumericExportAnnotation
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from app.services.series_registry import series_registry
from app.services.dicom_gsps_import_service import parse_gsps_dataset
from tests.test_numeric_slice import volume_series, create_view


def snapshot_for(view, *, index=1):
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=index if view.view_type == "Stack" else None), view.workspace_id)
    snapshot = NumericViewExportSnapshot(
        frameId=frame.header.frame_id, dataVersion=frame.header.data_version,
        sliceIndex=index if view.view_type == "Stack" else None,
        expectedMprRevision=frame.header.metadata.get("mprRevision"),
        width=320, height=240,
        measurements=[dict(measurementId="m1", toolType="line", layer="image", pixelPoints=[[1, 1], [3, 4]], labelLines=["Length 6.08 mm"])],
        display=dict(layers=dict(image=dict(width=.25, center=.125, scale=1, offset=0, preset="bw", invert=False)),
                     transform=dict(zoom=1, pan=[0, 0], rotation=0, flipX=False, flipY=False)),
        screenToPixel=[.025, 0, 0, .025, -.5, -.5])
    return frame, snapshot


def export(view, snapshot, kind):
    return dcmread(io.BytesIO(viewer_service.export_view_by_id(view.view_id, kind, client_snapshot=snapshot, workspace_id=view.workspace_id).file_bytes))


def test_sr_source_coordinates_and_reference_follow_requested_frame(volume_series, monkeypatch):
    view = create_view(volume_series[0], "Stack")
    frame, snapshot = snapshot_for(view)
    original_index = view.current_index
    monkeypatch.setattr(viewer_service, "_render_by_view_type", lambda *a, **kw: pytest.fail("must not render legacy state"))
    report = export(view, snapshot, "dicom-sr")
    assert report.SOPClassUID == EnhancedSRStorage
    graphic = next(item for item in report.ContentSequence[0].ContentSequence if item.ValueType == "SCOORD")
    assert list(graphic.GraphicData) == [1.5, 1.5, 3.5, 4.5]
    reference = graphic.ContentSequence[0]
    assert reference.ValueType == "IMAGE" and reference.RelationshipType == "SELECTED FROM"
    assert reference.ReferencedSOPSequence[0].ReferencedSOPInstanceUID == frame.header.metadata["sourceSopInstanceUid"]
    assert view.current_index == original_index


def test_mpr_sr_uses_patient_coordinates_not_reference_image_pixels(volume_series):
    view = create_view(volume_series[0], "AX")
    series = series_registry.get(volume_series[0])
    for index in range(len(series.instances)):
        _, cached = viewer_service._get_indexed_instance_and_cache(series, index)
        cached.dataset.FrameOfReferenceUID = "1.2.826.0.1.3680043.10.999.1"
    frame, snapshot = snapshot_for(view)
    report = export(view, snapshot, "dicom-sr")
    assert report.SOPClassUID == Comprehensive3DSRStorage
    graphic = next(item for item in report.ContentSequence[0].ContentSequence if item.ValueType == "SCOORD3D")
    expected = (np.array(frame.header.geometry.pixel_to_patient) @ np.array([[1,1,0,1],[3,4,0,1]]).T).T[:, :3]
    np.testing.assert_allclose(np.array(graphic.GraphicData).reshape(-1, 3), expected, atol=1e-5)
    assert graphic.ReferencedFrameOfReferenceUID == frame.header.geometry.frame_of_reference_uid
    assert not hasattr(graphic, "ReferencedSOPSequence")


def test_gsps_keeps_subunit_window_source_geometry_and_display_transform(volume_series):
    view = create_view(volume_series[0], "Stack")
    frame, snapshot = snapshot_for(view)
    snapshot.display.transform.rotation = 90
    snapshot.display.transform.flip_x = True
    report = export(view, snapshot, "dicom-gsps")
    assert report.SOPClassUID == GrayscaleSoftcopyPresentationStateStorage
    assert report.ImageRotation == 270 and report.ImageHorizontalFlip == "Y"
    assert report.SoftcopyVOILUTSequence[0].WindowWidth == .25
    assert report.SoftcopyVOILUTSequence[0].VOILUTFunction == "LINEAR_EXACT"
    assert report.ReferencedSeriesSequence[0].ReferencedImageSequence[0].ReferencedSOPInstanceUID == frame.header.metadata["sourceSopInstanceUid"]
    assert list(report.GraphicAnnotationSequence[0].GraphicObjectSequence[0].GraphicData) == [1.5,1.5,3.5,4.5]
    assert list(report.DisplayedAreaSelectionSequence[0].PresentationPixelSpacing) == [2, .5]


def test_structured_export_rejects_stale_frame_and_unrepresentable_gsps(volume_series):
    view = create_view(volume_series[0], "Stack")
    _, snapshot = snapshot_for(view)
    with pytest.raises(HTTPException) as error:
        export(view, snapshot.model_copy(update={"frame_id": "stale"}), "dicom-sr")
    assert error.value.status_code == 409
    snapshot.display.transform.rotation = 37
    with pytest.raises(HTTPException, match="multiples of 90"):
        export(view, snapshot, "dicom-gsps")
    snapshot.display.transform.rotation = 0
    snapshot.display.layers["image"].preset = "hotiron"
    with pytest.raises(HTTPException, match="pseudocolor"):
        export(view, snapshot, "dicom-gsps")


def test_rotated_rect_outline_is_not_rebuilt_as_axis_aligned(volume_series):
    view = create_view(volume_series[0], "Stack")
    _, snapshot = snapshot_for(view)
    snapshot.measurements[0].tool_type = "rect"
    snapshot.measurements[0].pixel_points = [(1, 2), (3, 1), (4, 3), (2, 4), (1, 2)]
    report = export(view, snapshot, "dicom-gsps")
    expected = (np.array(snapshot.measurements[0].pixel_points) + .5).ravel()
    np.testing.assert_allclose(report.GraphicAnnotationSequence[0].GraphicObjectSequence[0].GraphicData, expected)
    restored = parse_gsps_dataset(report, Path("synthetic-gsps.dcm"))[0].measurements[0]
    np.testing.assert_allclose([(point.x, point.y) for point in restored.points], snapshot.measurements[0].pixel_points)


def test_sr_keeps_full_precision_and_pet_unit_semantics(volume_series):
    view = create_view(volume_series[0], "Stack")
    _, snapshot = snapshot_for(view)
    snapshot.measurements[0].label_lines = ["Mean 0.123 g/ml (SUVbw)"]
    snapshot.measurements[0].quantities = [ExportMeasurementQuantity(name="mean", value=.12345678912345, unit="g/ml (SUVbw)")]
    report = export(view, snapshot, "dicom-sr")
    numbers = [item for item in report.ContentSequence[0].ContentSequence if item.ValueType == "NUM"]
    assert len(numbers) == 1
    value = numbers[0].MeasuredValueSequence[0]
    assert value.FloatingPointValue == .12345678912345
    assert value.MeasurementUnitsCodeSequence[0].CodeValue == "g/ml"
    assert value.MeasurementUnitsCodeSequence[0].CodingSchemeDesignator == "UCUM"


def test_mpr_without_frame_of_reference_is_rejected_instead_of_inventing_one(volume_series):
    # Remove the positive phantom's reference before any view or cache reads.
    for instance in series_registry.get(volume_series[0]).instances:
        dataset = dcmread(instance.path)
        del dataset.FrameOfReferenceUID
        dataset.save_as(instance.path, enforce_file_format=True)
    view = create_view(volume_series[0], "AX")
    frame, snapshot = snapshot_for(view)
    assert frame.header.geometry.frame_of_reference_uid is None
    with pytest.raises(HTTPException, match="FrameOfReferenceUID"):
        export(view, snapshot, "dicom-sr")


def test_gsps_exports_annotation_only_snapshot_without_legacy_overlays(volume_series):
    view = create_view(volume_series[0], "Stack")
    _, snapshot = snapshot_for(view)
    snapshot.measurements = []
    snapshot.annotations = [NumericExportAnnotation(annotationId="a1", toolType="arrow", text="Review", pixelPoints=[(1, 2), (3, 4)])]
    report = export(view, snapshot, "dicom-gsps")
    annotation = report.GraphicAnnotationSequence[0]
    assert annotation.GraphicLayer == "ANNOT"
    assert list(annotation.GraphicObjectSequence[0].GraphicData) == [1.5, 2.5, 3.5, 4.5]
    assert annotation.TextObjectSequence[0].UnformattedTextValue == "Review"
    assert list(annotation.TextObjectSequence[0].AnchorPoint) == [3.5, 4.5]
