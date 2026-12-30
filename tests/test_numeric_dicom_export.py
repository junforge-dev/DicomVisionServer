import base64
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from fastapi import HTTPException
from pydicom import dcmread
from pydicom.uid import Comprehensive3DSRStorage, EnhancedSRStorage, GrayscaleSoftcopyPresentationStateStorage

from app.schemas.slice import SliceRequest
from app.schemas.view import NumericViewExportSnapshot, ExportMeasurementQuantity, NumericExportAnnotation, ViewExportOverlaysPayload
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


def assert_perimeter_num(report, expected, unit):
    items = [n for n in report.ContentSequence[0].ContentSequence if n.ValueType == "NUM"
             and n.ConceptNameCodeSequence[0].CodeMeaning.lower() == "perimeter"]
    assert len(items) == 1
    concept = items[0].ConceptNameCodeSequence[0]
    assert (concept.CodingSchemeDesignator, concept.CodeValue) == ("SCT", "131191004")
    measured = items[0].MeasuredValueSequence[0]
    assert measured.FloatingPointValue == pytest.approx(expected, rel=1e-13)
    units = measured.MeasurementUnitsCodeSequence[0]
    assert (units.CodingSchemeDesignator, units.CodeValue) == ("UCUM", unit)


def remove_spacing(series_id):
    series = series_registry.get(series_id)
    for i in range(len(series.instances)):
        _, cached = viewer_service._get_indexed_instance_and_cache(series, i)
        del cached.dataset.PixelSpacing


@pytest.mark.parametrize("unit,code", [("mm","mm"), ("px","{pixel}")])
def test_numeric_freeform_sr_codes_raw_perimeter_not_rounded_label(volume_series, unit, code):
    if unit == "px":
        remove_spacing(volume_series[0])
    view = create_view(volume_series[0], "Stack")
    _, snapshot = snapshot_for(view)
    item = snapshot.measurements[0]
    item.tool_type = "freeform"
    item.pixel_points = [(1,1),(4,1),(2,3),(1,1)]
    points = np.array(item.pixel_points) * ((.5,2) if unit == "mm" else (1,1))
    perimeter = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    item.label_lines = [f"Perimeter {perimeter:.1f} {unit}"]
    item.quantities = [ExportMeasurementQuantity(name="Perimeter", value=perimeter, unit=unit)]
    assert_perimeter_num(export(view, snapshot, "dicom-sr"), perimeter, code)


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


@pytest.mark.parametrize("kind", ["dicom-sr", "dicom-gsps"])
@pytest.mark.parametrize("numeric", [False, True])
def test_structured_export_rechecks_source_conflicts_after_encoding(volume_series, tmp_path, monkeypatch, kind, numeric):
    from app.schemas.dicom import LoadFolderRequest
    from app.services import numeric_dicom_export
    from app.services.viewer import export as legacy_export

    view = create_view(volume_series[0], "Stack")
    _, snapshot = snapshot_for(view, index=1)
    view.current_index = 1
    source = series_registry.get(view.series_id, view.workspace_id).instances[1]
    incoming = tmp_path / "later-import"
    incoming.mkdir()
    collision = dcmread(source.path)
    collision.PixelData = (collision.pixel_array + 10).astype("<i2").tobytes()
    collision.save_as(incoming / "different.dcm", enforce_file_format=True)
    module = numeric_dicom_export if numeric else legacy_export
    name = "build_measurement_sr_dicom_bytes" if kind == "dicom-sr" else "build_gsps_dicom_bytes"
    encode = getattr(module, name)

    def import_during_export(*args, **kwargs):
        encoded = encode(*args, **kwargs)
        series_registry.load_folder(LoadFolderRequest(folderPath=str(incoming)), workspace_id=view.workspace_id)
        return encoded

    monkeypatch.setattr(module, name, import_during_export)
    view.width, view.height = 4, 12  # Native physical extent, no letterbox in the live path.
    overlays = ViewExportOverlaysPayload(measurements=[dict(measurementId="line", toolType="line",
        points=[dict(x=.25, y=.25), dict(x=.75, y=.75)], labelLines=["Length 2 mm"])])
    with pytest.raises(HTTPException) as caught:
        viewer_service.export_view_by_id(view.view_id, kind, workspace_id=view.workspace_id,
            client_snapshot=snapshot if numeric else None, overlays=None if numeric else overlays)
    assert caught.value.status_code == 409


@pytest.mark.parametrize("reregister", [False, True])
def test_numeric_sr_rejects_source_replaced_after_sampling(volume_series, monkeypatch, reregister):
    from app.schemas.dicom import LoadFolderRequest
    from app.services import slice_service

    view = create_view(volume_series[0], "Stack")
    _, snapshot = snapshot_for(view)
    source = series_registry.get(view.series_id, view.workspace_id).instances[1].path
    sample = slice_service.sample_view

    def sample_and_reload(*args, **kwargs):
        frame = sample(*args, **kwargs)
        replacement = dcmread(source)
        replacement.PatientID = "REPLACEMENT"
        replacement.save_as(source, enforce_file_format=True)
        if reregister:
            series_registry.load_folder(LoadFolderRequest(folderPath=str(source.parent)), workspace_id=view.workspace_id)
        return frame

    monkeypatch.setattr(slice_service, "sample_view", sample_and_reload)
    with pytest.raises(HTTPException) as caught:
        export(view, snapshot, "dicom-sr")
    assert caught.value.status_code == 409


@pytest.mark.parametrize("numeric", [False, True])
def test_secondary_capture_rejects_patient_change_after_pixels_were_captured(volume_series, monkeypatch, numeric):
    from app.services import slice_service

    view = create_view(volume_series[0], "Stack")
    _, snapshot = snapshot_for(view)
    view.current_index = 1
    bitmap = io.BytesIO()
    Image.new("RGB", (snapshot.width, snapshot.height)).save(bitmap, "PNG")
    snapshot.image_png = base64.b64encode(bitmap.getvalue()).decode()
    path = series_registry.get(view.series_id, view.workspace_id).instances[1].path
    target, method = (slice_service, "sample_view") if numeric else (viewer_service, "_render_by_view_type")
    capture_pixels = getattr(target, method)

    def replace_source(*args, **kwargs):
        pixels = capture_pixels(*args, **kwargs)
        replacement = dcmread(path)
        replacement.PatientID = "CHANGED-AFTER-CAPTURE"
        replacement.save_as(path, enforce_file_format=True)
        return pixels

    monkeypatch.setattr(target, method, replace_source)
    with pytest.raises(HTTPException) as caught:
        viewer_service.export_view_by_id(view.view_id, "dicom", workspace_id=view.workspace_id,
                                         client_snapshot=snapshot if numeric else None)
    assert caught.value.status_code == 409


def test_mpr_sr_uses_patient_coordinates_not_reference_image_pixels(volume_series):
    view = create_view(volume_series[0], "AX")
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


def test_legacy_mpr_freeform_sr_uses_same_patient_plane_as_numeric_frame(volume_series):
    from app.schemas.view import ViewOperationRequest
    from app.services.measurement_geometry import freeform_pixel_boundary
    view = create_view(volume_series[0], "COR")
    frame, _ = snapshot_for(view)
    viewer_service._handle_measurement(view, ViewOperationRequest(viewId=view.view_id,opType="measurement",
        subOpType="freeform",measurementId="m1",points=[dict(x=.4,y=.4),dict(x=.55,y=.54),dict(x=.4,y=.54)]))
    overlays = ViewExportOverlaysPayload(measurements=[dict(measurementId="m1",toolType="freeform",points=[])])
    def report(kind):
        return dcmread(io.BytesIO(viewer_service.export_view_by_id(view.view_id,kind,overlays=overlays,
                                                                   workspace_id=view.workspace_id).file_bytes))
    doc = report("dicom-sr")
    graphic = next(n for n in doc.ContentSequence[0].ContentSequence if n.ValueType == "SCOORD3D")
    assert doc.SOPClassUID == Comprehensive3DSRStorage
    assert graphic.ReferencedFrameOfReferenceUID == frame.header.geometry.frame_of_reference_uid
    controls = view.measurements[0].points
    outline = freeform_pixel_boundary(tuple((p.x,p.y) for p in controls),"smooth")
    expected = np.array([[x,y,0,1] for x,y in (*outline,outline[0])]) @ np.array(frame.header.geometry.pixel_to_patient).T
    np.testing.assert_allclose(np.array(graphic.GraphicData).reshape(-1,3),expected[:,:3],atol=1e-5)
    assert_perimeter_num(doc, np.linalg.norm(np.diff(expected[:,:3], axis=0), axis=1).sum(), "mm")
    with pytest.raises(HTTPException,match="Secondary Capture"):
        report("dicom-gsps")
    view.mpr_mip.enabled = True
    with pytest.raises(HTTPException,match="Secondary Capture"):
        report("dicom-sr")


@pytest.mark.parametrize("unit,scale,code", [("mm",(.5,2),"mm"), ("px",(1,1),"{pixel}")])
def test_legacy_freeform_does_not_upgrade_polygon_on_edit_or_export_it_on_another_slice(volume_series, unit, scale, code):
    from app.schemas.view import ViewOperationRequest
    if unit == "px":
        remove_spacing(volume_series[0])
    view = create_view(volume_series[0], "Stack")
    _, _, transform, width, height = viewer_service._build_hover_mapping_context(view)
    source = np.array([(1.,1.),(4.,3.),(1.,3.)])
    canvas = source @ transform.matrix[:2,:2].T + transform.matrix[:2,2]
    op = ViewOperationRequest(viewId=view.view_id,opType="measurement",subOpType="freeform",
        measurementId="p",freeformMode="polygon",points=[dict(x=x/width,y=y/height) for x,y in canvas])
    expected = np.linalg.norm(np.diff(np.vstack((source,source[0])),axis=0) * scale,axis=1).sum()
    preview = viewer_service._build_measurement_preview(view,op)
    assert preview["metrics"]["perimeter"] == pytest.approx(expected)
    assert f"Perimeter {expected:.1f} {unit}" in preview["labelLines"]
    viewer_service._handle_measurement(view,op)
    assert view.measurements[0].metrics.perimeter == pytest.approx(expected)
    assert tuple(preview["labelLines"]) == view.measurements[0].label_lines
    viewer_service._handle_measurement(view,op.model_copy(update={"freeform_mode":"smooth"}))
    assert view.measurements[0].freeform_mode == "polygon"
    overlays = ViewExportOverlaysPayload(measurements=[dict(measurementId="p",toolType="freeform",points=[])])
    def report():
        return dcmread(io.BytesIO(viewer_service.export_view_by_id(view.view_id,"dicom-sr",overlays=overlays,
                                                                   workspace_id=view.workspace_id).file_bytes))
    sr = report()
    assert_perimeter_num(sr, expected, code)
    geom = next(n for n in sr.ContentSequence[0].ContentSequence if n.ValueType=="SCOORD")
    np.testing.assert_allclose(np.asarray(geom.GraphicData).reshape(-1,2),np.vstack((source,source[0]))+.5)
    view.current_index = (view.current_index+1)%5
    with pytest.raises(HTTPException) as exc:
        report()
    assert exc.value.status_code == 409


def test_uncalibrated_legacy_mpr_freeform_draft_uses_pixels(volume_series):
    from app.schemas.view import ViewOperationRequest
    remove_spacing(volume_series[0])
    view = create_view(volume_series[0], "AX")
    op = ViewOperationRequest(viewId=view.view_id, opType="measurement", subOpType="freeform",
        points=[dict(x=.4,y=.4),dict(x=.55,y=.54),dict(x=.4,y=.54)])
    draft = viewer_service._build_measurement_preview(view, op)
    assert draft["metrics"]["unit"] == "px"
    assert f"Perimeter {draft['metrics']['perimeter']:.1f} px" in draft["labelLines"]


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


@pytest.mark.parametrize("kind", ["png", "dicom"])
@pytest.mark.parametrize("tool", ["rect", "ellipse", "polyline", "freeform"])
def test_bitmap_burns_requested_numeric_outline_from_source_snapshot(volume_series, kind, tool):
    view = create_view(volume_series[0], "Stack")
    _, snapshot = snapshot_for(view)
    bitmap = io.BytesIO()
    Image.new("RGB", (320, 240)).save(bitmap, "PNG")
    snapshot.image_png = base64.b64encode(bitmap.getvalue()).decode()
    # First corner lies outside the viewport. Include a non-diagonal display affine.
    a, u, v = np.array([-20.,100.]), np.array([140.,-80.]), np.array([70.,90.])
    if tool == "rect":
        outline = np.array([a,a+u,a+u+v,a+v,a])
    elif tool == "freeform":
        outline = np.array([a,a+u,a+u+v,a+.5*u+.2*v,a+v,a])
    elif tool == "polyline":
        outline = np.array([a,a+u,a+u+v])
    else:
        theta = np.linspace(0, 2*np.pi, 65)
        outline = a+(u+v)/2 + np.cos(theta[:,None])*u/2 + np.sin(theta[:,None])*v/2
    snapshot.screen_to_pixel = (.025,.01,-.015,.03,1.,-.5)
    points = outline @ np.array([[.025,.01],[-.015,.03]]) + [1.,-.5]
    snapshot.measurements[0].pixel_points = list(map(tuple, points))
    snapshot.measurements[0].tool_type = tool
    overlays = ViewExportOverlaysPayload(measurements=[dict(measurementId="m1",toolType=tool,points=[],labelLines=[])])
    def pixels(overlays):
        data = viewer_service.export_view_by_id(view.view_id, kind, client_snapshot=snapshot, overlays=overlays,
                                               workspace_id=view.workspace_id).file_bytes
        return np.asarray(Image.open(io.BytesIO(data))) if kind=="png" else dcmread(io.BytesIO(data)).pixel_array
    rgb = pixels(overlays)
    probes = (outline[:-1] + outline[1:])/2 if tool != "ellipse" else outline[::8]
    for x,y in probes:
        if 2<x<317 and 2<y<237:
            assert rgb[round(y)-1:round(y)+2,round(x)-1:round(x)+2,2].max() > 200
    assert rgb[105,85].max()==0  # Empty interior, not a filled bounding box.
    assert not pixels(ViewExportOverlaysPayload()).any()
    snapshot.screen_to_pixel = None
    with pytest.raises(HTTPException, match="captured display projection"):
        pixels(overlays)
    overlays.measurements[0].measurement_id = "not-in-this-frame"
    with pytest.raises(HTTPException) as error:
        pixels(overlays)
    assert error.value.status_code == 409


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
    from app.schemas.dicom import LoadFolderRequest

    series = series_registry.get(volume_series[0])
    for instance in series.instances:
        dataset = dcmread(instance.path)
        del dataset.FrameOfReferenceUID
        dataset.save_as(instance.path, enforce_file_format=True)
    series_registry.load_folder(LoadFolderRequest(folderPath=series.folder_path))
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


@pytest.mark.parametrize(("function", "width", "center"), [("SIGMOID", 4., 0.), ("LINEAR", 1., 1.)])
def test_gsps_preserves_current_numeric_window_function(volume_series, function, width, center):
    view = create_view(volume_series[0], "Stack")
    _, snapshot = snapshot_for(view)
    layer = snapshot.display.layers["image"]
    layer.width, layer.center, layer.window_function = width, center, function
    voi = export(view, snapshot, "dicom-gsps").SoftcopyVOILUTSequence[0]
    assert (voi.VOILUTFunction, voi.WindowWidth, voi.WindowCenter) == (function, width / layer.scale,
                                                                      (center - layer.offset) / layer.scale)
