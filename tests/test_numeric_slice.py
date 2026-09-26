import json
import struct

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydicom.dataset import Dataset

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewCreateRequest, ViewOperationRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice, sample_view, stack_geometry, _without_padding
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state


@pytest.fixture
def volume_series(tmp_path):
    _clear_viewer_state()
    volume = np.arange(5 * 6 * 8, dtype=np.int16).reshape(5, 6, 8) - 120
    write_ct_series(tmp_path, volume_hu=volume, spacing_zyx_mm=(3, 2, .5))
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    yield loaded.series_list[0].series_id, volume
    _clear_viewer_state()


def create_view(series_id, view_type):
    created = view_registry.create(ViewCreateRequest(seriesId=series_id, viewType=view_type, viewGroupKey="numeric"))
    view = view_registry.get(created.view_id)
    view.width, view.height = 320, 240
    return view


def test_stack_is_unwindowed_and_absolute_requests_are_idempotent(volume_series, monkeypatch):
    series_id, volume = volume_series
    view = create_view(series_id, "Stack")
    monkeypatch.setattr(viewer_service, "_encode_image", lambda *a, **k: pytest.fail("Numeric slices must not encode images"))
    request = SliceRequest(viewId=view.view_id, requestId="request", generation=3, sliceIndex=2)
    frame = request_slice(viewer_service, request, view.workspace_id)
    pixels = np.frombuffer(frame.pixels, dtype="<f4").reshape(6, 8)
    np.testing.assert_array_equal(pixels, volume[2])
    assert frame.header.geometry.spacing == (.5, 2)
    assert frame.header.generation == 3
    original_index = view.current_index
    view.window_width, view.window_center = .4, .2
    view.width, view.height = 1600, 900
    repeated = request_slice(viewer_service, request, view.workspace_id)
    assert repeated.pixels == frame.pixels
    assert repeated.header.frame_id == frame.header.frame_id
    assert view.current_index == original_index
    wire = frame.http_bytes()
    length = struct.unpack_from("<I", wire)[0]
    assert json.loads(wire[4:4+length])["requestId"] == "request"
    assert wire[4+length:] == frame.pixels


def test_http_numeric_slice_has_binary_contract_and_workspace_isolation(volume_series):
    from app.core.workspace import WORKSPACE_HEADER
    from app.main import fastapi_app

    series_id, _ = volume_series
    view = create_view(series_id, "Stack")
    client = TestClient(fastapi_app)
    payload = {"protocol": "slice-v1", "viewId": view.view_id, "sliceIndex": 2}
    response = client.post("/api/v1/view/slice", json=payload, headers={WORKSPACE_HEADER: view.workspace_id})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/vnd.dicomvision.slice-v1"
    size = struct.unpack_from("<I", response.content)[0]
    header = json.loads(response.content[4:4+size])
    assert header["frameId"] == response.headers["x-slice-frame-id"]
    assert header["metadata"]["slice_info"]["current"] == 2
    assert client.post("/api/v1/view/slice", json=payload, headers={WORKSPACE_HEADER: "another-workspace"}).status_code == 404


@pytest.mark.parametrize("view_type", ["AX", "COR", "SAG"])
def test_mpr_affine_maps_sample_centers_to_source_patient(volume_series, view_type):
    series_id, volume = volume_series
    view = create_view(series_id, view_type)
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    geometry = frame.header.geometry
    forward, inverse = np.array(geometry.pixel_to_patient), np.array(geometry.patient_to_pixel)
    np.testing.assert_allclose(inverse @ forward, np.eye(4), atol=1e-10)
    assert len(frame.pixels) == geometry.width * geometry.height * 4
    assert "imageFormat" not in frame.header.metadata
    with pytest.raises(HTTPException) as exc:
        sample_view(viewer_service, view, SliceRequest(viewId=view.view_id, expectedMprRevision=999))
    assert exc.value.status_code == 409


def test_missing_patient_geometry_does_not_invent_millimeters():
    geometry = stack_geometry(Dataset(), (7, 8))
    assert geometry.pixel_to_patient is None
    assert geometry.spacing is None


def test_padding_is_masked_after_modality_conversion():
    dataset = Dataset()
    dataset.PixelPaddingValue = 0
    dataset.PixelPaddingRangeLimit = 2
    dataset.RescaleSlope = 2
    dataset.RescaleIntercept = -10
    actual = _without_padding(np.array([[-10, -8, -6, -4, np.inf]], dtype=np.float32), dataset)
    np.testing.assert_array_equal(np.isnan(actual), [[True, True, True, False, True]])
    assert actual[0, 3] == -4


def test_numeric_export_uses_validated_current_bitmap_and_does_not_mutate_view(volume_series, monkeypatch):
    import base64
    import io
    import pydicom
    from PIL import Image
    from app.schemas.view import NumericViewExportSnapshot

    series_id, _ = volume_series
    view = create_view(series_id, "Stack")
    request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    original_index = view.current_index
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=1), view.workspace_id)
    image = Image.new("RGB", (17, 13), (20, 100, 230))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    snapshot = NumericViewExportSnapshot(frameId=frame.header.frame_id, dataVersion=frame.header.data_version,
        sliceIndex=1, width=17, height=13, imagePng=base64.b64encode(buffer.getvalue()).decode())
    monkeypatch.setattr(viewer_service, "_render_by_view_type", lambda *a, **k: pytest.fail("Must not render stale legacy state"))
    result = viewer_service.export_view_by_id(view.view_id, "png", workspace_id=view.workspace_id, client_snapshot=snapshot)
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(result.file_bytes))), np.asarray(image))
    build_sc = viewer_service._build_secondary_capture_dicom_bytes
    def checked_sc(view_snapshot, bitmap, reference):
        assert str(reference.SOPInstanceUID) == frame.header.metadata["sourceSopInstanceUid"]
        return build_sc(view_snapshot, bitmap, reference)
    monkeypatch.setattr(viewer_service, "_build_secondary_capture_dicom_bytes", checked_sc)
    sc_result = viewer_service.export_view_by_id(view.view_id, "dicom", workspace_id=view.workspace_id, client_snapshot=snapshot)
    sc = pydicom.dcmread(io.BytesIO(sc_result.file_bytes))
    np.testing.assert_array_equal(sc.pixel_array, np.asarray(image))
    assert view.current_index == original_index
    with pytest.raises(HTTPException) as exc:
        viewer_service.export_view_by_id(view.view_id, "png", workspace_id=view.workspace_id,
            client_snapshot=snapshot.model_copy(update={"slice_index": 2}))
    assert exc.value.status_code == 409
    with pytest.raises(HTTPException) as exc:
        viewer_service.export_view_by_id(view.view_id, "dicom-sr", workspace_id=view.workspace_id, client_snapshot=snapshot)
    assert exc.value.status_code == 422
    with pytest.raises(HTTPException) as exc:
        viewer_service.export_view_by_id(view.view_id, "png", workspace_id=view.workspace_id,
            client_snapshot=snapshot.model_copy(update={"width": 20}))
    assert exc.value.status_code == 422


def test_patient_crosshair_round_trip_after_model_rotation_ignores_server_canvas(volume_series):
    series_id, _ = volume_series
    view = create_view(series_id, "AX")
    request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    angle = np.deg2rad(32)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    viewer_service._set_mpr_model_rotation_matrix(view.view_group, rotation)
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    center = frame.header.metadata["crosshairPatient"]["center"]
    original = viewer_service._build_mpr_pose_context(view, (5, 6, 8), series=series_registry.get(series_id)).cursor.center_world.copy()
    view.width, view.height = 17, 53
    for phase in ("start", "move", "end"):
        payload = ViewOperationRequest(viewId=view.view_id, opType="crosshair", actionType=phase,
            coordinateSpace="patient-lps", patientPoint=center, expectedMprRevision=frame.header.metadata["mprRevision"])
        viewer_service._handle_mpr_crosshair(view, payload)
    current = viewer_service._build_mpr_pose_context(view, (5, 6, 8), series=series_registry.get(series_id)).cursor.center_world
    np.testing.assert_allclose(current, original, atol=1e-8)


def test_numeric_navigation_does_not_eagerly_render_images(volume_series, monkeypatch):
    series_id, _ = volume_series
    view = create_view(series_id, "Stack")
    request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    monkeypatch.setattr(viewer_service, "_render_by_view_type", lambda *a, **k: pytest.fail("Numeric navigation must not render images"))
    result = viewer_service.handle_view_operation(ViewOperationRequest(viewId=view.view_id, opType="scroll", delta=1), defer_render=True)
    assert result.primary_result is None
    assert result.deferred_view_ids == (view.view_id,)


def test_numeric_business_operation_uses_confirmed_slice_and_echoes_navigation(volume_series):
    series_id, _ = volume_series
    view = create_view(series_id, "Stack")
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=3), view.workspace_id)
    context = dict(frameId=frame.header.frame_id, dataVersion=frame.header.data_version,
                   sliceIndex=3, navigationGeneration=4)
    result = viewer_service.handle_view_operation(ViewOperationRequest(
        viewId=view.view_id, opType="annotation", subOpType="arrow", actionType="end", sliceIndex=3,
        points=[{"x": .2, "y": .3}, {"x": .6, "y": .7}], numericSliceContext=context,
    ), defer_render=True)
    assert result.deferred_view_ids == (view.view_id,)
    response = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    assert response.header.frame_id == frame.header.frame_id
    assert response.header.metadata["slice_info"]["current"] == 3
    assert response.header.metadata["numericNavigationGeneration"] == 4
    assert view.annotations[0].slice_context.slice_index == 3
    assert view.annotations[0].slice_context.sop_instance_uid == frame.header.metadata["sourceSopInstanceUid"]
    for changed in ({"navigationGeneration": 3}, {"frameId": "old"}, {"dataVersion": "old"}, {"sliceIndex": 2}):
        with pytest.raises(HTTPException) as exc:
            viewer_service.handle_view_operation(ViewOperationRequest(
                viewId=view.view_id, opType="reset", subOpType="annotations", numericSliceContext={**context, **changed},
            ), defer_render=True)
        assert exc.value.status_code == 409
        assert view.current_index == 3
        assert len(view.annotations) == 1


def test_rotated_mpr_samples_agree_with_published_patient_affine(volume_series):
    series_id, _ = volume_series
    view = create_view(series_id, "AX")
    request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    angle = np.deg2rad(32)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    viewer_service._set_mpr_model_rotation_matrix(view.view_group, rotation)
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    geometry = frame.header.geometry
    values = np.frombuffer(frame.pixels, dtype="<f4").reshape(geometry.height, geometry.width)
    matrix = np.array(geometry.pixel_to_patient)
    for y, x in np.argwhere(np.isfinite(values)):
        patient = matrix @ [x, y, 0, 1]
        # Phantom f(i,j,k)=48*i+8*j+k-120, patient=(.5*k,2*j,3*i).
        expected = 16 * patient[2] + 4 * patient[1] + 2 * patient[0] - 120
        assert float(values[y, x]) == pytest.approx(expected, abs=2e-5)


def test_pet_source_values_and_unit_mappings(tmp_path):
    _clear_viewer_state()
    volume = np.full((5, 6, 8), 5000, dtype=np.float32)
    write_pet_bqml_series(tmp_path, volume)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    try:
        view = create_view(loaded.series_list[0].series_id, "PET")
        frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        np.testing.assert_array_equal(np.frombuffer(frame.pixels, dtype="<f4"), 5000)
        options = frame.header.metadata["petInfo"]["unitOptions"]
        suv = next(option for option in options if option["unit"] == "SUVbw")
        assert suv["available"]
        assert suv["scale"] > 0
        assert suv["scale"] < 1
        assert frame.header.layers[0].unit == "source"
        view.pet_unit = "SUVbw"
        view.pet_control_window_max = None
        selected = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id).header.metadata["petInfo"]
        assert selected["autoWindowMax"] == pytest.approx(suv["autoWindowMax"])
        assert selected["controlWindowMax"] == pytest.approx(max(suv["controlWindowMax"], selected["petWindowMax"] or 0))
    finally:
        _clear_viewer_state()


@pytest.mark.parametrize("operation", ["petConfig", "pseudocolor"])
def test_pet_initial_configuration_before_size_does_not_render(tmp_path, operation, monkeypatch):
    _clear_viewer_state()
    write_pet_bqml_series(tmp_path, np.full((5, 6, 8), 5000, dtype=np.float32))
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    try:
        view = create_view(loaded.series_list[0].series_id, "PET")
        view.width = view.height = None
        monkeypatch.setattr(viewer_service, "render_view_by_id", lambda *a, **k: pytest.fail("No canvas yet"))
        outcome = viewer_service.handle_view_operation(ViewOperationRequest(
            viewId=view.view_id, opType=operation, pseudocolorPreset="hotiron",
        ))
        assert outcome.primary_result is None
        assert not outcome.deferred_view_ids
        assert not outcome.broadcast_view_ids
        assert view.pseudocolor_preset == "hotiron"
        view.width, view.height = 320, 240
        frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        assert frame.header.metadata["petInfo"]["petUnit"] == "SUVbw"
    finally:
        _clear_viewer_state()


@pytest.mark.parametrize("sampling_change", ["scroll", "rotate3d", "reset"])
def test_numeric_pet_segmentation_drag_keeps_sampling_revision_and_publishes_contours(tmp_path, sampling_change):
    _clear_viewer_state()
    write_pet_bqml_series(tmp_path, np.full((9, 10, 12), 5000, dtype=np.float32))
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    try:
        view = create_view(loaded.series_list[0].series_id, "AX")
        frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        plane = frame.header.metadata["mprPlane"]
        revision = frame.header.metadata["mprSamplingRevision"]
        render_revision = frame.header.metadata["mprRevision"]
        config = {"enabled": True, "clientRevision": 1, "thresholdRegions": [{
            "id": "region", "enabled": True, "thresholdMode": "percentMax", "thresholdPercentMax": 40,
            "box": {**{key: plane[key] for key in ("centerWorld", "rowWorld", "colWorld", "normalWorld")},
                    "widthMm": 8, "heightMm": 8, "depthMm": 5, "sourceViewport": "mpr-ax"},
        }]}
        for action in ("move", "move", "end", "end"):
            config["clientRevision"] += 1
            outcome = viewer_service.handle_view_operation(ViewOperationRequest(
                viewId=view.view_id, opType="mprSegmentation", actionType=action,
                coordinateSpace="patient-lps", expectedMprSamplingRevision=revision, mprSegmentationConfig=config,
            ), defer_render=True)
            assert outcome.mpr_revision > render_revision
            render_revision = outcome.mpr_revision
            assert view.view_group.mpr_sampling_revision == revision
        # A new snapshot (including re-entering the tab) retains the volume mask.
        frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        region = frame.header.metadata["mprSegmentationOverlay"]["regions"][0]
        assert len(region["guideWorldPoints"]) == 4
        assert region["contourWorldPoints"]
        stats = frame.header.metadata["mprSegmentationConfig"]["thresholdRegions"][0]["stats"]
        assert stats["status"] == "ready"
        assert stats["sampleCount"] > 0
        if sampling_change == "rotate3d":
            for action, x, y in (("start", .5, .25), ("move", .75, .5), ("end", .75, .5)):
                viewer_service.handle_view_operation(ViewOperationRequest(
                    viewId=view.view_id, opType="rotate3d", actionType=action, x=x, y=y,
                ), defer_render=True)
        else:
            viewer_service.handle_view_operation(ViewOperationRequest(
                viewId=view.view_id, opType=sampling_change, delta=1,
            ), defer_render=True)
        previous = view.mpr_segmentation
        with pytest.raises(HTTPException, match="stale sampling geometry"):
            viewer_service.handle_view_operation(ViewOperationRequest(
                viewId=view.view_id, opType="mprSegmentation", actionType="end",
                coordinateSpace="patient-lps", expectedMprSamplingRevision=revision, mprSegmentationConfig=config,
            ), defer_render=True)
        assert view.mpr_segmentation is previous
    finally:
        _clear_viewer_state()


@pytest.mark.parametrize("view_type", ["FusionCTAxial", "FusionPETAxial", "FusionOverlayAxial", "FusionPETCoronalMip"])
@pytest.mark.parametrize("patient_geometry", [True, False])
def test_fusion_returns_numeric_layers_without_compositing(tmp_path, view_type, patient_geometry, monkeypatch):
    _clear_viewer_state()
    write_ct_series(tmp_path / "ct", np.full((5, 6, 8), 300), spacing_zyx_mm=(2, 2, 2))
    write_pet_bqml_series(tmp_path / "pet", np.full((5, 6, 8), 5000))
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    ids = {series.modality: series.series_id for series in loaded.series_list}
    try:
        created = view_registry.create(ViewCreateRequest(seriesId=ids["CT"], secondarySeriesId=ids["PT"], viewType=view_type, viewGroupKey="fusion-numeric"))
        view = view_registry.get(created.view_id)
        view.width, view.height = 320, 240
        if not patient_geometry:
            monkeypatch.setattr(viewer_service, "_get_series_patient_transform", lambda series: None)
        frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        assert len(frame.header.layers) == (2 if view_type == "FusionOverlayAxial" else 1)
        metadata = frame.header.metadata
        tags = metadata["cornerInfo"]["tags"]
        assert metadata["sourceSopInstanceUid"] is None
        assert metadata["sourceFrameNumber"] is None
        assert metadata["referenceSopInstanceUid"]
        if view_type == "FusionPETCoronalMip":
            assert tags["viewportLocation"] == ["MIP"]
            assert "imageIndex" not in tags
        elif not patient_geometry:
            assert tags["viewportLocation"] == ["Axial"]
        else:
            matrix = np.asarray(frame.header.geometry.pixel_to_patient)
            center = (matrix @ [(frame.header.geometry.width - 1) / 2, (frame.header.geometry.height - 1) / 2, 0, 1])[:3]
            expected = viewer_service._format_plane_physical_location(center, np.cross(matrix[:3, 0], matrix[:3, 1]))
            assert tags["viewportLocation"] == [f"Axial  {expected}"]
            assert tags["imagePositionPatient"][0].startswith("Reference IPP:")
        if not patient_geometry:
            assert frame.header.geometry.pixel_to_patient is None
            assert frame.header.geometry.spacing is None
        info = frame.header.metadata["petInfo"]
        selected = next(option for option in info["unitOptions"] if option["unit"] == info["petUnit"])
        assert info["autoWindowMax"] == selected["autoWindowMax"]
        assert info["controlWindowMax"] == view.view_group.fusion_pet_control_window_max or info["controlWindowMax"] == max(selected["controlWindowMax"], info["petWindowMax"] or 0)
        for layer in frame.header.layers:
            values = np.frombuffer(frame.pixels, dtype="<f4", count=layer.byte_length // 4, offset=layer.byte_offset)
            assert np.any(np.isfinite(values))
            np.testing.assert_allclose(values[np.isfinite(values)], 300 if layer.key == "ct" else 5000)
    finally:
        _clear_viewer_state()
