import hashlib
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydicom.dataset import Dataset

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewCreateRequest, ViewOperationRequest, ViewSetSizeRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice, sample_view, stack_geometry, _without_padding
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import CT_PATIENT_ID, write_ct_series, write_pet_bqml_series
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


@pytest.mark.parametrize("initialize", ["size", "snapshot"])
def test_stack_preserves_the_last_palette_accepted_before_first_size_until_reset(volume_series, initialize):
    import io
    from PIL import Image

    series_id, volume = volume_series
    view = create_view(series_id, "Stack")
    view.width = view.height = None
    for preset in ("hotiron", "rainbow"):
        outcome = viewer_service.handle_view_operation(ViewOperationRequest(
            viewId=view.view_id, opType="pseudocolor", pseudocolorPreset=preset))
        assert outcome.primary_result is None and not outcome.deferred_view_ids and not outcome.broadcast_view_ids
        assert view.pseudocolor_preset == preset and not view.is_initialized

    if initialize == "size":
        viewer_service.set_view_size(ViewSetSizeRequest(
            viewId=view.view_id, opType="setSize", size={"width": 320, "height": 240}))
    else:
        view.width, view.height = 320, 240
    request = SliceRequest(viewId=view.view_id, sliceIndex=2)
    frame = request_slice(viewer_service, request, view.workspace_id)
    assert frame.header.metadata["color"]["pseudocolorPreset"] == "rainbow"
    np.testing.assert_array_equal(np.frombuffer(frame.pixels, dtype="<f4").reshape(6, 8), volume[2])

    def encoded():
        result = viewer_service.render_view_by_id(view.view_id, image_format="png")
        return np.asarray(Image.open(io.BytesIO(result.image_bytes)).convert("RGB"))

    rgb = encoded()
    assert np.any(rgb[..., 0] != rgb[..., 1])
    viewer_service.handle_view_operation(ViewOperationRequest(viewId=view.view_id, opType="reset"))
    reset = request_slice(viewer_service, request, view.workspace_id)
    assert reset.header.metadata["color"]["pseudocolorPreset"] == "bw"
    assert frame.pixels == reset.pixels
    gray = encoded()
    np.testing.assert_array_equal(gray[..., 0], gray[..., 1])
    np.testing.assert_array_equal(gray[..., 1], gray[..., 2])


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
    assert header["geometry"]["kind"] == "planar"
    assert header["metadata"]["slice_info"]["current"] == 2
    assert client.post("/api/v1/view/slice", json=payload, headers={WORKSPACE_HEADER: "another-workspace"}).status_code == 404


@pytest.mark.parametrize("view_type", ["AX", "COR", "SAG"])
def test_mpr_affine_maps_sample_centers_to_source_patient(volume_series, view_type):
    series_id, volume = volume_series
    view = create_view(series_id, view_type)
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    geometry = frame.header.geometry
    wire = frame.header.model_dump(by_alias=True)
    assert wire["geometry"]["kind"] == "planar"
    if ref := wire["metadata"]["maskPlane"]:
        assert (ref["frameId"], ref["dataVersion"]) == (wire["frameId"], wire["dataVersion"])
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


@pytest.mark.parametrize("iop", [
    [1, 0, 0, 1, 0, 0], [1, 0, 0, .6, .8, 0], [2, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 1, 0, 0], [1, 0, 0], [1, 0, 0, 0, float("nan"), 0],
])
def test_invalid_stack_axes_cannot_label_patient_directions(iop):
    ds = Dataset()
    ds.ImageOrientationPatient = iop
    ds.PixelSpacing, ds.ImagePositionPatient = [2, 1], [0, 0, 0]
    view = SimpleNamespace(hor_flip=False, ver_flip=False, rotation_degrees=90)
    geometry = stack_geometry(ds, (7, 8))
    assert geometry.spacing == (1., 2.) and geometry.pixel_to_patient is None
    assert viewer_service._build_stack_orientation_overlay(view, ds) is None


def test_valid_axes_without_origin_can_label_edges_but_cannot_locate_patient_points():
    ds = Dataset()
    ds.ImageOrientationPatient = [.707107, .707107, 0, -.707107, .707107, 0]
    ds.PixelSpacing = [2, 1]
    view = SimpleNamespace(hor_flip=False, ver_flip=False, rotation_degrees=0)
    overlay = viewer_service._build_stack_orientation_overlay(view, ds)
    assert overlay and set(overlay.right) == {"L", "P"} and set(overlay.bottom) == {"R", "P"}
    assert stack_geometry(ds, (7, 8)).pixel_to_patient is None


def test_cpr_reference_navigation_samples_source_without_moving_mpr(volume_series):
    from app.core.workspace import WORKSPACE_HEADER
    from app.main import fastapi_app
    series_id, volume = volume_series
    view = create_view(series_id, "AX")
    client = TestClient(fastapi_app)
    original = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    payload = dict(viewId=view.view_id, dataVersion=original.header.data_version, requestId="nav",
                   generation=2, mprRevision=original.header.metadata["mprRevision"])
    def fetch(offset, **overrides):
        return client.post("/api/v1/view/cpr/reference", headers={WORKSPACE_HEADER:view.workspace_id},
                           json=payload | {"offset":offset} | overrides)
    for offset in [0,1,-1,999,-999,1]:
        response = fetch(offset)
        assert response.status_code == 200, response.text[:200]
        length = struct.unpack_from("<I",response.content)[0]
        h = json.loads(response.content[4:4+length])
        nav = h["metadata"]["cprReference"]
        applied = np.clip(offset,nav["minOffset"],nav["maxOffset"])
        assert applied == nav["offset"]
        assert nav["spacingMm"] == pytest.approx(3)
        matrix = np.array(h["geometry"]["pixelToPatient"])
        base = np.array(original.header.geometry.pixel_to_patient)
        np.testing.assert_allclose(matrix[:3,3],base[:3,3]+applied*3*base[:3,2],atol=1e-8)
        pixels = np.frombuffer(response.content[4+length:], dtype="<f4").reshape(h["geometry"]["height"], -1)
        yy,xx = np.where(np.isfinite(pixels))
        assert len(xx) > 0
        patient = matrix @ np.stack([xx, yy, np.zeros(len(xx)), np.ones(len(xx))])
        expected = patient[0]*2 + patient[1]*4 + patient[2]*16 - 120
        np.testing.assert_allclose(pixels[yy,xx],expected,atol=1e-4)
    assert fetch(1,mprRevision=999).status_code == 409
    assert original.header.frame_id == request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id).header.frame_id
    # A model-rotated MPR still accepts a location in unrotated patient LPS.
    angle = np.deg2rad(27)
    viewer_service._set_mpr_model_rotation_matrix(view.view_group, np.array([
        [1,0,0], [0,np.cos(angle),-np.sin(angle)], [0,np.sin(angle),np.cos(angle)]]))
    base = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id).header
    target = np.array([1.5,4.5,5.2])
    response = fetch(0,mprRevision=base.metadata["mprRevision"],anchorPatient=target.tolist())
    assert response.status_code == 200
    size = struct.unpack_from("<I", response.content)[0]
    header = json.loads(response.content[4:size+4])
    matrix = np.array(header["geometry"]["pixelToPatient"])
    np.testing.assert_allclose(matrix[:3,:3], np.array(base.geometry.pixel_to_patient)[:3,:3])
    assert abs(np.dot(target-matrix[:3,3], matrix[:3,2])) < 1e-8
    pixels = np.frombuffer(response.content[size+4:],dtype="<f4").reshape(header["geometry"]["height"],-1)
    yy,xx = np.where(np.isfinite(pixels))
    assert len(xx) > 0
    patient = matrix @ np.stack([xx,yy,np.zeros(len(xx)),np.ones(len(xx))])
    np.testing.assert_allclose(pixels[yy,xx],patient[0]*2+patient[1]*4+patient[2]*16-120,atol=1e-4)
    historical = dict(viewId=view.view_id, dataVersion=base.data_version, requestId="history", generation=3,
                      pose=header["metadata"]["cprReference"]["pose"],
                      pixelFingerprint=header["metadata"]["cprPixelFingerprint"],
                      frameOfReferenceUid=header["geometry"]["frameOfReferenceUid"])
    viewer_service._set_mpr_model_rotation_matrix(view.view_group, np.eye(3))
    def replay(**change):
        return client.post("/api/v1/view/cpr/reference/history", headers={WORKSPACE_HEADER:view.workspace_id},
                           json=historical | change)
    restored = replay()
    assert restored.status_code == 200, restored.text[:200]
    n = struct.unpack_from("<I", restored.content)[0]
    assert json.loads(restored.content[4:4+n])["geometry"] == header["geometry"]
    assert restored.content[4+n:] == response.content[4+size:]
    assert replay(pixelFingerprint="0"*64).status_code == 409
    assert replay(frameOfReferenceUid="different").status_code == 409
    for override in [{"row":[0,0,0]}, {"height":4194305},{"col":historical["pose"]["row"]},{"spacingRow":0}]:
        assert replay(pose=historical["pose"] | override).status_code == 422


def test_cpr_document_source_is_portable_but_binds_sampled_content(volume_series, tmp_path):
    import shutil
    import pydicom
    from app.core.workspace import WORKSPACE_HEADER
    from app.main import fastapi_app
    client = TestClient(fastapi_app)
    def identity(series_id):
        view = create_view(series_id, "AX")
        frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        def post(workspace=view.workspace_id, version=frame.header.data_version):
            return client.post("/api/v1/view/cpr/source", headers={WORKSPACE_HEADER: workspace},
                               json={"viewId": view.view_id, "dataVersion": version})
        assert post("another-workspace").status_code == 404
        assert post(version="old").status_code == 409
        response = post()
        assert response.status_code == 200
        return response.json()
    series_id, _ = volume_series
    original = identity(series_id)
    paths = [i.path for i in series_registry.get(series_id).instances]
    for name, changed in [("moved", False), ("changed", True)]:
        copy = tmp_path / name
        copy.mkdir()
        for i, path in enumerate(paths):
            target = copy / f"{i}.dcm"
            shutil.copyfile(path, target)
            if changed and not i:
                ds = pydicom.dcmread(target)
                ds.PixelData = bytes([ds.PixelData[0] ^ 1]) + ds.PixelData[1:]
                ds.save_as(target)
        _clear_viewer_state()
        other = identity(series_registry.load_folder(LoadFolderRequest(folderPath=str(copy))).series_list[0].series_id)
        assert other["seriesUid"] == original["seriesUid"]
        assert (other["fingerprint"] != original["fingerprint"]) == changed


def test_http_cpr_frames_are_bound_to_source_and_path(volume_series):
    from app.core.workspace import WORKSPACE_HEADER
    from app.main import fastapi_app

    series_id, volume = volume_series
    view = create_view(series_id, "AX")
    source = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id).header
    client = TestClient(fastapi_app)
    payload = dict(viewId=view.view_id, requestId="gesture-4", generation=4,
                   dataVersion=source.data_version, pathId="artery", pathRevision=2,
                   points=[[.5, 4, 6], [2.5, 4, 6]], stepMm=.5, widthMm=2)

    def post(workspace=view.workspace_id, **overrides):
        return client.post("/api/v1/view/cpr", headers={WORKSPACE_HEADER: workspace}, json=payload | overrides)

    for changes in [{}, {"sectionColumn": 2}]:
        response = post(**changes)
        assert response.status_code == 200, response.text[:200]
        length = struct.unpack_from("<I", response.content)[0]
        header = json.loads(response.content[4:4+length])
        geom, meta = header["geometry"], header["metadata"]["cpr"]
        assert (header["generation"], header["requestId"], header["dataVersion"]) == (4, "gesture-4", source.data_version)
        assert (meta["pathId"], meta["pathRevision"]) == ("artery", 2)
        assert geom["frameOfReferenceUid"] == source.geometry.frame_of_reference_uid
        pixels = np.frombuffer(response.content[4+length:], dtype="<f4").reshape(geom["height"], geom["width"])
        if changes:
            assert geom["kind"] == "planar"
            assert header["metadata"]["studyInstanceUid"] == source.metadata["studyInstanceUid"]
            assert header["metadata"]["cprPixelFingerprint"] == hashlib.sha256(response.content[4+length:]).hexdigest()
            np.testing.assert_allclose(np.array(geom["pixelToPatient"]) @ [2, 2, 0, 1], [1.5, 4, 6, 1])
            assert pixels[2, 2] == volume[2, 2, 3]
        else:
            assert geom["kind"] == "curved"
            for field in ("pathId", "pathRevision", "centers", "laterals", "distancesMm", "offsetsMm"):
                assert geom[field] == meta[field]
            assert geom["pixelToPatient"] is None and geom["spacing"] is None
            np.testing.assert_allclose(meta["centers"][2], [1.5, 4, 6])
            np.testing.assert_allclose(pixels[2], volume[2, 2, 1:6])
            before_rotation = response.content
    viewer_service._set_mpr_model_rotation_matrix(view.view_group, np.array([[0,-1,0],[1,0,0],[0,0,1]]))
    assert post().content == before_rotation
    assert post("wrong-workspace").status_code == 404
    assert post(dataVersion="stale").status_code == 409
    assert post(sectionColumn=5).status_code == 422
    assert post(points=[[1, 1, 1]] * 2).status_code == 422
    assert post(viewId=create_view(series_id, "Stack").view_id).status_code == 422


def test_padding_is_masked_after_modality_conversion():
    dataset = Dataset()
    dataset.PixelPaddingValue = 0
    dataset.PixelPaddingRangeLimit = 2
    dataset.RescaleSlope = 2
    dataset.RescaleIntercept = -10
    stored = np.array([[0, 1, 2, 3, 4]], dtype=np.uint16)
    from app.services.mr_display import stored_padding_mask
    actual = _without_padding(np.array([[-10, -8, -6, -4, np.inf]], dtype=np.float32), dataset,
                              stored_mask=stored_padding_mask(stored, dataset))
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
    write_pet_bqml_series(tmp_path / "pet", np.full((5, 6, 8), 5000), patient_id=CT_PATIENT_ID)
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


def test_source_sigmoid_matches_remote_gray_and_clears_outside_image(tmp_path):
    from pydicom import dcmread
    from app.services.render_layers.base_image_layer import BaseImageLayer
    from app.services.render_layers.render_context import RenderContext

    pixels = np.tile([-2, 0, 2], (2, 1))
    phantom = write_ct_series(tmp_path, np.stack([pixels] * 3))
    for path in phantom.paths:
        ds = dcmread(path)
        ds.WindowWidth, ds.WindowCenter, ds.VOILUTFunction = 4, 0, "SIGMOID"
        ds.save_as(path, enforce_file_format=True)
    result = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    view = create_view(result.series_list[0].series_id, "Stack")
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    assert frame.header.metadata["windowFunction"] == "SIGMOID"
    cached = viewer_service._get_indexed_instance_and_cache(series_registry.get(view.series_id), 0)[1]
    context = RenderContext(view=view, cached=cached, source_pixels=cached.source_pixels, pixel_min=-2, pixel_max=2,
                            image_transform=None)
    layer = BaseImageLayer()
    np.testing.assert_array_equal(layer.render_pixels(context)[0], [30, 127, 224])
    background = np.array([[layer.scalar_padding(context)]], dtype=np.float32)
    assert layer.render_pixels(context, background).item() == 0
    view.window_width = 8
    assert request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id).header.metadata["windowFunction"] == "LINEAR_EXACT"


@pytest.mark.parametrize("view_type", ["FusionPETAxial", "FusionCTAxial", "FusionOverlayAxial"])
def test_fusion_distinguishes_ct_grid_position_from_nearest_reference(tmp_path, view_type):
    from pydicom import dcmread

    _clear_viewer_state()
    ct = write_ct_series(tmp_path / "ct", np.full((16, 8, 8), 300), spacing_zyx_mm=(2, 2, 2),
                         origin_patient_mm=(0, 0, -1))
    pet = write_pet_bqml_series(tmp_path / "pt", np.full((8, 8, 8), 5000), patient_id=CT_PATIENT_ID,
                                spacing_zyx_mm=(4, 2, 2))
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    ids = {series.modality: series.series_id for series in loaded.series_list}
    try:
        created = view_registry.create(ViewCreateRequest(
            seriesId=ids["CT"], secondarySeriesId=ids["PT"], viewType=view_type, viewGroupKey="fusion-index",
        ))
        view = view_registry.get(created.view_id)
        viewer_service.set_view_size(ViewSetSizeRequest(
            viewId=view.view_id, opType="setSize", size={"width": 320, "height": 240},
        ))
        # 15 and 17 mm both sample around the same PET slice at 16 mm.
        for index, nearest in ((8, 4), (9, 4), (0, 0), (15, 7)):
            delta = index - view.view_group.fusion_axial_index
            if delta:
                viewer_service.handle_view_operation(ViewOperationRequest(
                    viewId=view.view_id, opType="scroll", delta=delta,
                ), defer_render=True)
            assert view.view_group.fusion_axial_index == index
            bitmap = viewer_service.render_view_by_id(view.view_id, image_format="png").meta
            numeric = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id).header.metadata
            standalone_pet = view_type == "FusionPETAxial"
            reference = dcmread(pet.paths[nearest] if standalone_pet else ct.paths[index])
            assert numeric["sourceSopInstanceUid"] is None
            assert numeric["referenceSopInstanceUid"] == str(reference.SOPInstanceUID)
            assert numeric["slice_info"] == {"current": index, "total": 16}
            expected = f"Im: PET ~{nearest + 1}/8" if standalone_pet else f"Im: {index + 1}/16"
            assert bitmap.slice_info.current == (nearest if standalone_pet else index)
            assert bitmap.slice_info.total == (8 if standalone_pet else 16)
            for corner in (bitmap.corner_info.model_dump(by_alias=True), numeric["cornerInfo"]):
                assert corner["tags"]["imageIndex"] == [expected]
                assert expected in corner["topLeft"]
                assert corner["tags"]["sopInstanceUid"] == [f"Reference SOP UID: {reference.SOPInstanceUID}"]
    finally:
        _clear_viewer_state()
