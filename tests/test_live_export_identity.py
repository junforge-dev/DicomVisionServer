"""A request naming a presented image cannot export a different live frame."""

from copy import deepcopy
import io

from fastapi.testclient import TestClient
from PIL import Image
import numpy as np
from pydicom import dcmread
import pytest

from app.main import fastapi_app
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewCreateRequest
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.test_dicom_calculation_truth import clear_viewer_state
from tests.test_legacy_raster_orientation import landmark_series
from tests.test_numeric_dicom_export import snapshot_for
from tests.test_numeric_slice import create_view, volume_series


ACK = "X-DicomVision-Export-Frame-Id"
FORMATS = ("png", "dicom", "dicom-sr", "dicom-gsps")
PATH = "/api/v1/view/export"


def request(view, kind, frame_id):
    body = {"viewId": view.view_id, "exportFormat": kind, "expectedFrameId": frame_id}
    if kind in {"dicom-sr", "dicom-gsps"}:
        body["overlays"] = {"measurements":[{"measurementId":"m", "toolType":"line",
            "points":[{"x":.3,"y":.3}, {"x":.6,"y":.6}], "labelLines":["Length 2 mm"]}]}
    return body


@pytest.fixture
def presented(volume_series):
    view = create_view(volume_series[0], "Stack")
    view.width, view.height = 48, 144  # 8 x 6 at .5 x 2 mm, no letterbox at the drawing.
    viewer_service.snapshot_view_by_id_for_render(view.view_id)
    view.current_index = 1
    view.window_center, view.window_width = 0, 320
    return view, viewer_service.render_view_by_id(view.view_id, image_format="png")


@pytest.mark.parametrize("kind", FORMATS)
def test_live_export_confirms_presented_id_and_origin_header(presented, kind):
    view, frame = presented
    current = frame.meta.frame_id
    client = TestClient(fastapi_app)
    body = request(view, kind, current)
    result = client.post(PATH, json=body, headers={"Origin":"http://127.0.0.1:48741"})
    assert result.status_code == 200, result.text[:200]
    assert result.headers.get(ACK) == current
    assert ACK.lower() in result.headers.get("access-control-expose-headers", "").lower()
    if kind == "png":
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(result.content)).convert("RGB")),
                                      np.asarray(Image.open(io.BytesIO(frame.image_bytes)).convert("RGB")))
    else:
        doc = dcmread(io.BytesIO(result.content))
        if kind == "dicom":
            np.testing.assert_array_equal(doc.pixel_array, np.asarray(Image.open(io.BytesIO(frame.image_bytes)).convert("RGB")))
        else:
            source = series_registry.get(view.series_id).instances[1]
            refs = {str(e.value) for e in doc.iterall() if e.keyword == "ReferencedSOPInstanceUID"}
            assert refs == {source.sop_instance_uid}
    # Previous clients may omit the check. Do not acknowledge a condition they did not send.
    del body["expectedFrameId"]
    plain = client.post(PATH, json=body)
    assert plain.status_code == 200 and ACK not in plain.headers


@pytest.mark.parametrize("kind", FORMATS)
@pytest.mark.parametrize("change", ["slice", "window", "palette", "transform", "lut", "owner"])
def test_live_export_refuses_stale_display_and_source(presented, kind, change):
    view, frame = presented
    if change == "slice":
        view.current_index = 2
    elif change == "window":
        view.window_width = 250
    elif change == "palette":
        view.pseudocolor_preset = "hotiron"
    elif change == "transform":
        view.offset_x += 1
    elif change == "lut":
        view.prefer_voi_lut = not view.prefer_voi_lut
    else:
        series = series_registry.get(view.series_id)
        target = series.instances[1].path
        ds = dcmread(target)
        ds.PixelData = (ds.pixel_array + 1).astype("<i2").tobytes()
        ds.save_as(target, enforce_file_format=True)
        reloaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(target.parent)))
        assert reloaded.series_id == view.series_id
    result = TestClient(fastapi_app).post(PATH, json=request(view, kind, frame.meta.frame_id))
    assert result.status_code == 409 and ACK not in result.headers
    assert "application/json" in result.headers["content-type"]


@pytest.mark.parametrize("kind", FORMATS)
def test_live_export_checks_again_after_encoding(presented, monkeypatch, kind):
    from app.services.viewer import export

    view, frame = presented
    owner, method = {
        "png": (viewer_service, "_rendered_png"),
        "dicom": (viewer_service, "_encode_registered_secondary_capture"),
        "dicom-sr": (export, "build_measurement_sr_dicom_bytes"),
        "dicom-gsps": (export, "build_gsps_dicom_bytes"),
    }[kind]
    encode = getattr(owner, method)
    def delayed(*args, **kwargs):
        data = encode(*args, **kwargs)
        view.current_index = 2
        return data
    monkeypatch.setattr(owner, method, delayed)
    result = TestClient(fastapi_app).post(PATH, json=request(view, kind, frame.meta.frame_id))
    assert view.current_index == 2 and result.status_code == 409 and ACK not in result.headers


@pytest.mark.parametrize("conflict", ["null", "empty", "token", "snapshot"])
def test_live_export_is_distinct_from_frozen_sources(presented, conflict):
    view, frame = presented
    body = request(view, "png", frame.meta.frame_id)
    if conflict in ("empty", "null"):
        body["expectedFrameId"] = "" if conflict == "empty" else None
    elif conflict == "token":
        body["exportFrameToken"] = "token"
    else:
        _, snapshot = snapshot_for(view, index=1)
        body["exportFormat"] = "dicom-sr"
        body["clientSnapshot"] = snapshot.model_dump(by_alias=True, mode="json", exclude_none=True)
    result = TestClient(fastapi_app).post(PATH, json=body)
    assert result.status_code == 422 and ACK not in result.headers


@pytest.mark.parametrize("kind", ["Stack", "PET", "AX", "SAG", "COR", "FusionCTAxial", "FusionOverlayAxial"])
def test_presented_remote_planes_match_the_accepted_export_and_hover(landmark_series, kind):
    from app.schemas.view import ViewHoverRequest

    payload = ViewCreateRequest(seriesId=landmark_series["PT" if kind == "PET" else "CT"],viewType=kind,
                                secondarySeriesId=landmark_series["PT"] if kind.startswith("Fusion") else None)
    view = view_registry.get(view_registry.create(payload).view_id)
    view.width, view.height = 160, 144
    image = viewer_service.render_view_by_id(view.view_id, image_format="jpeg")
    current = image.meta.frame_id
    assert current
    hover = ViewHoverRequest(viewId=view.view_id, frameId=current, dataVersion=image.meta.data_version, x=.3, y=.5)
    assert not viewer_service.handle_view_hover(hover).stale
    client = TestClient(fastapi_app)
    body = request(view, "png", current)
    fresh = client.post(PATH, json=body)
    assert fresh.status_code == 200 and fresh.headers.get(ACK) == current
    if kind.startswith("Fusion"):
        view.view_group.fusion_alpha = .21
    else:
        view.window_center += 5
    assert viewer_service.handle_view_hover(hover).stale
    assert client.post(PATH, json=body).status_code == 409


@pytest.mark.parametrize("field,new", [
    ("rotation_quaternion", (0., 1., 0., 0.)), ("volume_preset", "soft"),
    ("volume_remove_bed", True), ("render_3d_mode", "surface"), ("volume_clip_mode", "inside"),
    ("volume_render_config", {"opacity": .2}), ("surface_render_config", {"iso": 355.}),
])
def test_3d_frame_identity_captures_camera_and_rendering_state(presented, field, new):
    view = deepcopy(presented[0])
    view.view_type = "3D"
    series = series_registry.get(view.series_id)
    before = viewer_service._build_remote_frame_identity(view, series)
    setattr(view, field, new)
    after = viewer_service._build_remote_frame_identity(view, series)
    assert before[0] != after[0] and before[1] == after[1]


@pytest.mark.parametrize("modality,mode", [("CT", "volume"), ("CT", "surface"), ("PT", "volume")])
def test_export_identity_matches_real_3d_render_and_rejects_next_camera(landmark_series, modality, mode, monkeypatch):
    from fastapi import HTTPException
    from app.services import viewer_service as viewer_api
    from app.services.volume_rendering.vtk_surface_renderer import VtkSurfaceRenderer
    from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer

    view = create_view(landmark_series[modality], "3D")
    view.width, view.height = 192, 192
    viewer_service._initialize_3d_viewport(view)
    view.is_initialized = True
    view.render_3d_mode = mode
    renderer = VtkVolumeRenderer() if mode == "volume" else VtkSurfaceRenderer()
    monkeypatch.setattr(viewer_api, f"_get_vtk_{mode}_renderer", lambda: renderer)
    monkeypatch.setattr(viewer_service, "_warm_surface_preview_session", lambda *_: None)
    try:
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
        expected = frame.meta.frame_id
        assert expected
        confirmed = viewer_service.export_view_by_id(view.view_id, "png", expected_frame_id=expected)
        assert confirmed.extra_headers[ACK] == expected
        actual = np.asarray(Image.open(io.BytesIO(confirmed.file_bytes)).convert("RGB"))
        assert actual.shape[0] >= view.height and actual.shape[1] >= view.width
        np.testing.assert_array_equal(actual, np.asarray(Image.open(io.BytesIO(frame.image_bytes)).convert("RGB")))
        view.rotation_quaternion = (0., 0., 1., 0.)
        with pytest.raises(HTTPException) as exc:
            viewer_service.export_view_by_id(view.view_id, "png", expected_frame_id=expected)
        assert exc.value.status_code == 409
    finally:
        renderer.drop_session(view.view_id)


@pytest.mark.parametrize("kind", FORMATS)
def test_confirmed_live_responses_are_not_cacheable(presented, kind):
    view, frame = presented
    response = TestClient(fastapi_app).post(PATH, json=request(view, kind, frame.meta.frame_id))
    assert response.status_code == 200
    assert response.headers.get("cache-control") == "no-store"


@pytest.mark.parametrize("kind", ["png", "dicom"])
def test_another_frame_from_the_renderer_never_gets_an_acknowledgement(presented, monkeypatch, kind):
    view, frame = presented
    render = viewer_service._render_by_view_type
    def different_plane(snapshot, **kwargs):
        snapshot.current_index = 2
        return render(snapshot, **kwargs)
    monkeypatch.setattr(viewer_service, "_render_by_view_type", different_plane)
    result = TestClient(fastapi_app).post(PATH, json=request(view, kind, frame.meta.frame_id))
    assert result.status_code == 409 and ACK not in result.headers
    assert view.current_index == 1


@pytest.mark.parametrize("kind", FORMATS)
def test_replaced_source_before_return_does_not_get_a_live_acknowledgement(presented, monkeypatch, kind):
    view, frame = presented
    original = viewer_service._export_live_view
    def replace_source(*args):
        encoded = original(*args)
        target = series_registry.get(view.series_id).instances[1].path
        ds = dcmread(target)
        ds.PixelData = (ds.pixel_array + 1).astype("<i2").tobytes()
        ds.save_as(target, enforce_file_format=True)
        reloaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(target.parent)))
        assert reloaded.series_id == view.series_id
        return encoded
    monkeypatch.setattr(viewer_service, "_export_live_view", replace_source)
    result = TestClient(fastapi_app).post(PATH, json=request(view, kind, frame.meta.frame_id))
    assert result.status_code == 409 and ACK not in result.headers
