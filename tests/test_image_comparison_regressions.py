from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, JPEGLSLossless

from app.api.routes import dicom
from app.main import fastapi_app
from app.schemas.dicom import LoadFolderResponse
from app.schemas.slice import SliceRequest
from app.services.dicom_cache import DicomCache
from app.services.pixel_codecs import decode_pixels
from app.services.viewer_service import viewer_service
from tests.test_numeric_slice import create_view, volume_series


@pytest.mark.parametrize("iop,position,expected", [
    ([1, 0, 0, 0, 1, 0], [4, 8, 130], "S 130.00mm"),
    ([1, 0, 0, 0, 1, 0], [4, 8, -130], "I 130.00mm"),
    ([0, 1, 0, 0, 0, -1], [4, -130, 130], "L 4.00mm"),
    ([1, 0, 0, 0, 0, -1], [4, -8, 130], "A 8.00mm"),
    (None, [4, 8, 130], None),
])
def test_stack_location_uses_patient_normal(iop, position, expected):
    dataset = Dataset()
    dataset.ImagePositionPatient = position
    if iop is not None:
        dataset.ImageOrientationPatient = iop
    actual = viewer_service._build_physical_location_label(
        SimpleNamespace(view_type="Stack"), None, dataset, 0, "Stack"
    )
    assert actual == expected


def test_oblique_location_reports_all_patient_coordinates():
    assert viewer_service._format_plane_physical_location([4, -8, 130], [1, 0, 1]) == "L 4.00mm A 8.00mm S 130.00mm"
    assert viewer_service._format_plane_physical_location([np.nan, 0, 1], [0, 0, 1]) is None
    assert viewer_service._format_plane_physical_location([0, 0, 1], [0, 0, 0]) is None


@pytest.mark.parametrize("view_type", ["AX", "COR", "SAG"])
def test_numeric_corner_tracks_current_sampling_plane(volume_series, view_type):
    series_id, _ = volume_series
    view = create_view(series_id, view_type)
    frame = viewer_service_frame(view)
    matrix = np.asarray(frame.header.geometry.pixel_to_patient)
    center = (matrix @ [(frame.header.geometry.width - 1) / 2, (frame.header.geometry.height - 1) / 2, 0, 1])[:3]
    location = viewer_service._format_plane_physical_location(center, np.cross(matrix[:3, 0], matrix[:3, 1]))
    metadata = frame.header.metadata
    assert location in metadata["cornerInfo"]["tags"]["viewportLocation"][0]
    assert metadata["sourceSopInstanceUid"] is None
    assert metadata["referenceSopInstanceUid"]


def viewer_service_frame(view):
    from app.services.slice_service import request_slice
    return request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)


@pytest.mark.parametrize("view_type", ["AX", "COR", "SAG"])
def test_rotated_mpr_numeric_and_legacy_corner_share_patient_position(volume_series, view_type):
    from app.services.series_registry import series_registry
    series_id, volume = volume_series
    view = create_view(series_id, view_type)
    viewer_service_frame(view)
    angle = np.deg2rad(32)
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    viewer_service._set_mpr_model_rotation_matrix(view.view_group, rotation)
    frame = viewer_service_frame(view)
    series = series_registry.get(series_id)
    pose = viewer_service._build_mpr_pose_context(view, volume.shape, series=series).poses["mpr-" + view_type.lower()]
    legacy = viewer_service._build_physical_location_label(view, series, Dataset(), 0, view_type, plane_pose=pose)
    assert legacy
    assert legacy in frame.header.metadata["cornerInfo"]["tags"]["viewportLocation"][0]


@pytest.mark.parametrize("count", [999, 1000, 1001, 1168])
def test_upload_multipart_matches_configured_file_and_path_limit(monkeypatch, count):
    monkeypatch.setattr(dicom, "get_settings", lambda: SimpleNamespace(web_upload_max_files=1168))
    captured = []

    async def upload(files, paths, **kwargs):
        captured.extend(files)
        assert len(files) == len(paths) == count
        assert paths[-1] == f"series/{count - 1}.dcm"
        return LoadFolderResponse()

    monkeypatch.setattr(dicom.dicom_upload_service, "upload_and_load", upload)
    response = TestClient(fastapi_app).post("/api/v1/dicom/upload", files=[
        *(('files', (f'{i}.dcm', b'dicom', 'application/dicom')) for i in range(count)),
        *(('relativePaths', (None, f'series/{i}.dcm')) for i in range(count)),
    ])
    assert response.status_code == 200, response.text
    assert all(file.file.closed for file in captured)


@pytest.mark.parametrize("files,paths", [(4, 3), (3, 4)])
def test_upload_rejects_file_or_field_count_above_configuration(monkeypatch, files, paths):
    import starlette.formparsers as parsers
    spooled = []
    original_spool = parsers.SpooledTemporaryFile

    def spool(*args, **kwargs):
        file = original_spool(*args, **kwargs)
        spooled.append(file)
        return file

    monkeypatch.setattr(parsers, "SpooledTemporaryFile", spool)
    monkeypatch.setattr(dicom, "get_settings", lambda: SimpleNamespace(web_upload_max_files=3))
    monkeypatch.setattr(dicom.dicom_upload_service, "upload_and_load", lambda *a, **k: pytest.fail("Oversized multipart must not register"))
    response = TestClient(fastapi_app).post("/api/v1/dicom/upload", files=[
        *(('files', (f'{i}.dcm', b'dicom')) for i in range(files)),
        *(('relativePaths', (None, f'{i}.dcm')) for i in range(paths)),
    ])
    assert response.status_code == 413
    assert spooled and all(file.closed for file in spooled)


def test_upload_closes_files_when_business_validation_fails(monkeypatch):
    captured = []

    async def upload(files, *args, **kwargs):
        captured.extend(files)
        raise HTTPException(422, "Invalid DICOM")

    monkeypatch.setattr(dicom.dicom_upload_service, "upload_and_load", upload)
    response = TestClient(fastapi_app).post("/api/v1/dicom/upload", files={'files': ('bad.dcm', b'invalid')})
    assert response.status_code == 422
    assert captured[0].file.closed


def test_multipart_fix_preserves_byte_limit_and_session_cleanup(monkeypatch, tmp_path):
    import app.services.dicom_upload_service as uploads
    from app.core.config import Settings

    monkeypatch.setattr(uploads, "get_settings", lambda: Settings(WEB_UPLOAD_MAX_BYTES=4))
    service = uploads.DicomUploadService(upload_root=tmp_path)
    monkeypatch.setattr(dicom, "dicom_upload_service", service)
    response = TestClient(fastapi_app).post("/api/v1/dicom/upload", files={'files': ('large.dcm', b'12345678')})
    assert response.status_code == 413
    # Only the stable coordination lock may remain, never uploaded bytes.
    assert [path for path in tmp_path.iterdir() if path.name != uploads.UPLOAD_GATE_NAME] == []


def pixel_dataset(values, *, color=False):
    dataset = Dataset()
    dataset.file_meta = FileMetaDataset()
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset.Rows, dataset.Columns = values.shape[:2]
    dataset.SamplesPerPixel = 3 if color else 1
    dataset.PhotometricInterpretation = "YBR_FULL" if color else "MONOCHROME2"
    if color:
        dataset.PlanarConfiguration = 0
    dataset.BitsAllocated = dataset.BitsStored = values.dtype.itemsize * 8
    dataset.HighBit = dataset.BitsStored - 1
    dataset.PixelRepresentation = 0
    dataset.PixelData = values.tobytes()
    return dataset


def test_ybr_is_converted_to_rgb_exactly_once():
    dataset = pixel_dataset(np.array([[[76, 85, 255], [150, 44, 21], [29, 255, 107]]], dtype=np.uint8), color=True)
    expected = np.array([[[254, 0, 0], [0, 255, 1], [0, 0, 254]]], dtype=np.uint8)
    np.testing.assert_array_equal(decode_pixels(dataset), expected)
    np.testing.assert_array_equal(DicomCache()._extract_source_pixels(dataset), expected)


def test_explicit_jpeg_ls_decoder_preserves_stored_values():
    values = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    dataset = pixel_dataset(values)
    dataset.compress(JPEGLSLossless)
    np.testing.assert_array_equal(decode_pixels(dataset), values)


def test_required_decoder_missing_is_actionable(monkeypatch):
    import app.services.pixel_codecs as codecs
    dataset = pixel_dataset(np.zeros((8, 8), dtype=np.uint16))
    dataset.file_meta.TransferSyntaxUID = JPEGLSLossless
    monkeypatch.setattr(codecs, "get_decoder", lambda uid: SimpleNamespace(available_plugins=()))
    with pytest.raises(ValueError, match="pyjpegls"):
        decode_pixels(dataset)


def test_pet_volume_transfer_does_not_apply_ct_gradient_gate():
    from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
    from vtkmodules.vtkRenderingCore import vtkColorTransferFunction, vtkVolumeProperty
    from app.services.volume_render_config import create_default_volume_render_config
    from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer

    config = viewer_service._apply_pet_volume_display_config(
        create_default_volume_render_config("bone"), window_width=.4,
        window_center=.2, pseudocolor_preset="hotiron",
    )
    prop = vtkVolumeProperty()
    opacity, gradient = vtkPiecewiseFunction(), vtkPiecewiseFunction()
    prop.SetScalarOpacity(opacity)
    prop.SetGradientOpacity(gradient)
    session = SimpleNamespace(
        mapper=SimpleNamespace(SetBlendModeToComposite=lambda: None),
        volume_property=prop, opacity_func=opacity, gradient_func=gradient,
        color_func=vtkColorTransferFunction(),
    )
    renderer = object.__new__(VtkVolumeRenderer)
    renderer._update_transfer_functions(session, .4, .2, "bone", config, is_pet=True)
    assert prop.GetDisableGradientOpacity() == 1
    assert prop.GetGradientOpacity().GetValue(.01) == pytest.approx(1)
    assert opacity.GetValue(.2) == pytest.approx(.54)
    assert opacity.GetValue(0) == 0
    assert opacity.GetRange() == pytest.approx((0, .4))
    pet_token = renderer._build_transfer_function_token(.4, .2, "bone", config, True)
    ct_token = renderer._build_transfer_function_token(.4, .2, "bone", config, False)
    assert pet_token != ct_token
    renderer._update_transfer_functions(session, 400, 40, "bone", create_default_volume_render_config("bone"))
    assert prop.GetDisableGradientOpacity() == 0
    assert prop.GetGradientOpacity().GetValue(.01) == 0
