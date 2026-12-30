"""Real HTJ2K frames on the routes used by desktop, browser and tablet viewers."""
from io import BytesIO

import httpx
import numpy as np
import pytest
from fastapi import HTTPException
from isotome_core.codec_check import htj2k_sample
from PIL import Image
from pydicom.encaps import encapsulate
from pydicom.uid import HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL, generate_uid

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.services.dicom_cache import DicomCache
from app.services.dicom_compatibility import build_dicom_compatibility_issues
from app.services.pacs_dicomweb_service import PacsDicomwebError, PacsDicomwebService
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view
from tests.test_pacs_dicomweb import _profile


@pytest.fixture
def reset_views():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def ct_series(syntax):
    study, series, frame = (generate_uid() for _ in range(3))
    for z in (2, 0, 1):
        ds = htj2k_sample(syntax)
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.PatientID, ds.SeriesDescription = "SYNTHETIC", "HTJ2K CT"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.InstanceNumber = 3 - z
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0, 0, 2 * z]
        ds.PixelSpacing, ds.SliceThickness = [0.8, 0.8], 2
        ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType = 0.5, -1024 + z, "HU"
        ds.WindowCenter, ds.WindowWidth = -1024 if syntax == HTJ2KLossless else 0, 2048
        yield ds


@pytest.mark.parametrize("syntax", [HTJ2KLossless, HTJ2KLosslessRPCL, HTJ2K])
def test_numeric_stack_volume_and_remote_rendering(tmp_path, syntax, reset_views):
    from app.services.pixel_codecs import decode_pixels

    paths = []
    for ds in ct_series(syntax):
        paths.append(tmp_path / f"{ds.InstanceNumber}.dcm")
        ds.save_as(paths[-1], enforce_file_format=True)
    before = [p.read_bytes() for p in paths]
    stored = np.arange(4096, dtype=np.float32).reshape(64, 64)
    if syntax == HTJ2KLossless:
        stored -= 2048
    elif syntax == HTJ2K:
        decoded = decode_pixels(ds).astype(np.float32)
        assert 0 < np.abs(decoded - stored).max() <= 4
        stored = decoded
    truth = np.stack([stored * 0.5 - 1024 + z for z in range(3)])
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    sid = loaded.series_list[0].series_id
    record = series_registry.get(sid)
    np.testing.assert_array_equal(viewer_service._build_series_volume(record), truth)
    view = create_view(sid, "Stack")
    for z in (2, 0, 1):
        req = SliceRequest(viewId=view.view_id, requestId=f"s{z}", generation=1, sliceIndex=z)
        result = request_slice(viewer_service, req, view.workspace_id)
        np.testing.assert_array_equal(np.frombuffer(result.pixels, dtype="<f4").reshape(64, 64), truth[z])
        assert result.header.layers[0].unit == "HU"
    for kind in ("Stack", "AX", "COR", "SAG"):
        target = view if kind == "Stack" else create_view(sid, kind)
        rendered = viewer_service.render_view_by_id(target.view_id, image_format="png")
        image = Image.open(BytesIO(rendered.image_bytes))
        assert np.ptp(np.asarray(image.convert("L"))) > 0
    assert [p.read_bytes() for p in paths] == before
    issues = build_dicom_compatibility_issues(record)
    assert any(i.code == "lossy-compression-history" for i in issues) == (syntax == HTJ2K)
    assert not any(i.code == "htj2k-lossy-possible" for i in issues)


def test_compatibility_reports_history_separately_after_pacs_decompression(tmp_path, reset_views):
    for index, ds in enumerate(ct_series(HTJ2K)):
        if index == 0:
            ds.LossyImageCompressionMethod = "ISO_15444_15"
            ds.decompress(generate_instance_uid=False)
        elif index == 1:
            del ds.LossyImageCompression
        ds.save_as(tmp_path / f"{index}.dcm", enforce_file_format=True)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    record = series_registry.get(loaded.series_list[0].series_id)
    counts = {i.code: i.affected_instances for i in build_dicom_compatibility_issues(record)}
    assert counts["lossy-compression-history"] == 2
    assert counts["htj2k-lossy-possible"] == 1


def test_dimse_rpcl_only_peer_reaches_the_calibrated_volume(tmp_path, reset_views):
    from pydicom.uid import CTImageStorage
    from pynetdicom import AE, evt
    from pynetdicom.sop_class import StudyRootQueryRetrieveInformationModelGet as GET
    from app.schemas.pacs import PacsDimseProfile
    from app.services.pacs_dimse_service import PacsDimseService

    frames = list(ct_series(HTJ2KLosslessRPCL))

    def handle_get(event):
        assert event.identifier.SeriesInstanceUID == frames[0].SeriesInstanceUID
        yield len(frames)
        for frame in frames:
            yield 0xFF00, frame

    ae = AE(ae_title="RPCLLAB")
    ae.add_supported_context(GET)
    ae.add_supported_context(CTImageStorage, HTJ2KLosslessRPCL, scu_role=False, scp_role=True)
    server = ae.start_server(("127.0.0.1", 0), block=False, evt_handlers=[(evt.EVT_C_GET, handle_get)])
    try:
        profile = PacsDimseProfile(id="lab", name="lab", host="127.0.0.1", port=server.server_address[1],
                                   calledAeTitle="RPCLLAB")
        count = PacsDimseService().retrieve_series(
            profile, study_instance_uid=frames[0].StudyInstanceUID,
            series_instance_uid=frames[0].SeriesInstanceUID, output_dir=tmp_path,
        )
        assert count == 3
    finally:
        server.shutdown()
        ae.shutdown()
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    record = series_registry.get(loaded.series_list[0].series_id)
    assert all(item.transfer_syntax_uid == HTJ2KLosslessRPCL for item in record.instances)
    ramp = np.arange(4096, dtype=np.float32).reshape(64, 64)
    expected = np.stack([ramp * 0.5 - 1024 + z for z in range(3)])
    np.testing.assert_array_equal(viewer_service._build_series_volume(record), expected)


def test_htj2k_never_takes_first_frame_as_a_multiframe_series():
    ds = htj2k_sample(HTJ2KLosslessRPCL)
    ds.NumberOfFrames = 2
    with pytest.raises(HTTPException) as error:
        DicomCache()._extract_source_pixels(ds)
    assert error.value.status_code == 422


def test_invalid_htj2k_returns_a_read_error():
    ds = htj2k_sample(HTJ2KLossless)
    ds.PixelData = encapsulate([b"invalid"])
    with pytest.raises(HTTPException) as error:
        DicomCache()._extract_source_pixels(ds)
    assert error.value.status_code == 400
    assert "codec.failed" in error.value.detail


@pytest.mark.parametrize("syntax", [HTJ2KLossless, HTJ2KLosslessRPCL, HTJ2K])
def test_wado_thumbnail_uses_lossless_retry_only(syntax):
    ds = htj2k_sample(syntax)
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    buffer = BytesIO()
    ds.save_as(buffer, enforce_file_format=True)
    requests = []

    def serve(req):
        requests.append(req.headers["accept"])
        if len(requests) == 1:
            return httpx.Response(406)
        return httpx.Response(200, content=buffer.getvalue(), headers={"Content-Type": "application/dicom"})

    service = PacsDicomwebService(transport=httpx.MockTransport(serve))
    kwargs = dict(study_instance_uid=ds.StudyInstanceUID, series_instance_uid=ds.SeriesInstanceUID,
                  sop_instance_uid=ds.SOPInstanceUID)
    if syntax == HTJ2K:
        with pytest.raises(PacsDicomwebError, match="lossless HTJ2K"):
            service.download_instance(_profile(), **kwargs)
    else:
        kind, encoded = service.render_downloaded_instance_thumbnail(_profile(), **kwargs)
        assert kind == "image/png"
        assert np.ptp(np.asarray(Image.open(BytesIO(encoded)).convert("L"))) > 0
    assert len(requests) == 2 and requests[0].startswith("application/dicom, ")
    assert HTJ2KLossless in requests[0] and HTJ2KLosslessRPCL in requests[0]
    assert all(HTJ2K not in header and "*" not in header for header in requests)
    assert HTJ2KLossless in requests[1] and HTJ2KLosslessRPCL in requests[1] and HTJ2K not in requests[1]


@pytest.mark.parametrize("status", [401, 403, 404, 500, 406])
def test_wado_failure_does_not_repeat_auth_or_loop(status):
    requests = []

    def serve(req):
        requests.append(req)
        return httpx.Response(status)

    service = PacsDicomwebService(transport=httpx.MockTransport(serve))
    with pytest.raises(PacsDicomwebError) as error:
        service.download_instance(_profile(), study_instance_uid="1.2.3", series_instance_uid="1.2.3.1",
                                  sop_instance_uid="1.2.3.1.1")
    assert len(requests) == (2 if status == 406 else 1)
    assert error.value.status_code == status


@pytest.mark.parametrize("status, valid_identity", [(200, False), (206, True)])
def test_retry_rejects_mismatched_instance_or_partial_response(status, valid_identity):
    ds = htj2k_sample(HTJ2KLosslessRPCL)
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    buffer = BytesIO()
    ds.save_as(buffer, enforce_file_format=True)

    def serve(req):
        if req.headers["accept"].startswith("application/dicom, "):
            return httpx.Response(406)
        return httpx.Response(status, content=buffer.getvalue(), headers={"Content-Type": "application/dicom"})

    service = PacsDicomwebService(transport=httpx.MockTransport(serve))
    with pytest.raises(PacsDicomwebError):
        service.download_instance(_profile(), study_instance_uid=ds.StudyInstanceUID,
                                  series_instance_uid=ds.SeriesInstanceUID,
                                  sop_instance_uid=ds.SOPInstanceUID if valid_identity else generate_uid())


@pytest.mark.parametrize("syntax", [HTJ2KLossless, HTJ2KLosslessRPCL, HTJ2K])
def test_wado_original_representation_requires_matching_identity(syntax):
    ds = htj2k_sample(syntax)
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    stream = BytesIO()
    ds.save_as(stream, enforce_file_format=True)

    def serve(req):
        return httpx.Response(200, content=stream.getvalue(), headers={"Content-Type": "application/dicom"})

    service = PacsDicomwebService(transport=httpx.MockTransport(serve))
    args = dict(study_instance_uid=ds.StudyInstanceUID, series_instance_uid=ds.SeriesInstanceUID,
                sop_instance_uid=ds.SOPInstanceUID)
    assert service.download_instance(_profile(), **args) == stream.getvalue()
    for key in args:
        with pytest.raises(PacsDicomwebError, match="requested instance"):
            service.download_instance(_profile(), **(args | {key: generate_uid()}))
