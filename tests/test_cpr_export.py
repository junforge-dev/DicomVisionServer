import os
from unittest.mock import Mock

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException
from app.core.workspace import WORKSPACE_HEADER
from app.main import fastapi_app
from app.services.viewer_service import viewer_service
from app.services.pixel_header_risk import HeaderUnavailable, classify_pixel_headers
from app.services.series_registry import series_registry
from app.schemas.dicom import LoadFolderRequest
from tests.support.dicom_phantoms import write_ct_series
from tests.test_numeric_slice import create_view
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state


@pytest.mark.parametrize("case,expected", [
    ("clear","noDeclaredRisk"),("missing","unmarked"),("burned","declaredRisk"),
    ("face","declaredRisk"),("overlay","declaredRisk"),("unknownClass","notAdmitted"),
    ("separate", "noDeclaredRisk"), ("late-bit", "declaredRisk"), ("isolated-bit", "declaredRisk"),
    ("missing-bit", "declaredRisk"), ("missing-overlay-data", "declaredRisk"),
    ("truncated-overlay", "declaredRisk"), ("split-groups", "declaredRisk"),
    ("orphan-overlay-data", "declaredRisk"), ("bounded-overlay", "noDeclaredRisk"),
    ("deflated", "unverifiable"), ("wrong-sop", "changed")])
def test_export_checks_every_source_header_without_returning_patient_data(tmp_path, case, expected, monkeypatch):
    _clear_viewer_state()
    write_ct_series(tmp_path,volume_hu=np.arange(3*6*8,dtype=np.int16).reshape(3,6,8),spacing_zyx_mm=(1,1,1))
    paths=sorted(tmp_path.rglob("*.dcm"))
    assert len(paths)==3
    for path in paths:
        ds=pydicom.dcmread(path)
        ds.BurnedInAnnotation="NO"
        if case == "late-bit" and path == paths[0]:
            del ds.BurnedInAnnotation
        if path==paths[-1]:
            if case=="missing": del ds.BurnedInAnnotation
            if case=="burned": ds.BurnedInAnnotation="YES"
            if case=="face": ds.RecognizableVisualFeatures="YES"
            if case=="overlay": ds.add_new(0x60000100,"US",16)
            if case=="unknownClass": ds.SOPClassUID="1.2.3.4.5.6"
            # Use the last repeating group. Six 8-pixel rows occupy three 16-bit words.
            if case in {"separate", "late-bit", "missing-bit", "missing-overlay-data", "truncated-overlay", "split-groups"}:
                for element, vr, value in [(0x0010, "US", 6), (0x0011, "US", 8), (0x0040, "CS", "G"),
                                           (0x0050, "SS", [1, 1]), (0x0100, "US", 1)]:
                    ds.add_new((0x601E, element), vr, value)
                if case != "missing-bit":
                    ds.add_new((0x6000 if case == "split-groups" else 0x601E, 0x0102), "US",
                               7 if case == "late-bit" else 0)
                if case != "missing-overlay-data":
                    ds.add_new((0x601E, 0x3000), "OW", bytes(2 if case == "truncated-overlay" else 6))
            if case == "isolated-bit":
                ds.add_new((0x601E, 0x0102), "US", 0)
            if case == "orphan-overlay-data":
                ds.add_new((0x601E, 0x3000), "OW", bytes(6))
            if case == "bounded-overlay":
                for element, vr, value in [(0x0010, "US", 256), (0x0011, "US", 256),
                                           (0x0040, "CS", "G"), (0x0050, "SS", [1, 1]),
                                           (0x0100, "US", 1), (0x0102, "US", 0), (0x3000, "OB", bytes(8192))]:
                    ds.add_new((0x6000, element), vr, value)
            if case == "deflated":
                ds.file_meta.TransferSyntaxUID = pydicom.uid.DeflatedExplicitVRLittleEndian
        ds.save_as(path)
    try:
        series=series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0]
        if expected=="notAdmitted":
            with pytest.raises(HTTPException) as error:
                create_view(series.series_id,"AX")
            assert error.value.status_code==422
            return
        view=create_view(series.series_id,"AX")
        version=viewer_service._build_series_volume_cache_key(series_registry.get(series.series_id))
        if case == "bounded-overlay":
            monkeypatch.setattr("app.services.pixel_header_risk._MAX_HEADER_BYTES", 4096)
        if case == "wrong-sop":
            replaced = pydicom.dcmread(paths[-1])
            replaced.SOPInstanceUID = pydicom.uid.generate_uid()
            replaced.save_as(paths[-1])
        client=TestClient(fastapi_app)
        def post(workspace=view.workspace_id,source=version):
            return client.post("/api/v1/view/cpr/export-check",headers={WORKSPACE_HEADER:workspace},
                               json={"viewId":view.view_id,"dataVersion":source})
        assert post("other-workspace").status_code==404
        assert post(source="old").status_code==409
        response=post()
        if expected == "unverifiable":
            assert response.status_code == 422
            assert response.json() == {"detail": "Could not verify CPR source headers"}
            return
        if expected == "changed":
            assert response.status_code == 409
            assert response.json() == {"detail": "CPR source instance has changed"}
            return
        assert response.status_code==200,response.text
        assert response.json()=={"dataVersion":version,"pixelRisk":expected}
        if case=="clear":
            assert post().json() == response.json()
            ds=pydicom.dcmread(paths[-1]);ds.PatientName="changed";ds.save_as(paths[-1])
            assert post().status_code==409
            paths[-1].unlink()
            unavailable=post()
            assert unavailable.status_code==422
            assert str(tmp_path) not in unavailable.text
    finally:
        _clear_viewer_state()


def test_multiframe_separate_overlay_is_packed_contiguously(tmp_path):
    path, = write_ct_series(tmp_path, np.zeros((1, 3, 3))).paths
    ds = pydicom.dcmread(path)
    ds.NumberOfFrames = 3
    ds.PixelData *= 3
    ds.BurnedInAnnotation = "NO"
    for element, vr, value in [(0x0010, "US", 3), (0x0011, "US", 3), (0x0015, "IS", "3"),
                               (0x0040, "CS", "G"), (0x0050, "SS", [1, 1]), (0x0051, "US", 1),
                               (0x0100, "US", 1), (0x0102, "US", 0), (0x3000, "OW", bytes(4))]:
        ds.add_new((0x6000, element), vr, value)
    ds.save_as(path)
    assert classify_pixel_headers([(path, ds.SOPInstanceUID)]) == "noDeclaredRisk"


def test_opened_header_must_be_regular_before_parsing(tmp_path, monkeypatch):
    path = tmp_path / "source"
    path.touch()
    # A harmless regular file whose opened descriptor is reported as a directory.
    directory_stat = tmp_path.stat()
    opener = Mock(wraps=os.open)
    parser = Mock()
    monkeypatch.setattr(os, "open", opener)
    monkeypatch.setattr(os, "fstat", lambda fd: directory_stat)
    monkeypatch.setattr("app.services.pixel_header_risk.read_partial", parser)

    with pytest.raises(HeaderUnavailable) as error:
        classify_pixel_headers([(path, "unused")])
    parser.assert_not_called()
    opener.assert_called_once()
    nonblock = getattr(os, "O_NONBLOCK", 0)
    assert opener.call_args.args[1] & nonblock == nonblock
    assert str(path) not in str(error.value)


def test_historical_reference_reopens_long_plane_and_rejects_over_budget(tmp_path):
    import hashlib

    volume = np.arange(3 * 6 * 8, dtype=np.int16).reshape(3, 6, 8)
    fixture = write_ct_series(tmp_path, volume, spacing_zyx_mm=(1, 1, 1))
    uid = str(pydicom.dcmread(fixture.paths[0], stop_before_pixels=True).FrameOfReferenceUID)
    _clear_viewer_state()
    try:
        series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0]
        view = create_view(series.series_id, "AX")
        record = series_registry.get(series.series_id)
        expected = np.full(5000, np.nan, dtype="<f4")
        expected[:8] = volume[1, 2]
        pose = dict(center=[2499.5, 2, 1], row=[0, 1, 0], col=[1, 0, 0], normal=[0, 0, 1],
                    width=5000, height=1, spacingRow=1, spacingCol=1)
        request = dict(viewId=view.view_id, requestId="archive", generation=1,
                       dataVersion=viewer_service._build_series_volume_cache_key(record),
                       pose=pose, pixelFingerprint=hashlib.sha256(expected.tobytes()).hexdigest(),
                       frameOfReferenceUid=uid)
        client = TestClient(fastapi_app)
        url = "/api/v1/view/cpr/reference/history"
        response = client.post(url, json=request)
        assert response.status_code == 200, response.text
        assert response.content.endswith(expected.tobytes())
        request["pose"] = {**pose, "height": 1000}
        assert client.post(url, json=request).status_code == 422
    finally:
        _clear_viewer_state()


@pytest.mark.parametrize("syntax", ["explicit", "implicit", "rle"])
@pytest.mark.parametrize("problem", ["late-burned", "late-face", "late-overlay", "hidden-tail",
                                    "multi-flag", "embedded-nul", "malformed-flag", "clean"])
def test_cpr_export_reads_the_complete_header_and_rejects_hidden_identity_flags(tmp_path, syntax, problem):
    import struct

    paths = write_ct_series(tmp_path, np.arange(3 * 6 * 8).reshape(3, 6, 8)).paths
    for path in paths:
        ds = pydicom.dcmread(path)
        ds.BurnedInAnnotation = "NO"
        if syntax == "implicit":
            ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
        elif syntax == "rle":
            ds.compress(pydicom.uid.RLELossless)
        if path == paths[-1]:
            if problem == "multi-flag":
                ds.BurnedInAnnotation = ["NO", "YES"]
            if problem == "malformed-flag":
                if syntax == "implicit":  # No VR field in the implicit encoding.
                    ds.RecognizableVisualFeatures = ["NO", "YES"]
                else:
                    ds.add_new(0x00280301, "OB", b"YES\0")
            if problem == "embedded-nul":
                ds.BurnedInAnnotation = "Y\0ES"
        ds.save_as(path, enforce_file_format=True)
    if problem.startswith("late-") or problem == "hidden-tail":
        tag = {"late-face": (0x0028, 0x0302), "late-overlay": (0x6002, 0x0102)}.get(problem, (0x0028, 0x0301))
        value = b"YES " if problem != "late-overlay" else struct.pack("<H", 14)
        vr = b"CS" if problem != "late-overlay" else b"US"
        with paths[-1].open("ab") as stream:
            if problem == "hidden-tail":
                stream.write(struct.pack("<HHI", 0xFFFE, 0xE00D, 0))
            stream.write(struct.pack("<HH", *tag))
            stream.write(struct.pack("<I", len(value)) if syntax == "implicit" else
                         struct.pack("<2sH", vr, len(value)))
            stream.write(value)

    _clear_viewer_state()
    try:
        series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0]
        view = create_view(series.series_id, "AX")
        version = viewer_service._build_series_volume_cache_key(series_registry.get(series.series_id))
        response = TestClient(fastapi_app).post("/api/v1/view/cpr/export-check",
            headers={WORKSPACE_HEADER: view.workspace_id}, json={"viewId": view.view_id, "dataVersion": version})
        assert str(tmp_path) not in response.text
        if problem == "hidden-tail":
            assert response.status_code == 422
        else:
            assert response.status_code == 200
            assert response.json()["pixelRisk"] == ("noDeclaredRisk" if problem == "clean" else "declaredRisk")
    finally:
        _clear_viewer_state()


@pytest.mark.parametrize("encapsulated", [True, False])
def test_cpr_header_scan_skips_large_samples_within_the_read_budget(tmp_path, monkeypatch, encapsulated):
    from pydicom.encaps import encapsulate

    path, = write_ct_series(tmp_path, np.zeros((1, 32, 32))).paths
    ds = pydicom.dcmread(path)
    ds.BurnedInAnnotation = "NO"
    # The header check must skip fragments by length without inspecting pixel bytes.
    payload = b"\x28\x00\x01\x03CS\x04\x00YES " * 16384
    if encapsulated:
        ds.file_meta.TransferSyntaxUID = pydicom.uid.RLELossless
        ds.PixelData = encapsulate([payload], fragments_per_frame=3)
        ds["PixelData"].is_undefined_length = True
    else:
        ds.PixelData = payload
    ds.save_as(path, enforce_file_format=True)
    monkeypatch.setattr("app.services.pixel_header_risk._MAX_HEADER_BYTES", 4096)
    assert classify_pixel_headers([(path, ds.SOPInstanceUID)]) == "noDeclaredRisk"
