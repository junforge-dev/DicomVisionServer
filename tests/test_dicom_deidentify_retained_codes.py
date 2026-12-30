"""A metadata copy may not retain selected identity values as technical codes."""
from io import BytesIO
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient
from isotome_core.errors import IsotomeValueError

from app.api.routes import dicom
from app.main import fastapi_app
from app.services.dicom_deidentify_job_service import DicomDeidentifyJobService
from app.services.series_registry import series_registry
from tests.support.dicom_phantoms import write_ct_series
from tests.test_dicom_tags_api import _wait_for_dicom_job


_COPY = "/api/v1/dicom/deidentify"
_ERROR = "A retained DICOM code may contain selected identifying information"
_ID = "SYNTHETIC226"
_FIELDS = [
    "patientIdentity", "patientDemographics", "datesAndTimes", "accessionInstitution",
    "physiciansOperators", "privateTags", "uids",
]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    workspace_id = str(uuid4())
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": workspace_id})
    spool = tmp_path / "spool"
    jobs = DicomDeidentifyJobService(temp_root=spool)
    monkeypatch.setattr(dicom, "dicom_deidentify_job_service", jobs)

    def register(*, patient_id=_ID, other_at=None, code_at=None, nested=False):
        folder = tmp_path / uuid4().hex
        paths = write_ct_series(folder, np.arange(216).reshape(3, 8, 9)).paths
        for index, path in enumerate(paths):
            ds = pydicom.dcmread(path)
            ds.PatientID = patient_id
            ds.PatientName = "Review^Demo"
            ds.StudyDate = "20261201"
            if index == other_at:
                if nested:
                    old = pydicom.Dataset()
                    old.PatientID = _ID
                    ds.add_new(0x00111011, "SQ", [old])
                else:
                    ds.OtherPatientIDs = _ID
            if index == code_at:
                ds.ImageType.append(_ID)
            ds.save_as(path, enforce_file_format=True)
        reply = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(folder)})
        assert reply.status_code == 200
        row, = reply.json()["seriesList"]
        assert row["instanceCount"] == 3
        return {"seriesId": row["seriesId"], "expectedDataVersion": row["dataVersion"]}, paths

    try:
        yield client, register, spool
    finally:
        jobs._executor.shutdown()
        jobs.clear()
        client.close()
        series_registry.clear(workspace_id)


@pytest.mark.parametrize(("patient_id", "other_at", "code_at", "nested"), [
    (_ID, None, 2, False),         # Same dataset, after two otherwise exportable slices.
    ("OTHER226", 0, 2, False),    # Identity only in an earlier instance.
    ("OTHER226", 2, 0, False),    # Identity only in a later instance.
    ("OTHER226", 0, 2, True),     # A discarded item still supplies evidence.
    ("OTHER226", 2, 0, True),
])
@pytest.mark.parametrize("as_job", [False, True])
def test_retained_identifier_rejects_whole_copy(workspace, patient_id, other_at, code_at, nested, as_job):
    client, register, spool = workspace
    source, paths = register(patient_id=patient_id, other_at=other_at, code_at=code_at, nested=nested)
    originals = [path.read_bytes() for path in paths]
    payload = {**source, "fieldKeys": _FIELDS}
    if as_job:
        created = client.post(_COPY + "/jobs", json=payload)
        assert created.status_code == 202
        status = _wait_for_dicom_job(client, created.json()["statusUrl"])
        assert status["status"] == "failed" and status["error"] == _ERROR
        assert status["artifactUrl"] is None and status["modifiedCount"] is None
        assert status["processedCount"] == 2
        assert _ID not in str(status) and "export.identifyingCode" not in str(status)
        assert client.get(f"{_COPY}/jobs/{status['jobId']}/artifact").status_code == 409
    else:
        response = client.post(_COPY, json=payload)
        assert response.status_code == 422
        assert response.json() == {"detail": _ERROR}
    assert not list(spool.iterdir())
    assert [path.read_bytes() for path in paths] == originals


def test_guard_does_not_cross_exports_or_process_unselected_identity(workspace):
    client, register, _ = workspace
    # Valid in separate exports, but a shared guard would link the ID in A to the code in B.
    source_a, _ = register()
    source_b, _ = register(patient_id="OTHER226", code_at=2)
    source_c, paths = register(code_at=2)
    for source in (source_a, source_b):
        response = client.post(_COPY, json={**source, "fieldKeys": ["patientIdentity"]})
        assert response.status_code == 200
        with ZipFile(BytesIO(response.content)) as archive:
            assert all(pydicom.dcmread(BytesIO(archive.read(name))).PatientID.startswith("ANON-")
                       for name in archive.namelist())

    response = client.post(_COPY, json={**source_c, "fieldKeys": ["datesAndTimes"]})
    assert response.status_code == 200
    with ZipFile(BytesIO(response.content)) as archive:
        copies = [pydicom.dcmread(BytesIO(archive.read(name))) for name in archive.namelist()]
    assert all(ds.PatientID == _ID and ds.StudyDate == "" for ds in copies)
    assert sum(_ID in ds.ImageType for ds in copies) == 1
    assert sorted(ds.PixelData for ds in copies) == sorted(pydicom.dcmread(p).PixelData for p in paths)


def test_other_domain_errors_are_not_reported_as_identifying_codes(workspace, monkeypatch):
    client, register, _ = workspace
    source, _ = register()

    def fail(*args, **kwargs):
        raise IsotomeValueError("export.unrelated")

    monkeypatch.setattr("app.services.dicom_deidentify_service.deidentify_dataset", fail)
    with pytest.raises(IsotomeValueError, match="export.unrelated"):
        client.post(_COPY, json={**source, "fieldKeys": _FIELDS})
