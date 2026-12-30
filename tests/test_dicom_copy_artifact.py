from io import BytesIO
import os
from stat import S_IMODE
from threading import Event
from zipfile import ZipFile

import pydicom
import pytest
from fastapi.testclient import TestClient
from pydicom.uid import generate_uid

from app.main import fastapi_app
from app.schemas.dicom import DicomDeidentifyRequest, LoadFolderRequest
from app.services.series_registry import series_registry
from app.services.dicom_deidentify_job_service import DicomDeidentifyJobService
from app.services.dicom_deidentify_service import DicomDeidentifyArtifact
from tests.test_dicom_deidentify_integrity import _write_phi_ct_slice


@pytest.fixture
def named_sources(tmp_path):
    study_uid, series_uid = generate_uid(), generate_uid()
    paths = [tmp_path / f"SYNTHETIC-PRIVATE-{i}.dcm" for i in (1, 2)]
    for index, path in enumerate(paths):
        _write_phi_ct_slice(path, study_uid=study_uid, series_uid=series_uid,
                            instance_number=72, z_position=float(index))
    series_registry.clear()
    try:
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
        yield paths, {"seriesId": loaded.series_list[0].series_id, "fieldKeys": ["datesAndTimes"]}
    finally:
        series_registry.clear()


def test_archive_exposes_no_source_names_or_ids_even_with_duplicate_instance_numbers(named_sources):
    paths, payload = named_sources
    originals = [path.read_bytes() for path in paths]
    response = TestClient(fastapi_app).post("/api/v1/dicom/deidentify", json=payload)
    assert response.status_code == 200
    assert response.headers["X-DicomVision-File-Name"] == "dicom-metadata-copy.zip"
    assert response.headers["X-DicomVision-Series-Folder"] == "dicom-metadata-copy"
    assert response.headers["Cache-Control"] == "no-store"
    with ZipFile(BytesIO(response.content)) as archive:
        assert archive.namelist() == [f"dicom-metadata-copy/instance-{i:05d}.dcm" for i in (1, 2)]
        copies = [pydicom.dcmread(BytesIO(archive.read(member))) for member in archive.namelist()]
    assert {ds.SOPInstanceUID for ds in copies} == {pydicom.dcmread(path).SOPInstanceUID for path in paths}
    assert all(ds.PatientID == "SECRET-123" and ds.StudyDate == "" for ds in copies)
    assert [path.read_bytes() for path in paths] == originals


@pytest.mark.parametrize("field", ["datesAndTimes", "uids"])
@pytest.mark.parametrize("change", ["rewrite", "remove"])
def test_copy_refuses_changed_or_missing_registered_source_without_exposing_path(named_sources, field, change):
    paths, payload = named_sources
    if change == "rewrite":
        source = pydicom.dcmread(paths[-1])
        source.PatientName = "Different^Person"
        source.save_as(paths[-1], enforce_file_format=True)
    else:
        paths[-1].unlink()
    response = TestClient(fastapi_app).post("/api/v1/dicom/deidentify", json={**payload, "fieldKeys": [field]})
    assert response.status_code == 409
    assert not response.content.startswith(b"PK")
    assert "SYNTHETIC-PRIVATE" not in response.text
    assert str(paths[-1].parent) not in response.text


def test_finished_writer_discards_unpublished_copy_and_uses_private_file(tmp_path):
    service = DicomDeidentifyJobService(temp_root=tmp_path / "jobs")
    copy = DicomDeidentifyArtifact(b"synthetic", "dicom-metadata-copy.zip", "application/zip", 1, "zip", "dicom-metadata-copy")
    stored = service._store_artifact("a" * 32, copy)
    try:
        if os.name == "posix":
            assert S_IMODE(stored.path.stat().st_mode) & 0o077 == 0
        # The user cleared the task while its worker was writing this file.
        service._mark_succeeded("a" * 32, stored)
        assert not stored.path.exists()
    finally:
        service._executor.shutdown()


def test_copy_storage_never_overwrites_an_existing_file(tmp_path):
    service = DicomDeidentifyJobService(temp_root=tmp_path)
    copy = DicomDeidentifyArtifact(b"new", "dicom-metadata-copy.zip", "application/zip", 1, "zip", "dicom-metadata-copy")
    existing = tmp_path / ("a" * 32 + ".zip")
    existing.write_bytes(b"existing")
    try:
        with pytest.raises(FileExistsError):
            service._store_artifact("a" * 32, copy)
        assert existing.read_bytes() == b"existing"
    finally:
        service._executor.shutdown()


def test_clear_during_copy_does_not_run_queued_jobs_in_another_workspace(tmp_path, monkeypatch, named_sources):
    paths, _ = named_sources
    original = [path.read_bytes() for path in paths]
    spool = tmp_path / "spool"
    service = DicomDeidentifyJobService(temp_root=spool)
    started, resume = Event(), Event()
    workspaces = []

    def create_copy(payload, *, progress_callback, workspace_id):
        workspaces.append(workspace_id)
        started.set()
        assert resume.wait(timeout=5)
        return DicomDeidentifyArtifact(b"test", "copy.zip", "application/zip", 1, "zip", "copy",
                                      data_version=payload.expected_data_version)

    monkeypatch.setattr("app.services.dicom_deidentify_job_service.dicom_deidentify_service.deidentify_series", create_copy)

    def request(workspace):
        row = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), workspace)
        return DicomDeidentifyRequest(seriesId=row.series_id, fieldKeys=["datesAndTimes"])

    try:
        service.create_job(request("first"), workspace_id="first")
        assert started.wait(timeout=5)
        service.create_job(request("second"), workspace_id="second")
        service.clear()
    finally:
        resume.set()
        service._executor.shutdown(wait=True)
    assert workspaces == ["first"]
    assert list(spool.iterdir()) == []
    assert [path.read_bytes() for path in paths] == original
