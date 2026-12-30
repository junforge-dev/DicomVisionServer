"""A workspace release retires jobs along with their registered sources."""
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.routes import dicom, pacs
from app.core.workspace import WORKSPACE_HEADER
from app.main import fastapi_app
from app.services import workspace_activity
from app.services.series_registry import series_registry
from app.services.workspace_activity import workspace_activity_service as activity
from tests.support.dicom_phantoms import write_ct_series


@pytest.fixture
def clients():
    keys = [uuid4().hex, uuid4().hex]
    try:
        yield tuple(TestClient(fastapi_app, headers={
            WORKSPACE_HEADER: key, "X-DicomVision-Workspace-Lifetime": "session",
        }) for key in keys)
    finally:
        for key in keys:
            activity.release(key)


def _completed(client, created):
    url = created.json()["statusUrl"]
    deadline = monotonic() + 5
    while True:
        reply = client.get(url)
        assert reply.status_code == 200
        status = reply.json()
        if status["status"] not in ("pending", "running"):
            assert status["status"] == "succeeded"
            return status
        assert monotonic() < deadline
        sleep(.01)


@pytest.mark.parametrize("route, fields", [
    ("modifyTag", {"tagPath": ["00100020"], "value": "changed"}),
    ("deidentify", {"fieldKeys": ["patientIdentity"]}),
])
@pytest.mark.parametrize("expiry", [False, True])
def test_release_revokes_copy_download_and_status_for_just_its_owner(
    clients, tmp_path, monkeypatch, route, fields, expiry,
):
    now = [100.0]
    monkeypatch.setattr(workspace_activity, "monotonic", lambda: now[0])
    owner, peer = clients
    folder = tmp_path / "images"
    paths = write_ct_series(folder, np.arange(27).reshape(3, 3, 3)).paths
    originals = [p.read_bytes() for p in paths]

    def create(client):
        row = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(folder)}).json()["seriesList"][0]
        created = client.post(f"/api/v1/dicom/{route}/jobs", json={"seriesId": row["seriesId"], **fields})
        assert created.status_code == 202
        return _completed(client, created)

    first = create(owner)
    saved = tmp_path / "saved"
    download = owner.get(first["artifactUrl"])
    assert download.status_code == 200
    saved.write_bytes(download.content)
    service = dicom.dicom_tag_job_service if route == "modifyTag" else dicom.dicom_deidentify_job_service
    temporary = service.get_completed_artifact(first["jobId"], owner.headers[WORKSPACE_HEADER]).path
    assert temporary.read_bytes() == download.content
    service._executor.submit(lambda: None).result(timeout=5)  # account for the job's lease callback
    for key in ("statusUrl", "artifactUrl"):
        assert peer.get(first[key]).status_code == 404
    now[0] += 45
    second = create(peer)
    if expiry:
        now[0] += 20
        activity.collect_idle(60)
    else:
        assert owner.post("/api/v1/workspace/release").status_code == 200
    assert owner.get("/api/v1/workspace/stats").json()["series"]["total"] == 0
    for key in ("artifactUrl", "statusUrl"):
        assert peer.get(second[key]).status_code == 200
        assert owner.get(first[key]).status_code == 404
    assert not temporary.exists()
    assert saved.read_bytes() == download.content
    assert [p.read_bytes() for p in paths] == originals


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
@pytest.mark.parametrize("in_flight", [False, True])
def test_release_revokes_pacs_job_and_late_delivery_cannot_register(
    clients, monkeypatch, tmp_path, protocol, in_flight,
):
    from tests.test_pacs_selection import PROFILE, SERIES, STUDY, _instance

    owner, peer = clients
    started, resume, finished = Event(), Event(), Event()
    sop = "1.2.840.1"
    content = _instance(sop, patient="SYNTH-P")

    def deliver():
        started.set()
        assert resume.wait(5)
        return content

    if protocol == "dimse":
        service = pacs.pacs_dimse_download_job_service

        def retrieve(*args, output_dir, **kwargs):
            output_dir.mkdir()
            (output_dir / "one.dcm").write_bytes(deliver())
            return 1

        monkeypatch.setattr(service._dimse_service, "retrieve_series", retrieve)
    else:
        service = pacs.pacs_wado_download_job_service
        monkeypatch.setattr(service._dicomweb_service, "query_instance_uids", lambda *a, **kw: [sop])
        monkeypatch.setattr(service._dicomweb_service, "download_instance", lambda *a, **kw: deliver())

    monkeypatch.setattr(service, "_cache_root", tmp_path)
    run = service._run_job

    def observed(*args):
        try:
            run(*args)
        finally:
            finished.set()

    monkeypatch.setattr(service, "_run_job", observed)
    try:
        created = owner.post(f"/api/v1/pacs/{protocol}/downloadSeries/jobs", json={
            "profile": PROFILE, "studyInstanceUid": STUDY, "seriesInstanceUid": SERIES,
        })
        assert created.status_code == 200
        assert started.wait(3)
        url = created.json()["statusUrl"]
        assert peer.get(url).status_code == 404
        if not in_flight:
            resume.set()
            assert finished.wait(5)
            assert _completed(owner, created)["seriesList"]
        assert owner.post("/api/v1/workspace/release").status_code == 200
        # A new connection can reuse the same ID while the previous download finishes.
        assert owner.get("/api/v1/workspace/stats").json()["series"]["total"] == 0
    finally:
        resume.set()
        assert finished.wait(5)
    assert not series_registry.list_all(owner.headers[WORKSPACE_HEADER])
    assert owner.get(url).status_code == 404
    assert [p.read_bytes() for p in tmp_path.rglob("*.dcm")] == ([] if in_flight else [content])


@pytest.mark.parametrize("route, fields", [
    ("modifyTag", {"tagPath": ["00100020"], "value": "changed"}),
    ("deidentify", {"fieldKeys": ["patientIdentity"]}),
])
def test_release_during_copy_staging_discards_unpublished_file(clients, tmp_path, monkeypatch, route, fields):
    owner, _ = clients
    service = dicom.dicom_tag_job_service if route == "modifyTag" else dicom.dicom_deidentify_job_service
    folder = tmp_path / "images"
    write_ct_series(folder, np.arange(27).reshape(3, 3, 3))
    source = {"folderPath": str(folder)}
    row = owner.post("/api/v1/dicom/loadFolder", json=source).json()["seriesList"][0]
    staged, resume = Event(), Event()
    store = service._store_artifact
    files = []

    def pause(*args):
        artifact = store(*args)
        files.append(artifact.path)
        staged.set()
        assert resume.wait(5)
        return artifact

    monkeypatch.setattr(service, "_store_artifact", pause)
    try:
        created = owner.post(f"/api/v1/dicom/{route}/jobs", json={"seriesId": row["seriesId"], **fields})
        assert created.status_code == 202 and staged.wait(3)
        assert owner.post("/api/v1/workspace/release").status_code == 200
        assert owner.post("/api/v1/dicom/loadFolder", json=source).status_code == 200
    finally:
        resume.set()
        service._executor.submit(lambda: None).result(timeout=5)
    assert not files[0].exists()
    assert owner.get(created.json()["statusUrl"]).status_code == 404
    assert owner.get("/api/v1/workspace/stats").json()["series"]["total"] == 1


@pytest.mark.parametrize("route, fields", [
    ("modifyTag", {"tagPath": ["00100020"], "value": "changed"}),
    ("deidentify", {"fieldKeys": ["patientIdentity"]}),
])
@pytest.mark.parametrize("first_read", ["statusUrl", "artifactUrl"])
def test_download_expires_without_another_submission(clients, tmp_path, route, fields, first_read):
    from datetime import timedelta

    owner, _ = clients
    service = dicom.dicom_tag_job_service if route == "modifyTag" else dicom.dicom_deidentify_job_service
    write_ct_series(tmp_path, np.arange(27).reshape(3, 3, 3))
    row = owner.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}).json()["seriesList"][0]
    created = owner.post(f"/api/v1/dicom/{route}/jobs", json={"seriesId": row["seriesId"], **fields})
    result = _completed(owner, created)
    assert owner.get(result["artifactUrl"]).status_code == 200
    with service._lock:
        job = service._jobs[result["jobId"]]
        temporary = job.artifact.path
        job.completed_at -= timedelta(seconds=service._ARTIFACT_MAX_AGE_SECONDS + 1)
    assert owner.get(result[first_read]).status_code == 404
    assert not temporary.exists()
    for key in ("statusUrl", "artifactUrl"):
        assert owner.get(result[key]).status_code == 404
