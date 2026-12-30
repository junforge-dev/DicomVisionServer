"""Invalidate in-flight 4D bytes if an unchanged real phase loses a trusted neighbor."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from fastapi.testclient import TestClient
import numpy as np
from pydicom import dcmread
import pytest

from app.main import fastapi_app
from app.services.series_registry import series_registry
from app.services.slice_service import NumericSlice
from app.services.view_registry import view_registry
from tests.support.dicom_phantoms import write_pet_bqml_series
from tests.test_archive_conflicts import altered
from tests.test_phase_conflicts import open_view, ordered_ids
from tests.test_retained_upload import files, upload  # noqa: F401


def _phase(client, root, index):
    response = client.post("/api/v1/dicom/fourD/phases", json={
        "seriesId": root, "includePreviewImages": False,
    })
    return response.raise_for_status().json()["fourDPhases"][index]


@pytest.mark.parametrize("phase, index, conflict", [
    (True, 0, True), (True, 2, True), (False, 0, True), (False, 2, True), (True, 0, False),
])
def test_late_http_response_bound_to_current_phase_eligibility(
    files, tmp_path, monkeypatch, phase, index, conflict,
):
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": "owner"})
    first = upload(files)
    root = ordered_ids(first)[0]
    chosen = _phase(client, root, index)
    sid = chosen["seriesId"]
    vid = open_view(client, sid, root if phase else None, chosen["stablePhaseKey"] if phase else None)

    def sample():
        return client.post("/api/v1/view/slice", headers={"Accept-Encoding": "identity"}, json={"viewId": vid})

    initial = sample()
    assert initial.status_code == 200
    packed, release = Event(), Event()
    encode = NumericSlice.http_bytes

    def hold(frame):
        data = encode(frame)
        if frame.header.view_id == vid:
            packed.set()
            assert release.wait(8)
        return data

    with monkeypatch.context() as temporary, ThreadPoolExecutor(max_workers=1) as worker:
        temporary.setattr(NumericSlice, "http_bytes", hold)
        pending = worker.submit(sample)
        try:
            assert packed.wait(8)
            last = altered(files[-1], tmp_path) if conflict else files[-1]
            upload([*files[-3:-1], last], prefix="copy/", sequence=2, revision=first["registrationRevision"])
            assert series_registry.get(sid, workspace_id="owner").phase_source_conflict is conflict
        finally:
            release.set()
        stale = pending.result(timeout=8)

    retry = sample()
    client.close()
    if phase and conflict:
        assert retry.status_code == 422
        assert stale.status_code == 409
        assert "x-slice-frame-id" not in stale.headers
        assert str(tmp_path) not in stale.text and sid not in stale.text
    else:
        assert stale.status_code == retry.status_code == 200
        assert stale.content == initial.content
        assert stale.headers["x-slice-frame-id"] == retry.headers["x-slice-frame-id"]


def test_only_new_phase_withdrawal_retires_an_unchanged_view(files, tmp_path):
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": "owner"})
    first = upload(files)
    root = ordered_ids(first)[0]
    phase = _phase(client, root, 0)
    sid = phase["seriesId"]

    ct = dcmread(files[0])
    series = write_pet_bqml_series(tmp_path / "pt", np.ones((3, 6, 6)), patient_id=ct.PatientID)
    for path in series.paths:
        ds = dcmread(path)
        ds.PatientName, ds.IssuerOfPatientID = ct.PatientName, ct.IssuerOfPatientID
        ds.StudyInstanceUID = ct.StudyInstanceUID
        ds.save_as(path, enforce_file_format=True)
    pet = upload(series.paths, prefix="pet/", sequence=2, revision=first["registrationRevision"])
    tracked = open_view(client, sid, root, phase["stablePhaseKey"])
    plain = [open_view(client, sid, pane=pane) for pane in ("Stack", "AX")]
    fused = client.post("/api/v1/view/create", json={
        "viewType": "FusionOverlayAxial", "seriesId": sid, "secondarySeriesId": pet["seriesId"],
    }).raise_for_status().json()["viewId"]
    client.post("/api/v1/view/setSize", json={
        "viewId": fused, "opType": "setSize", "size": {"width": 120, "height": 100},
    }).raise_for_status()
    plain.append(fused)

    def frame(vid):
        return client.post("/api/v1/view/slice", json={"viewId": vid})

    def revisions():
        return [view_registry.get(vid, workspace_id="owner").source_revision for vid in [tracked, *plain]]

    references = [frame(v).raise_for_status().headers["x-slice-frame-id"] for v in plain]
    assert frame(tracked).status_code == 200 and revisions() == [0, 0, 0, 0]
    last = altered(files[-1], tmp_path)
    revision = pet["registrationRevision"]
    for sequence in (3, 4):
        reply = upload([*files[-3:-1], last], prefix="copy/", sequence=sequence, revision=revision)
        revision = reply["registrationRevision"]
        assert revisions() == [1, 0, 0, 0]
        assert frame(tracked).status_code == 422
        assert [frame(v).raise_for_status().headers["x-slice-frame-id"] for v in plain] == references
    client.close()
