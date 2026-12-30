"""Use two independent callers in one workspace, never a simulated version string."""
from io import BytesIO
from threading import Event
import time
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient

from app.main import fastapi_app
from app.services.dicom_deidentify_job_service import dicom_deidentify_job_service
from app.services.dicom_tag_job_service import dicom_tag_job_service
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series

_BASE = "/api/v1/dicom/"
_HEADER = "X-DicomVision-Data-Version"
_EDIT = {"tagPath": ["00081030"], "value": "edited"}
_COPY = {"fieldKeys": ["patientIdentity"]}


@pytest.fixture
def source(tmp_path):
    workspace = str(uuid4())
    headers = {"X-DicomVision-Workspace-Id": workspace}
    first, other = (TestClient(fastapi_app, headers=headers) for _ in range(2))
    folder = tmp_path / "synthetic-sensitive-path"
    values = np.broadcast_to(np.array([101, 212, 323], dtype=np.int16)[:, None, None], (3, 16, 20)).copy()
    paths = write_ct_series(folder, values, spacing_zyx_mm=(2., 1., 1.)).paths
    for path in paths:
        ds = pydicom.dcmread(path)
        ds.StudyDescription = "original"
        ds.save_as(path, enforce_file_format=True)

    def scan(change=None):
        if change:
            ds = pydicom.dcmread(paths[1])
            if change == "metadata":
                ds.StudyDescription = "different"
            elif change == "insert":
                ds.ImagePositionPatient[2] = -2.
                ds.SOPInstanceUID = pydicom.uid.generate_uid()
                ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
                ds.InstanceNumber = 0
            else:
                ds.PixelData = np.full((16, 20), 884, dtype="<i2").tobytes()
            ds.save_as(folder / "zero.dcm" if change == "insert" else paths[1], enforce_file_format=True)
        reply = other.post(_BASE + "loadFolder", json={"folderPath": str(folder)})
        assert reply.status_code == 200
        return reply.json()["seriesList"][0]

    row = scan()
    series = series_registry.get(row["seriesId"], workspace)
    version = viewer_service._build_series_volume_cache_key(series)
    try:
        yield first, row, version, scan, paths
    finally:
        dicom_tag_job_service.clear()
        dicom_deidentify_job_service.clear()
        series_registry.clear()


def _done(client, created):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get(created["statusUrl"]).json()
        if status["status"] in {"failed", "succeeded"}:
            return status
        time.sleep(.01)
    pytest.fail("DICOM job did not finish")


@pytest.mark.parametrize("change", ["metadata", "pixels", "insert"])
def test_same_id_new_registration_cannot_supply_stale_tags_or_copies(source, change):
    client, row, version, scan, paths = source
    latest = scan(change)
    assert latest["seriesId"] == row["seriesId"]
    snapshot = [p.read_bytes() for p in paths]
    for route, extra in [
        ("tags", {"index": 1}),
        ("modifyTag", {**_EDIT, "index": 1}),
        ("modifyTag", {**_EDIT, "scope": "series"}),
        ("modifyTag/jobs", _EDIT),
        ("deidentify", _COPY),
        ("deidentify/jobs", _COPY),
    ]:
        response = client.post(_BASE + route, json={
            "seriesId": row["seriesId"], "expectedDataVersion": version, **extra,
        })
        assert response.status_code == 409, route
        for secret in (version, row["seriesId"], str(paths[0].parent)):
            assert secret not in response.text
        assert _HEADER not in response.headers
    assert not dicom_tag_job_service._jobs and not dicom_deidentify_job_service._jobs
    assert [p.read_bytes() for p in paths] == snapshot
    assert latest["dataVersion"] != version


@pytest.mark.parametrize("route,extra", [("modifyTag", _EDIT), ("deidentify", _COPY)])
@pytest.mark.parametrize("explicit", [False, True])
def test_job_binds_at_submission_before_worker_can_start(source, route, extra, explicit):
    client, row, version, scan, _ = source
    service = dicom_tag_job_service if route == "modifyTag" else dicom_deidentify_job_service
    release = Event()
    service._executor.submit(release.wait, 5)
    try:
        request = {"seriesId": row["seriesId"], **extra}
        if explicit:
            request["expectedDataVersion"] = version
        response = client.post(_BASE + route + "/jobs", json=request)
        assert response.status_code == 202
        created = response.json()
        assert scan("pixels")["seriesId"] == row["seriesId"]
    finally:
        release.set()
    status = _done(client, created)
    assert status["status"] == "failed"
    assert created["dataVersion"] == status["dataVersion"] == version
    assert not status["artifactUrl"] and "synthetic-sensitive-path" not in status["error"]
    assert not list(service._temp_root.glob(created["jobId"] + ".*"))
    assert client.get(_BASE + route + "/jobs/" + created["jobId"] + "/artifact").status_code == 409


@pytest.mark.parametrize("route,extra", [
    ("modifyTag", _EDIT), ("modifyTag", {**_EDIT, "scope": "series"}), ("deidentify", _COPY),
])
@pytest.mark.parametrize("queued", [False, True])
def test_version_round_trip_in_scope_and_download(source, route, extra, queued):
    client, row, version, scan, paths = source
    assert row["dataVersion"] == scan()["dataVersion"] == version
    request = {"seriesId": row["seriesId"], "expectedDataVersion": version}
    tags = client.post(_BASE + "tags", json={**request, "index": 1}).json()
    assert tags["dataVersion"] == version
    assert tags["sopInstanceUid"] == pydicom.dcmread(paths[1]).SOPInstanceUID
    request.update(extra)
    if route == "modifyTag":
        request["index"] = 1
    if queued:
        created = client.post(_BASE + route + "/jobs", json=request).json()
        status = _done(client, created)
        assert status["status"] == "succeeded"
        assert created["dataVersion"] == status["dataVersion"] == version
        response = client.get(status["artifactUrl"])
    else:
        response = client.post(_BASE + route, json=request)
    assert response.status_code == 200 and response.headers[_HEADER] == version
    if route == "modifyTag" and "scope" not in extra:
        ds = pydicom.dcmread(BytesIO(response.content))
        assert ds.StudyDescription == "edited" and ds.pixel_array[0, 0] == 212
    else:
        with ZipFile(BytesIO(response.content)) as archive:
            assert sorted(int(pydicom.dcmread(BytesIO(archive.read(n))).pixel_array[0, 0])
                          for n in archive.namelist()) == [101, 212, 323]
    assert pydicom.dcmread(paths[1]).StudyDescription == "original"


@pytest.mark.parametrize("index,legacy", [(-1, 0), (3, 2)])
def test_strict_index_rejects_out_of_range_without_changing_legacy_clamp(source, index, legacy):
    client, row, version, _, _ = source
    payload = {"seriesId": row["seriesId"], "index": index}
    assert client.post(_BASE + "tags", json=payload).json()["index"] == legacy
    for route, extra in [("tags", {}), ("modifyTag", _EDIT), ("modifyTag/jobs", _EDIT)]:
        response = client.post(_BASE + route, json={**payload, **extra, "expectedDataVersion": version})
        assert response.status_code == 422


@pytest.mark.parametrize("field", [None, "", "   ", ["synthetic-hidden-name"], "X" * 257])
def test_explicit_invalid_version_cannot_silently_fall_back_or_echo_request(source, field):
    client, row, _, _, _ = source
    for route, extra in [("tags", {}), ("modifyTag/jobs", _EDIT), ("deidentify/jobs", _COPY)]:
        response = client.post(_BASE + route, json={
            **extra, "seriesId": row["seriesId"], "expectedDataVersion": field,
        })
        assert response.status_code == 422
        assert "synthetic-hidden-name" not in response.text and row["seriesId"] not in response.text


@pytest.mark.parametrize("route,extra", [("tags", {}), ("modifyTag", _EDIT), ("deidentify", _COPY)])
def test_replaced_registration_during_read_cannot_publish(source, route, extra, monkeypatch):
    client, row, version, scan, paths = source
    original = pydicom.dcmread
    replaced = False

    def read(*args, **kwargs):
        nonlocal replaced
        ds = original(*args, **kwargs)
        if not replaced:
            replaced = True
            # Only a different instance changes. The selected file and digest still match.
            assert scan("pixels")["seriesId"] == row["seriesId"]
        return ds

    monkeypatch.setattr(pydicom, "dcmread", read)
    before = paths[0].read_bytes()
    response = client.post(_BASE + route, json={**extra, "seriesId": row["seriesId"],
                                                  "expectedDataVersion": version})
    assert replaced and response.status_code == 409
    assert paths[0].read_bytes() == before
    assert _HEADER not in response.headers


@pytest.mark.parametrize("route,extra", [("modifyTag", _EDIT), ("deidentify", _COPY)])
def test_replaced_while_storing_spool_is_not_published(source, route, extra, monkeypatch):
    client, row, version, scan, _ = source
    service = dicom_tag_job_service if route == "modifyTag" else dicom_deidentify_job_service
    original = service._store_artifact
    written = []

    def store(*args):
        artifact = original(*args)
        assert artifact.path.exists()
        written.append(artifact.path)
        assert scan("metadata")["seriesId"] == row["seriesId"]
        return artifact

    monkeypatch.setattr(service, "_store_artifact", store)
    created = client.post(_BASE + route + "/jobs", json={**extra, "seriesId": row["seriesId"],
                                                         "expectedDataVersion": version}).json()
    result = _done(client, created)
    assert result["status"] == "failed" and not result["artifactUrl"]
    assert len(written) == 1 and not written[0].exists()


def test_nested_phase_tags_bind_to_selected_member_not_whole_series(tmp_path):
    from tests.test_four_d_series import _create_test_dicom

    study_uid, series_uid = pydicom.uid.generate_uid(), pydicom.uid.generate_uid()
    for phase in (1, 2):
        for k in range(3):
            _create_test_dicom(
                tmp_path / f"IM{phase * 3 - k:04d}.dcm", study_uid=study_uid, series_uid=series_uid,
                series_description="Temporal 4D", instance_number=phase * 10 + k,
                slice_index=k, pixel_value=100 * phase, temporal_position_identifier=phase,
            )
    client = TestClient(fastapi_app)
    try:
        root = client.post(_BASE + "loadFolder", json={"folderPath": str(tmp_path)}).json()["seriesList"][0]
        phases = client.post(_BASE + "fourD/phases", json={"seriesId": root["seriesId"]}).json()["fourDPhases"]
        assert len(phases) == 2
        versions = {root["dataVersion"]}
        for phase, item in enumerate(phases, 1):
            member = series_registry.get(item["seriesId"])
            assert member.source_series_id == root["seriesId"]
            version = viewer_service._build_series_volume_cache_key(member)
            assert version not in versions
            versions.add(version)
            payload = {"seriesId": member.series_id, "index": 2, "expectedDataVersion": version}
            tags = client.post(_BASE + "tags", json=payload).json()
            assert (tags["dataVersion"], tags["index"], tags["total"]) == (version, 2, 3)
            edit = client.post(_BASE + "modifyTag", json={
                **payload, "tagPath": ["0008103E"], "value": "TEMPORAL",
            })
            assert edit.status_code == 200 and edit.headers[_HEADER] == version
            ds = pydicom.dcmread(BytesIO(edit.content))
            assert ds.SeriesDescription == "TEMPORAL"
            assert ds.SOPInstanceUID == tags["sopInstanceUid"]
            assert ds.pixel_array[0, 0] == phase * 100 + 2
            assert client.post(_BASE + "tags", json={**payload, "seriesId": root["seriesId"]}).status_code == 409
    finally:
        series_registry.clear()


def test_foreign_workspace_and_retired_ids_do_not_echo_source(source):
    client, row, version, _, paths = source
    payload = {"seriesId": row["seriesId"], "expectedDataVersion": version}
    owners = [TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": str(uuid4())}), client]
    for reader in owners:
        if reader is client:
            series_registry.clear()
        for route, extra in [("tags", {}), ("modifyTag/jobs", _EDIT), ("deidentify/jobs", _COPY)]:
            denied = reader.post(_BASE + route, json={**payload, **extra})
            assert denied.status_code == 409
            assert all(raw not in denied.text for raw in (row["seriesId"], version, str(paths[0].parent)))


def test_registered_list_version_does_not_reopen_files(source, monkeypatch):
    from app.services.series_references import registered_data_version

    _, row, version, _, paths = source
    series = series_registry.get(row["seriesId"])
    monkeypatch.setattr(type(paths[0]), "open", lambda *_a, **_kw: pytest.fail("Reopened a DICOM file"))
    assert registered_data_version(series) == version
    monkeypatch.setattr(series.instances[0], "content_digest", None)
    assert registered_data_version(series) is None


def _identity(row, *, index=1):
    return {"seriesId": row["seriesId"], "expectedDataVersion": row["dataVersion"], "index": index}


def test_slice_identity_verifies_order_without_transmitting_tags(source, monkeypatch):
    from app.services.dicom_tag_service import dicom_tag_service

    client, row, version, _, paths = source

    def no_tags(*args, **kwargs):
        pytest.fail("bookmark confirmation must not read a tag table")

    monkeypatch.setattr(dicom_tag_service, "get_series_tags", no_tags)
    for index in (2, 0, 1):
        response = client.post(_BASE + "slice-identity", json=_identity(row, index=index))
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == {
            "seriesId": row["seriesId"], "dataVersion": version, "index": index, "total": 3,
            "sopInstanceUid": pydicom.dcmread(paths[index], stop_before_pixels=True).SOPInstanceUID,
        }


@pytest.mark.parametrize("bad", [
    {"index": -1}, {"index": True}, {"index": 3}, {"index": None}, {"index": 1.5},
    {"expectedDataVersion": ""}, {"expectedDataVersion": None},
    {"expectedDataVersion": "PRIVATE-VALUE"}, {"name": "PRIVATE-VALUE"}, "index", "expectedDataVersion",
])
def test_slice_identity_never_guesses_an_index_or_exposes_hidden_fields(source, bad):
    client, row, version, _, _ = source
    request = _identity(row)
    if isinstance(bad, dict):
        request.update(bad)
    else:
        del request[bad]
    response = client.post(_BASE + "slice-identity", json=request)
    assert response.status_code == 422
    assert all(term not in response.text for term in ("PRIVATE-VALUE", row["seriesId"], version))


@pytest.mark.parametrize("change", ["insert", "metadata", "pixels", "offline", "workspace"])
def test_slice_identity_never_confirms_another_source(source, change):
    client, row, version, scan, paths = source
    if change == "offline":
        paths[2].unlink()
    elif change == "workspace":
        client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": str(uuid4())})
    else:
        fresh = scan(change)
        assert fresh["seriesId"] == row["seriesId"] and fresh["dataVersion"] != version
        assert client.post(_BASE + "slice-identity", json=_identity(fresh)).status_code == 200

    response = client.post(_BASE + "slice-identity", json=_identity(row))
    assert response.status_code == 409
    assert all(term not in response.text for term in ("synthetic-sensitive-path", row["seriesId"], version))


@pytest.mark.parametrize("condition", ["ambiguous", "metadata", "multiframe", "duplicate", "virtual"])
def test_slice_identity_requires_a_unique_single_image(source, condition):
    client, row, _, scan, paths = source
    if condition == "duplicate":
        original = pydicom.dcmread(paths[1])
        other = pydicom.dcmread(paths[2])
        other.SOPInstanceUID = original.SOPInstanceUID
        other.file_meta.MediaStorageSOPInstanceUID = original.SOPInstanceUID
        other.save_as(paths[2], enforce_file_format=True)
        row = scan()
    series = series_registry.get(row["seriesId"])
    selected = series.instances[1]
    if condition == "ambiguous":
        series.ambiguous_sop_instance_uids = {selected.sop_instance_uid}
    if condition == "metadata":
        selected.media_storage_sop_instance_uid = pydicom.uid.generate_uid()
    if condition == "multiframe":
        selected.number_of_frames = 2
    if condition == "virtual":
        series.is_virtual = True
    response = client.post(_BASE + "slice-identity", json=_identity(row))
    assert response.status_code == 409
    assert selected.sop_instance_uid not in response.text
