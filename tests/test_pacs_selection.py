"""Selected PACS study ownership must survive search, preview and retrieval."""
from io import BytesIO
from itertools import permutations
import time

import httpx
import pydicom
import pytest
from fastapi.testclient import TestClient
from pydicom.dataset import Dataset

from app.api.routes import pacs
from app.main import fastapi_app
from app.schemas.dicom import LoadFolderRequest
from app.schemas.pacs import PacsPatientSelection
from app.services.pacs_dicomweb_service import PacsDicomwebService
from app.services.pacs_dimse_job_service import PacsDimseDownloadJobService
from app.services.pacs_selection import PacsSelection, PacsSelectionError
from app.services.pacs_wado_job_service import PacsWadoDownloadJobService
from app.services.series_registry import series_registry
from tests.test_pacs_dicomweb import _dicom_instance_bytes

PROFILE = {"id": "local", "name": "local", "baseUrl": "http://127.0.0.1", "host": "127.0.0.1"}
STUDY = "1.2.3"
SERIES = "4.5.6"
SELECTED = {
    "patientId": "SYNTH-P",
    "patientName": "SYNTH^One",
    "patientIdIssuer": "issuer-A",
    "patientIdScope": {"UniversalEntityID": ["ISO", "1.2.93"]},
}


def _row(*, study=STUDY, series=SERIES, sop=None, patient=None, issuer=None, authority=None, name=None):
    ds = Dataset()
    for key, value in (("StudyInstanceUID", study), ("SeriesInstanceUID", series),
                       ("SOPInstanceUID", sop), ("PatientID", patient),
                       ("IssuerOfPatientID", issuer), ("PatientName", name)):
        if value is not None:
            setattr(ds, key, value)
    if authority:
        item = Dataset()
        item.UniversalEntityID = authority
        item.UniversalEntityIDType = "ISO"
        ds.IssuerOfPatientIDQualifiersSequence = [item]
    return ds


def _endpoint(protocol, action, **kwargs):
    url = f"/api/v1/pacs/{protocol}/{action}"
    body = {"profile": PROFILE, **kwargs}
    return TestClient(fastapi_app).post(url, json=body)


def _queries(monkeypatch, rows):
    def fetch(_):
        return httpx.Response(200, json=[row.to_json_dict() for row in rows])
    monkeypatch.setattr(pacs, "pacs_dicomweb_service", PacsDicomwebService(httpx.MockTransport(fetch)))
    monkeypatch.setattr(pacs.pacs_dimse_service, "_send_c_find", lambda *a, **kw: rows)


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
def test_selection_retains_the_study_issuer_across_missing_series_fields(monkeypatch, protocol):
    rows = [_row(patient="SYNTH-P", issuer="issuer-A", authority="1.2.93", name="SYNTH^One")]
    _queries(monkeypatch, rows)
    reply = _endpoint(protocol, "studies")
    assert reply.status_code == 200
    study = reply.json()["items"][0]
    assert {key: study.get(key) for key in SELECTED} == SELECTED
    rows[:] = [_row(), _row(series="4.5.7", patient="SYNTH-P")]
    reply = _endpoint(protocol, "series", studyInstanceUid=STUDY, **SELECTED)
    assert reply.status_code == 200
    assert [{key: row.get(key) for key in SELECTED} for row in reply.json()["items"]] == [SELECTED] * 2


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
@pytest.mark.parametrize("conflict", [
    {"study": "1.2.99"}, {"patient": "SYNTH-X"}, {"issuer": "issuer-B"}, {"authority": "1.2.94"},
    {"name": "SYNTH^Different"},
])
def test_series_query_rejects_conflicts_in_later_rows(monkeypatch, protocol, conflict):
    _queries(monkeypatch, [_row(), _row(series="4.5.7", **conflict)])
    reply = _endpoint(protocol, "series", studyInstanceUid=STUDY, **SELECTED)
    assert reply.status_code == 502
    assert "SYNTH" not in reply.text and "issuer-" not in reply.text


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
def test_unmarked_first_row_cannot_hide_an_issuer_conflict_in_the_study(monkeypatch, protocol):
    _queries(monkeypatch, [_row(), _row(issuer="issuer-A"), _row(issuer="issuer-B")])
    assert _endpoint(protocol, "studies").status_code == 502


def test_preview_checks_the_requested_instances_before_returning_a_thumbnail(monkeypatch):
    _queries(monkeypatch, [_row(sop="1.2.840.1"), _row(sop="1.2.840.2", issuer="issuer-B")])
    reply = _endpoint("dicomweb", "seriesPreview", studyInstanceUid=STUDY, seriesInstanceUid=SERIES, **SELECTED)
    assert reply.status_code == 502
    assert "thumbnailSrc" not in reply.text and "issuer-B" not in reply.text


def _instance(sop, **owner):
    ds = pydicom.dcmread(BytesIO(_dicom_instance_bytes(request_ids=True)))
    ds.update(_row(sop=sop, **owner))
    ds.file_meta.MediaStorageSOPInstanceUID = sop
    buf = BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
@pytest.mark.parametrize("selection,first,last,success", [
    (SELECTED, {}, {"patient": "SYNTH-X"}, False),
    (SELECTED, {}, {"issuer": "issuer-B"}, False),
    (SELECTED, {}, {"authority": "1.2.94"}, False),
    (SELECTED, {}, {"name": "SYNTH^Other"}, False),
    ({}, {"authority": "1.2.93"}, {"authority": "1.2.94"}, False),
    (SELECTED, {"patient": "SYNTH-P"}, {"patient": "SYNTH-P", "name": "SYNTH^Alias"}, True),
    ({"patientId": "UNKNOWN", "patientName": "SYNTH^One"}, {"patient": "UNKNOWN", "name": "SYNTH^One"},
     {"patient": "UNKNOWN", "name": "SYNTH^Other"}, False),
    ({"patientId": "000", "patientName": "SYNTH^One"}, {"patient": "000", "name": "SYNTH^One"},
     {"patient": "000", "name": "Alias=SYNTH^One"}, True),
    ({"patientName": "SYNTH^One"}, {"patient": "SYNTH-P", "name": "SYNTH^One"},
     {"patient": "SYNTH-P", "name": "SYNTH^Other"}, False),
    ({"patientName": "SYNTH^One"}, {"patient": "SYNTH-P", "name": "SYNTH^One"},
     {"patient": "SYNTH-P", "name": "SYNTH^Alias=SYNTH^One"}, True),
    (SELECTED, {"patient": "SYNTH-P"}, {"patient": "SYNTH-P", "name": ["SYNTH^One", "SYNTH^Other"]}, False),
    ({}, {}, {}, True),
])
def test_retrieval_rejects_complete_mismatched_batches_without_registering_or_publishing_files(
    monkeypatch, tmp_path, protocol, selection, first, last, success,
):
    instances = {f"1.2.840.{i}": _instance(f"1.2.840.{i}", **values)
                 for i, values in enumerate((first, {}, last), 1)}
    if protocol == "dicomweb":
        def fetch(request):
            if request.url.path.endswith("/instances"):
                return httpx.Response(200, json=[_row(sop=s).to_json_dict() for s in instances])
            return httpx.Response(200, headers={"content-type": "application/dicom"},
                                  content=instances[request.url.path.rsplit("/", 1)[-1]])

        service = PacsWadoDownloadJobService(
            dicomweb_service=PacsDicomwebService(httpx.MockTransport(fetch)), cache_root=tmp_path)
        monkeypatch.setattr(pacs, "pacs_wado_download_job_service", service)
    else:
        class DimsePeer:
            def retrieve_series(self, profile, *, output_dir, **kwargs):
                output_dir.mkdir()
                for sop, content in instances.items():
                    (output_dir / f"{sop}.dcm").write_bytes(content)
                return len(instances)

        service = PacsDimseDownloadJobService(dimse_service=DimsePeer(), cache_root=tmp_path)
        monkeypatch.setattr(pacs, "pacs_dimse_download_job_service", service)

    workspace = "selected-patient"
    headers = {"X-DicomVision-Workspace-Id": workspace}
    try:
        client = TestClient(fastapi_app)
        response = client.post(f"/api/v1/pacs/{protocol}/downloadSeries/jobs", headers=headers, json={
            "profile": PROFILE, "studyInstanceUid": STUDY, "seriesInstanceUid": SERIES, **selection,
        })
        assert response.status_code == 200
        job_id = response.json()["jobId"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job = service.get_status(job_id, workspace_id=workspace)
            if job.status in {"failed", "succeeded"}:
                break
            time.sleep(.01)
        reply = client.get(f"/api/v1/pacs/{protocol}/downloadSeries/jobs/{job_id}", headers=headers)
        assert reply.status_code == 200
        summary = reply.json()
        assert (summary.get("studyInstanceUid"), summary.get("seriesInstanceUid")) == (
            (STUDY, SERIES) if success else (None, None)
        )
        assert summary.get("registrationRevision") is None
        if success:
            assert job.status == "succeeded", job.error
            assert sum(s.instance_count for s in job.series_list) == 3
        else:
            assert job.status == "failed"
            assert not series_registry.list_all(workspace)
            assert not (tmp_path / job_id).exists()
            assert job.folder_path is None and not job.series_list
            assert job.error and all(value not in job.error for value in ("SYNTH", "issuer-", str(tmp_path)))
    finally:
        service.shutdown()
        series_registry.clear(workspace)


@pytest.mark.parametrize("issue", ["duplicate", "foreign-study", "foreign-series", "missing-sop", "multi-sop"])
def test_incomplete_or_ambiguous_qido_instance_list_never_produces_a_preview(monkeypatch, issue):
    row = _row(sop="1.2.840.1")
    other = _row(sop="1.2.840.2")
    if issue == "duplicate":
        other.SOPInstanceUID = row.SOPInstanceUID
    elif issue == "foreign-study":
        other.StudyInstanceUID = "1.2.9"
    elif issue == "foreign-series":
        other.SeriesInstanceUID = "4.5.9"
    elif issue == "missing-sop":
        del other.SOPInstanceUID
    elif issue == "multi-sop":
        other.SOPInstanceUID = ["1.2.840.2", "1.2.840.3"]
    _queries(monkeypatch, [row, other])
    response = _endpoint("dicomweb", "seriesPreview", studyInstanceUid=STUDY,
                         seriesInstanceUid=SERIES, thumbnail=False)
    assert response.status_code == 502


@pytest.mark.parametrize("mismatch", ["download", "metadata", "metadata-sop", "ok"])
def test_bound_preview_renders_only_the_checked_dicom_instance(monkeypatch, mismatch):
    def fetch(request):
        path = request.url.path
        if path.endswith("/instances"):
            return httpx.Response(200, json=[_row(sop="1.2.840.1").to_json_dict()])
        if path.endswith("/metadata"):
            row = _row(sop="1.2.840.9" if mismatch == "metadata-sop" else "1.2.840.1",
                       authority="1.2.96" if mismatch == "metadata" else None)
            return httpx.Response(200, json=[row.to_json_dict()])
        assert path.endswith("/instances/1.2.840.1")
        instance = _instance("1.2.840.1", patient="SYNTH-X" if mismatch == "download" else "SYNTH-P")
        return httpx.Response(200, headers={"content-type": "application/dicom"}, content=instance)

    monkeypatch.setattr(pacs, "pacs_dicomweb_service", PacsDicomwebService(httpx.MockTransport(fetch)))
    reply = _endpoint("dicomweb", "seriesPreview", studyInstanceUid=STUDY, seriesInstanceUid=SERIES, **SELECTED)
    if mismatch == "ok":
        assert reply.status_code == 200 and reply.json()["thumbnailSrc"].startswith("data:image/png;base64,")
    else:
        assert reply.status_code == 502 and "thumbnailSrc" not in reply.text


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
def test_missing_id_between_different_names_cannot_rebind_the_selected_patient(monkeypatch, protocol):
    entries = [_row(patient="SYNTH-P"), _row(series="4.5.7", patient="SYNTH-P", name="SYNTH^Different")]
    _queries(monkeypatch, entries)
    response = _endpoint(protocol, "series", studyInstanceUid=STUDY, patientName="SYNTH^One")
    assert response.status_code == 502


@pytest.mark.parametrize("names", [
    *permutations(("Alpha=Beta", "Alpha", "Beta")),
    *permutations(("Alpha=Beta", "Alpha=Gamma", "Beta=Gamma")),
])
def test_pacs_aliases_need_a_common_form_when_id_is_missing(names):
    patient = PacsSelection()
    with pytest.raises(PacsSelectionError):
        for name in names:
            patient.add(PacsPatientSelection(patientName=name))
    known = PacsSelection()
    for name in names:
        known.add(PacsPatientSelection(patientId="SYNTH-P", patientName=name))
    assert known.identity.patient_id == "SYNTH-P"


def test_pacs_keeps_the_common_representation_independent_of_spelling():
    patient = PacsSelection()
    for name in ("Alpha=Beta", "BETA", "Gamma=beta"):
        patient.add(PacsPatientSelection(patientName=name))
    assert patient.identity.patient_name == "Beta"


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
@pytest.mark.parametrize("pid", ["UNKNOWN", "000", "n/A", "匿名", "Anônimo"])
def test_placeholder_requires_a_common_name_across_query_and_follow_up(monkeypatch, protocol, pid):
    rows = [_row(patient=pid, name="Shown=Alternate"), _row(series="4.5.9", patient=pid, name="Alternate")]
    _queries(monkeypatch, rows)
    response = _endpoint(protocol, "series", studyInstanceUid=STUDY, patientId=pid)
    assert response.status_code == 200
    assert {row["patientName"] for row in response.json()["items"]} == {"Alternate"}
    assert {row["patientId"] for row in response.json()["items"]} == {pid}
    assert "Shown" not in response.text
    rows.append(_row(series="4.5.8", patient=pid, name="Shown"))
    assert _endpoint(protocol, "series", studyInstanceUid=STUDY, patientId=pid).status_code == 502
    assert _endpoint(protocol, "studies").status_code == 502


@pytest.mark.parametrize("pid, accepted", [
    ("Anonymous", False), ("000", False), ("未提供", False), ("00014", True), ("ANON-003", True),
])
def test_placeholder_recheck_covers_instance_rows_and_registered_late_names(tmp_path, pid, accepted):
    rows = [_row(patient=pid, name=name, sop=f"1.2.840.{i}") for i, name in enumerate(("One", "Other"), 1)]
    for row in rows:
        ds = pydicom.dcmread(BytesIO(_instance(row.SOPInstanceUID, name=row.PatientName)))
        ds.SpecificCharacterSet = "ISO_IR 192"
        ds.PatientID = pid
        ds.save_as(tmp_path / f"{row.SOPInstanceUID}.dcm", enforce_file_format=True)
    workspace = "pacs-name-check"
    try:
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), workspace_id=workspace)
        assert len(loaded.series_list) == 1
        records = series_registry.list_all(workspace)

        def check_list():
            PacsSelection().check_instances([row.to_json_dict() for row in rows], STUDY, SERIES)

        def check_files():
            PacsSelection().check_batch(records, STUDY, SERIES, len(rows))

        if accepted:
            check_list()
            check_files()
        else:
            with pytest.raises(PacsSelectionError):
                check_list()
            with pytest.raises(PacsSelectionError):
                check_files()
    finally:
        series_registry.clear(workspace)


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
def test_a_partial_name_match_cannot_bridge_series_or_a_later_request(monkeypatch, protocol):
    rows = [_row(name="Alpha")]
    _queries(monkeypatch, rows)
    result = _endpoint(protocol, "series", studyInstanceUid=STUDY, patientName="Alpha=Beta")
    assert result.status_code == 200
    selected = result.json()["items"][0]["patientName"]
    assert selected == "Alpha"
    rows.append(_row(series="4.5.7", name="Beta"))
    assert _endpoint(protocol, "series", studyInstanceUid=STUDY, patientName="Alpha=Beta").status_code == 502
    rows.pop(0)
    assert _endpoint(protocol, "series", studyInstanceUid=STUDY, patientName=selected).status_code == 502


@pytest.mark.parametrize("protocol, key", [("dicomweb", "00100010"), ("dimse", "PatientName")])
def test_query_compares_all_pn_groups_without_publishing_hidden_names(monkeypatch, caplog, protocol, key):
    rows = [_row(name="Public^One=Internal^Form=Other^Reading")]
    _queries(monkeypatch, rows)
    reply = _endpoint(protocol, "studies")
    assert reply.status_code == 200
    study = reply.json()["items"][0]
    assert study["patientName"] == "Public^One"
    assert key not in study["raw"]
    assert "StudyInstanceUID" in study["raw"] or "0020000D" in study["raw"]
    # A different representation comes first, but the selected name is still present.
    rows[:] = [_row(name="Internal^Form=Other^Reading=PUBLIC^one")]
    series = _endpoint(protocol, "series", studyInstanceUid=STUDY, patientName=study["patientName"])
    assert series.status_code == 200
    item = series.json()["items"][0]
    assert item["patientName"] == "Public^One" and key not in item["raw"]
    # The next request cannot switch to the other representation of a previous row.
    rows[:] = [_row(name="Internal^Form")]
    rejected = _endpoint(protocol, "series", studyInstanceUid=STUDY, patientName=item["patientName"])
    assert rejected.status_code == 502
    for text in (reply.text, series.text, rejected.text, caplog.text):
        assert "Internal" not in text and "Other^Reading" not in text and "patientNameForms" not in text


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
def test_missing_id_requires_a_publicly_selectable_common_name(monkeypatch, protocol):
    rows = [_row(name="First=Hidden"), _row(series="4.5.7", name="Second=Hidden")]
    _queries(monkeypatch, rows)
    rejected = _endpoint(protocol, "studies")
    assert rejected.status_code == 502 and "Hidden" not in rejected.text
    for row in rows:
        row.PatientID = "SYNTH-P"
    accepted = _endpoint(protocol, "studies")
    assert accepted.status_code == 200 and "Hidden" not in accepted.text
    assert {s["patientName"] for s in accepted.json()["items"]} == {"First"}


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
def test_pacs_query_rejects_multiple_patient_names_even_with_an_id(monkeypatch, protocol):
    _queries(monkeypatch, [_row(patient="SYNTH-P", name=["First", "Second"])])
    reply = _endpoint(protocol, "studies")
    assert reply.status_code == 502
    assert "First" not in reply.text and "Second" not in reply.text


def test_instance_query_compares_undisplayed_pn_forms_to_selection():
    selection = PacsSelection(PacsPatientSelection(patientName="Selected^Name"))
    rows = [_row(sop=f"1.2.840.{i}", name=name).to_json_dict()
            for i, name in enumerate(["Alias=Selected^Name", "Alternative=Alias=SELECTED^Name"], 1)]
    assert selection.check_instances(rows, STUDY, SERIES) == ["1.2.840.1", "1.2.840.2"]
    with pytest.raises(PacsSelectionError):
        selection.check_json(_row(name="Alias").to_json_dict(), STUDY, SERIES)


@pytest.mark.parametrize("protocol, key", [("dicomweb", "00100010"), ("dimse", "PatientName")])
def test_single_patient_name_keeps_unmodified_raw_value(monkeypatch, protocol, key):
    source = _row(name="Public^Only")
    _queries(monkeypatch, [source])
    row = _endpoint(protocol, "studies").json()["items"][0]
    assert row["patientName"] == "Public^Only"
    expected = source.to_json_dict()[key] if protocol == "dicomweb" else "Public^Only"
    assert row["raw"][key] == expected


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
@pytest.mark.parametrize("names", [
    ("Name^A=Selected", "Name^B=Selected", "SELECTED"),
    ("SELECTED", "Name^B=Selected", "Name^A=Selected"),
])
def test_a_publicly_named_common_form_may_appear_last(monkeypatch, protocol, names):
    rows = [_row(series=f"4.5.{i}", name=name) for i, name in enumerate(names, 1)]
    _queries(monkeypatch, rows)
    reply = _endpoint(protocol, "series", studyInstanceUid=STUDY)
    assert reply.status_code == 200
    assert {item["patientName"] for item in reply.json()["items"]} == {"SELECTED"}
    assert "Name^A" not in reply.text and "Name^B" not in reply.text


@pytest.mark.parametrize("scope", [{"UniversalEntityID": ["ISO"]}, {"UnknownTag": ["x"]},
                                   {"TypeOfPatientID": ["TEXT", "RFID"]}])
def test_invalid_selected_issuer_is_not_treated_as_absent(monkeypatch, scope):
    _queries(monkeypatch, [_row(patient="SYNTH-P")])
    reply = _endpoint("dicomweb", "series", studyInstanceUid=STUDY, patientIdScope=scope)
    assert reply.status_code in (422, 502)


@pytest.mark.parametrize("tag", ["0020000D", "0020000E", "00100020", "00100021"])
def test_multi_value_qido_identifiers_cannot_be_collapsed_to_the_first_value(monkeypatch, tag):
    record = _row(patient="SYNTH-P", issuer="issuer-A").to_json_dict()
    record[tag]["Value"].append("1.2.32")
    service = PacsDicomwebService(httpx.MockTransport(lambda _: httpx.Response(200, json=[record])))
    monkeypatch.setattr(pacs, "pacs_dicomweb_service", service)
    reply = _endpoint("dicomweb", "series", studyInstanceUid=STUDY, **SELECTED)
    assert reply.status_code == 502


def _single_download_service(monkeypatch, tmp_path, protocol, instance):
    ds = pydicom.dcmread(BytesIO(instance), stop_before_pixels=True)

    def fetch(request):
        if request.url.path.endswith("/instances"):
            return httpx.Response(200, json=[_row(
                study=ds.StudyInstanceUID, series=ds.SeriesInstanceUID, sop=ds.SOPInstanceUID,
            ).to_json_dict()])
        return httpx.Response(200, headers={"content-type": "application/dicom"}, content=instance)

    class DimsePeer:
        def retrieve_series(self, profile, *, output_dir, **kwargs):
            output_dir.mkdir()
            (output_dir / "item.dcm").write_bytes(instance)
            return 1

    if protocol == "dicomweb":
        service = PacsWadoDownloadJobService(
            dicomweb_service=PacsDicomwebService(httpx.MockTransport(fetch)), cache_root=tmp_path)
        monkeypatch.setattr(pacs, "pacs_wado_download_job_service", service)
    else:
        service = PacsDimseDownloadJobService(dimse_service=DimsePeer(), cache_root=tmp_path)
        monkeypatch.setattr(pacs, "pacs_dimse_download_job_service", service)
    return service


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
def test_download_publication_obeys_the_workspace_registration_cursor(monkeypatch, tmp_path, protocol):
    service = _single_download_service(monkeypatch, tmp_path, protocol, _instance("1.2.840.1"))
    workspace = "pacs-registration"
    endpoint = f"/api/v1/pacs/{protocol}/downloadSeries/jobs"
    client = TestClient(fastapi_app)
    headers = {"X-DicomVision-Workspace-Id": workspace}
    payload = {"profile": PROFILE, "studyInstanceUid": STUDY, "seriesInstanceUid": SERIES}

    def create(cursor):
        return client.post(endpoint, json=payload, headers={**headers, "X-DicomVision-Registration": cursor})

    def run(cursor):
        start = create(cursor)
        assert start.status_code == 200
        job_id = start.json()["jobId"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            result = client.get(f"{endpoint}/{job_id}", headers=headers)
            assert result.status_code == 200
            status = result.json()
            if status["status"] in {"failed", "succeeded"}:
                return status
            time.sleep(.01)
        pytest.fail("PACS download did not finish")

    try:
        assert create("bad-cursor").status_code == 400
        assert not service._jobs
        current = run("viewer:2:0")
        assert current["status"] == "succeeded"
        assert current["registrationRevision"].endswith(".1")
        assert current.get("registrationRecovery") is None
        assert current["seriesId"] == current["seriesList"][0]["seriesId"]
        stale = run("viewer:1:0")
        assert stale["status"] == "failed"
        assert stale.get("registrationRevision") is None and not stale["seriesList"]
        assert stale.get("studyInstanceUid") is None and stale.get("seriesInstanceUid") is None
        assert not (tmp_path / stale["jobId"]).exists()
        assert (tmp_path / current["jobId"]).is_dir()
        # The first response was lost. Recover without advancing the stale cursor.
        recovered = run("viewer:3:0")
        assert recovered["registrationRevision"].endswith(".2")
        assert recovered["registrationRecovery"]["activeSeriesIds"] == [current["seriesId"]]
        accepted = run("viewer:4:" + recovered["registrationRevision"])
        assert accepted["registrationRevision"].endswith(".3")
        assert accepted.get("registrationRecovery") is None
    finally:
        service.shutdown()
        series_registry.clear(workspace)


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
@pytest.mark.parametrize("committed", [False, True])
def test_cancel_at_publication_never_leaves_a_registered_series_without_files(
    monkeypatch, tmp_path, protocol, committed,
):
    workspace = "cancel-at-commit"
    service = _single_download_service(monkeypatch, tmp_path, protocol, _instance("1.2.840.1"))
    step = "_publish_folder" if committed else "_collect_grouped_series"
    # Patching the singleton leaves a bound method in its instance dictionary
    # after teardown, hiding later class-level publication probes.
    original = getattr(type(series_registry), step)
    cancellation = []

    def cancel_after_step(registry, *args, **kwargs):
        result = original(registry, *args, **kwargs)
        if registry is not series_registry:
            return result
        job_id, = service._jobs
        cancellation.append(service.cancel_job(job_id, workspace_id=workspace).status)
        return result

    monkeypatch.setattr(type(series_registry), step, cancel_after_step)
    try:
        endpoint = f"/api/v1/pacs/{protocol}/downloadSeries/jobs"
        response = TestClient(fastapi_app).post(endpoint, headers={"X-DicomVision-Workspace-Id": workspace},
            json={"profile": PROFILE, "studyInstanceUid": STUDY, "seriesInstanceUid": SERIES})
        job_id = response.json()["jobId"]
        service._executor.shutdown(wait=True)
        job = service.get_status(job_id, workspace_id=workspace)
        if committed:
            record, = series_registry.list_all(workspace)
            assert record.instances[0].path.is_file()
            assert cancellation == ["running"]
            assert job.status == "succeeded"
        else:
            assert cancellation == ["cancelled"]
            assert job.status == "cancelled"
            assert not (tmp_path / job_id).exists()
            assert not series_registry.list_all(workspace)
    finally:
        service.shutdown()
        series_registry.clear(workspace)


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
def test_downloaded_gsps_confirms_the_selected_document_while_reporting_its_image(
    monkeypatch, tmp_path, protocol,
):
    from tests.test_gsps_import import _create_gsps, _create_test_dicom

    workspace = "pacs-gsps"
    source = _create_test_dicom(tmp_path / "image.dcm")
    source.PixelData = bytes(source.Rows * source.Columns * 2)
    source.save_as(tmp_path / "image.dcm", enforce_file_format=True)
    _create_gsps(tmp_path / "gsps.dcm", source)
    document = pydicom.dcmread(tmp_path / "gsps.dcm")
    service = _single_download_service(monkeypatch, tmp_path / "cache", protocol, (tmp_path / "gsps.dcm").read_bytes())
    try:
        registered = series_registry.load_folder(
            LoadFolderRequest(folderPath=str(tmp_path / "image.dcm")), workspace_id=workspace,
        )
        endpoint = f"/api/v1/pacs/{protocol}/downloadSeries/jobs"
        payload = {"profile": PROFILE, "studyInstanceUid": document.StudyInstanceUID,
                   "seriesInstanceUid": document.SeriesInstanceUID, "patientId": source.PatientID}
        headers = {"X-DicomVision-Workspace-Id": workspace}
        client = TestClient(fastapi_app)
        job_id = client.post(endpoint, headers=headers, json=payload).json()["jobId"]
        service._executor.shutdown(wait=True)
        job = client.get(f"{endpoint}/{job_id}", headers=headers).json()
        assert job["status"] == "succeeded", job.get("error")
        assert job["studyInstanceUid"] == document.StudyInstanceUID
        assert job["seriesInstanceUid"] == document.SeriesInstanceUID != source.SeriesInstanceUID
        assert job["seriesId"] == registered.series_id
        target, = job["seriesList"]
        assert target["seriesInstanceUid"] == source.SeriesInstanceUID
        assert target["seriesId"] == registered.series_id
    finally:
        service.shutdown()
        series_registry.clear(workspace)


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
def test_expired_job_keeps_cache_until_the_last_workspace_reader_releases_it(monkeypatch, tmp_path, protocol):
    import gc
    import os

    workspace = "pacs-cache"
    service = _single_download_service(monkeypatch, tmp_path, protocol, _instance("1.2.840.1"))
    try:
        endpoint = f"/api/v1/pacs/{protocol}/downloadSeries/jobs"
        response = TestClient(fastapi_app).post(endpoint, headers={"X-DicomVision-Workspace-Id": workspace},
            json={"profile": PROFILE, "studyInstanceUid": STUDY, "seriesInstanceUid": SERIES})
        job_id = response.json()["jobId"]
        service._executor.shutdown(wait=True)
        assert service.get_status(job_id, workspace_id=workspace).status == "succeeded"
        reader, = series_registry.list_all(workspace)
        path = reader.instances[0].path
        assert path.read_bytes()
        # A second server process sharing the spool has no in-memory job entry.
        os.utime(path.parent, (1, 1))
        peer = type(service)(cache_root=tmp_path, cache_max_age_seconds=60)
        try:
            peer.cleanup_cache()
            assert path.is_file()
            series_registry.clear(workspace)
            peer.cleanup_cache()
            assert path.is_file()
            del reader
            gc.collect()
            peer.cleanup_cache()
            assert not path.parent.exists()
        finally:
            peer.shutdown()
    finally:
        service.shutdown()
        series_registry.clear(workspace)
