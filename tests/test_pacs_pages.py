"""Do not treat one short QIDO page or a partial C-GET as a complete series."""
import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.routes import pacs
from app.main import fastapi_app
from app.services.pacs_dicomweb_service import PacsDicomwebService
from app.services.pacs_wado_job_service import PacsWadoDownloadJobService
from app.services.series_registry import series_registry
from tests.test_pacs_selection import (
    PROFILE, SELECTED, SERIES, STUDY, _endpoint, _instance, _row, _single_download_service,
)


def test_study_query_requests_patient_id_qualifiers(monkeypatch):
    def fetch(request):
        extra = set(request.url.params.get_list("includefield"))
        requested = {"IssuerOfPatientID", "TypeOfPatientID", "IssuerOfPatientIDQualifiersSequence"}
        fields = {"issuer": "issuer-A", "authority": "1.2.93"} if requested <= extra else {}
        return httpx.Response(200, json=[_row(patient="SYNTH-P", **fields).to_json_dict()])

    monkeypatch.setattr(pacs, "pacs_dicomweb_service", PacsDicomwebService(httpx.MockTransport(fetch)))
    study, = _endpoint("dicomweb", "studies").json()["items"]
    assert study.get("patientIdIssuer") == SELECTED["patientIdIssuer"]
    assert study.get("patientIdScope") == SELECTED["patientIdScope"]


@pytest.mark.parametrize("problem", ["complete", "short", "duplicate", "changed-owner", "partial", "extra"])
def test_preview_resolves_all_pages_before_using_any_instance(monkeypatch, problem):
    offsets = []
    def serve(request):
        if request.url.path.endswith("/metadata"):
            return httpx.Response(200, json=[])
        assert request.url.path.endswith("/instances")
        offset = int(request.url.params.get("offset", 0))
        offsets.append(offset)
        if offset == 0:
            return httpx.Response(206 if problem == "partial" else 200,
                json=[_row(sop="1.2.3.1").to_json_dict()])
        if offset != 1 or problem == "short":
            return httpx.Response(204)
        uid = "1.2.3.1" if problem == "duplicate" else "1.2.3.2"
        authority = "1.2.94" if problem == "changed-owner" else "1.2.93"
        rows = [_row(sop=uid, authority=authority).to_json_dict()]
        if problem == "extra":
            rows.append(_row(sop="1.2.3.3").to_json_dict())
        return httpx.Response(200, json=rows)

    monkeypatch.setattr(pacs, "pacs_dicomweb_service", PacsDicomwebService(httpx.MockTransport(serve)))
    reply = _endpoint("dicomweb", "seriesPreview", studyInstanceUid=STUDY, seriesInstanceUid=SERIES,
                     expectedInstanceCount=2, thumbnail=False, **SELECTED)
    if problem == "complete":
        assert reply.status_code == 200 and reply.json()["instanceCount"] == 2
    else:
        assert reply.status_code == 502 and "thumbnailSrc" not in reply.text
    assert offsets == ([0] if problem == "partial" else [0, 1])


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
def test_reported_count_blocks_a_short_series_before_publication(monkeypatch, tmp_path, protocol):
    workspace = "pacs-short"
    service = _single_download_service(monkeypatch, tmp_path, protocol, _instance("1.2.840.1"))
    try:
        result = TestClient(fastapi_app).post(
            f"/api/v1/pacs/{protocol}/downloadSeries/jobs", headers={"X-DicomVision-Workspace-Id": workspace},
            json={"profile": PROFILE, "studyInstanceUid": STUDY, "seriesInstanceUid": SERIES,
                  "expectedInstanceCount": 2},
        )
        assert result.status_code == 200
        service._executor.shutdown(wait=True)
        job_id = result.json()["jobId"]
        job = service.get_status(job_id, workspace_id=workspace)
        assert job.status == "failed"
        assert not job.series_list and not series_registry.list_all(workspace)
        assert not (tmp_path / job_id).exists()
    finally:
        service.shutdown()
        series_registry.clear(workspace)


def test_capped_qido_download_checks_the_last_page_and_allows_only_a_complete_unique_batch(
    monkeypatch, tmp_path,
):
    offsets = []
    received = []
    def serve(request):
        if request.url.path.endswith("/instances"):
            offset = int(request.url.params.get("offset", 0))
            offsets.append(offset)
            if offset >= 3:
                return httpx.Response(204)
            return httpx.Response(200, json=[_row(sop=f"1.2.840.{offset+1}").to_json_dict()])
        sop = request.url.path.rsplit("/", 1)[-1]
        received.append(sop)
        return httpx.Response(200, headers={"content-type": "application/dicom"}, content=_instance(sop))

    workspace = "pacs-capped"
    service = PacsWadoDownloadJobService(
        dicomweb_service=PacsDicomwebService(httpx.MockTransport(serve)), cache_root=tmp_path)
    monkeypatch.setattr(pacs, "pacs_wado_download_job_service", service)
    try:
        result = TestClient(fastapi_app).post(
            "/api/v1/pacs/dicomweb/downloadSeries/jobs", headers={"X-DicomVision-Workspace-Id": workspace},
            json={"profile": PROFILE, "studyInstanceUid": STUDY, "seriesInstanceUid": SERIES,
                  "expectedInstanceCount": 3},
        )
        assert result.status_code == 200
        service._executor.shutdown(wait=True)
        job = service.get_status(result.json()["jobId"], workspace_id=workspace)
        assert job.status == "succeeded", job.error
        assert offsets == [0, 1, 2] and received == [f"1.2.840.{i}" for i in (1, 2, 3)]
        assert job.processed_count == job.total_count == job.series_list[0].instance_count == 3
    finally:
        service.shutdown()
        series_registry.clear(workspace)


@pytest.mark.parametrize("headers", [
    {"Warning": '299 example "The number of results exceeded the maximum supported by the server."'},
    {"Link": '<http://127.0.0.1:1/not-used>; rel="next"'},
])
def test_qido_truncation_signals_continue_without_a_client_count(monkeypatch, headers):
    offsets = []

    def serve(request):
        assert request.url.port is None and request.url.host == "127.0.0.1"
        if request.url.path.endswith("/metadata"):
            return httpx.Response(200, json=[])
        assert request.url.path.endswith("/instances")
        offset = int(request.url.params.get("offset", 0))
        offsets.append(offset)
        return httpx.Response(200, json=[_row(sop=f"1.2.3.{offset+1}").to_json_dict()],
                              headers=headers if offset == 0 else {})

    monkeypatch.setattr(pacs, "pacs_dicomweb_service", PacsDicomwebService(httpx.MockTransport(serve)))
    reply = _endpoint("dicomweb", "seriesPreview", studyInstanceUid=STUDY, seriesInstanceUid=SERIES, thumbnail=False)
    assert reply.status_code == 200 and reply.json()["instanceCount"] == 2
    assert offsets == [0, 1]
