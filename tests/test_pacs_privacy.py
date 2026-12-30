"""No PACS credentials, local paths or query identifiers in diagnostics."""
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.routes import pacs
from app.main import fastapi_app
from app.schemas.pacs import PacsDicomwebProfile, PacsDimseProfile, PacsQidoStudyQueryRequest
from app.services.pacs_dicomweb_service import PacsDicomwebService
from app.services.pacs_dimse_service import PacsDimseService

MARKER = "SYNTH-PRIVATE-QUERY"
PROFILE = {"id": "local", "name": "local", "baseUrl": "http://127.0.0.1", "authType": "basic",
           "username": "test", "password": MARKER, "bearerToken": MARKER}


def test_invalid_profile_does_not_echo_credentials_in_validation_errors():
    invalid = {key: value for key, value in PROFILE.items() if key != "name"}
    response = TestClient(fastapi_app).post("/api/v1/pacs/dicomweb/test", json={"profile": invalid})
    assert response.status_code == 422
    assert MARKER not in response.text


def test_qido_filters_reach_the_server_but_not_the_application_log(caplog):
    def receive(request):
        assert request.url.params["PatientID"] == MARKER
        return httpx.Response(200, json=[])

    with caplog.at_level(logging.INFO):
        service = PacsDicomwebService(httpx.MockTransport(receive))
        result = service.query_studies(PacsQidoStudyQueryRequest(profile=PROFILE, patientId=MARKER))
    assert result.items == []
    assert MARKER not in caplog.text


def test_dicomweb_connection_error_does_not_echo_transport_diagnostics(monkeypatch):
    def fail(request):
        raise httpx.ConnectError(MARKER, request=request)
    service = PacsDicomwebService(httpx.MockTransport(fail))
    monkeypatch.setattr(pacs, "pacs_dicomweb_service", service)
    client = TestClient(fastapi_app)
    response = client.post("/api/v1/pacs/dicomweb/test", json={"profile": PROFILE})
    assert response.status_code == 200 and not response.json()["ok"]
    assert MARKER not in response.text
    query = client.post("/api/v1/pacs/dicomweb/studies", json={"profile": PROFILE, "patientId": MARKER})
    assert query.status_code == 502 and MARKER not in query.text


def test_dimse_connection_error_does_not_echo_transport_diagnostics():
    def fail(_):
        raise RuntimeError(MARKER)
    service = PacsDimseService(ae_factory=fail)
    response = service.test_connection(PacsDimseProfile(id="test", name="test", host="127.0.0.1"))
    assert not response.ok and MARKER not in response.message


@pytest.mark.parametrize("field", ["qidoPath", "wadoPath"])
def test_pacs_service_paths_cannot_forward_credentials_to_another_endpoint(field):
    contacted = []

    def receive(request):
        contacted.append(request.url)
        return httpx.Response(200, json=[])

    service = PacsDicomwebService(httpx.MockTransport(receive))
    profile = PacsDicomwebProfile(**PROFILE, **{field: "http://127.0.0.1:46466/service"})
    if field == "qidoPath":
        assert not service.test_connection(profile).ok
    else:
        from app.services.pacs_dicomweb_service import PacsDicomwebError
        with pytest.raises(PacsDicomwebError):
            service.get_instance_metadata(profile, study_instance_uid="1.2.3", series_instance_uid="4.5.6",
                                          sop_instance_uid="1.2.840.1")
    assert not contacted


@pytest.mark.parametrize("entry", [
    {"baseUrl": "http://127.0.0.1?apikey=ignored"},
    {"baseUrl": "http://name:password@127.0.0.1/"},
    {"qidoPath": "dicom-web?query=ignored"},
    {"qidoPath": "http://name:password@127.0.0.1/"},
    {"qidoPath": "dicom-web#fragment"},
])
def test_invalid_pacs_profile_urls_are_rejected_before_contacting_the_peer(entry):
    contacted = []
    def receive(request):
        contacted.append(request.url)
        return httpx.Response(200, json=[])

    service = PacsDicomwebService(httpx.MockTransport(receive))
    result = service.test_connection(PacsDicomwebProfile(**(PROFILE | entry)))
    assert not result.ok and not contacted


@pytest.mark.parametrize("destination,allowed", [
    ("http://127.0.0.1:39998/dicom-web/studies", False), ("/dicom-web/studies/", True),
])
def test_qido_redirects_must_remain_with_the_configured_peer(destination, allowed):
    contacted = []
    def receive(request):
        contacted.append(request.url)
        if len(contacted) == 1:
            return httpx.Response(307, headers={"Location": destination})
        return httpx.Response(200, json=[])

    profile = PacsDicomwebProfile(**PROFILE, qidoPath="http://127.0.0.1/dicom-web")
    result = PacsDicomwebService(httpx.MockTransport(receive)).test_connection(profile)
    assert result.ok is allowed
    assert len(contacted) == (2 if allowed else 1)


def test_dimse_query_error_does_not_expose_connection_diagnostics(monkeypatch):
    def fail(_):
        raise RuntimeError(MARKER)
    monkeypatch.setattr(pacs, "pacs_dimse_service", PacsDimseService(ae_factory=fail))
    reply = TestClient(fastapi_app).post("/api/v1/pacs/dimse/studies",
        json={"profile": {"id": "test", "name": "test", "host": "127.0.0.1"}})
    assert reply.status_code == 502
    assert MARKER not in reply.text


@pytest.mark.parametrize("auth,extra", [
    ("basic", {"username": "", "password": ""}),
    ("bearer", {"bearerToken": " "}),
])
def test_incomplete_credentials_do_not_downgrade_to_an_anonymous_query(auth, extra):
    receive = lambda _: httpx.Response(200, json=[])
    service = PacsDicomwebService(httpx.MockTransport(receive))
    profile = PacsDicomwebProfile(**(PROFILE | {"authType": auth} | extra))
    assert not service.test_connection(profile).ok


def test_sensitive_profile_fields_are_omitted_from_error_representations():
    assert MARKER not in repr(PacsDicomwebProfile(**PROFILE))
