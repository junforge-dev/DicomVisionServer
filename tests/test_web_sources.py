"""Restricted web deployments must enforce source choices on the server."""
from pathlib import Path
import tomllib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import app
from tests.support.dicom_phantoms import write_ct_series


@pytest.fixture
def web(monkeypatch, tmp_path):
    monkeypatch.setenv("WEB_SERVER_FOLDERS_ENABLED", "false")
    monkeypatch.setenv("WEB_PACS_ENABLED", "false")
    sample = tmp_path / "sample"
    files = write_ct_series(sample, np.arange(192).reshape(3, 8, 8)).paths
    settings = get_settings()
    monkeypatch.setattr(settings, "web_sample_dicom_path", str(sample))
    monkeypatch.setattr(settings, "web_upload_dicom_root", str(tmp_path / "uploads"))
    # Use the same configuration object read by the running app.
    parsed = Settings(_env_file=None)
    for field in ("web_server_folders_enabled", "web_pacs_enabled"):
        monkeypatch.setattr(settings, field, getattr(parsed, field))
    client = TestClient(app, headers={"X-DicomVision-Workspace-Id": "web-source-profile"})
    try:
        yield client, files
    finally:
        client.post("/api/v1/workspace/release")


def test_untrusted_path_is_never_a_web_upload(web):
    client, files = web
    folder = str(files[0].parent)
    result = client.post("/api/v1/dicom/loadFolder", json={"folderPath": folder})
    assert result.status_code == 403
    assert folder not in result.text
    assert result.headers["cache-control"] == "no-store"
    assert client.post("/api/v1/dicom/loadSample").status_code == 200
    upload = client.post("/api/v1/dicom/upload", files=[
        ("files", (path.name, path.read_bytes(), "application/dicom")) for path in files
    ])
    assert upload.status_code == 200
    assert upload.json()["seriesList"]


@pytest.mark.parametrize(("method", "endpoint"), [
    ("POST", "dicomweb/test"), ("POST", "dicomweb/studies"),
    ("POST", "dicomweb/series"), ("POST", "dicomweb/seriesPreview"),
    ("POST", "dimse/test"), ("POST", "dimse/studies"), ("POST", "dimse/series"),
    *((method, f"{kind}/downloadSeries/jobs{tail}")
      for kind in ("dimse", "dicomweb")
      for method, tail in [("POST", ""), ("GET", "/inactive"), ("POST", "/inactive/cancel")]),
])
def test_pacs_disabled_before_profile_or_job_lookup(web, method, endpoint):
    client, _ = web
    reply = client.request(method, f"/api/v1/pacs/{endpoint}")
    assert reply.status_code == 403
    assert reply.headers["cache-control"] == "no-store"


def test_standalone_and_desktop_sources_unchanged(monkeypatch):
    for key in ("WEB_PACS_ENABLED", "WEB_SERVER_FOLDERS_ENABLED"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings(_env_file=None)
    assert settings.web_server_folders_enabled
    assert settings.web_pacs_enabled

def test_bundled_web_templates_require_explicit_privileged_sources(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    fly = tomllib.loads((root / "fly.toml").read_text())["env"]
    docker = (root / "Dockerfile").read_text()
    render = (root / "render.yaml").read_text()
    assert fly["CORS_ORIGINS"] == '["same-origin"]'
    for name in ("WEB_SERVER_FOLDERS_ENABLED", "WEB_PACS_ENABLED"):
        monkeypatch.delenv(name, raising=False)
        assert f"{name}=false" in docker
        assert f'- key: {name}\n        value: "false"' in render
    profile = Settings(_env_file=root / ".env.web.production")
    assert not profile.web_server_folders_enabled and not profile.web_pacs_enabled
