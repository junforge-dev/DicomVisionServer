import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api.routes import dicom as dicom_routes
from app.main import fastapi_app
from app.services.series_registry import series_registry


def test_load_sample_falls_back_to_bundled_sample_when_configured_path_is_invalid(monkeypatch, tmp_path) -> None:
    import numpy as np
    from tests.support.dicom_phantoms import write_ct_series

    series_registry.clear()
    bundled = tmp_path / "sample-data" / "test"
    write_ct_series(bundled, np.ones((2, 3, 4)))
    monkeypatch.setattr(dicom_routes, "BUNDLED_SAMPLE_DICOM_PATH", bundled)
    monkeypatch.setattr(
        dicom_routes,
        "settings",
        SimpleNamespace(web_sample_dicom_path="web_sample xxx"),
    )

    response = TestClient(fastapi_app).post("/api/v1/dicom/loadSample")

    assert response.status_code == 200
    data = response.json()
    assert Path(data["samplePath"]) == bundled.resolve()
    assert data["seriesId"]
    assert data["seriesList"]


def test_resolve_sample_prefers_configured_path(monkeypatch, tmp_path: Path) -> None:
    configured_path = tmp_path / "configured"
    bundled_path = tmp_path / "bundled"
    configured_path.mkdir()
    bundled_path.mkdir()
    monkeypatch.setattr(dicom_routes, "BUNDLED_SAMPLE_DICOM_PATH", bundled_path)
    monkeypatch.setattr(dicom_routes, "settings", SimpleNamespace(web_sample_dicom_path=str(configured_path)))

    assert dicom_routes._resolve_sample_dicom_path() == str(configured_path.resolve())


@pytest.mark.parametrize("platform", ["darwin", "win32"])
@pytest.mark.parametrize("configured", [True, False])
def test_sample_never_scans_an_unconfigured_developer_directory(monkeypatch, tmp_path, platform, configured):
    bundled = tmp_path / "bundled"
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(dicom_routes, "BUNDLED_SAMPLE_DICOM_PATH", bundled)
    monkeypatch.setattr(dicom_routes, "settings", SimpleNamespace(web_sample_dicom_path=str(bundled) if configured else None))
    # Treat every candidate as available, including an accidental host-specific default.
    monkeypatch.setattr(dicom_routes, "_resolve_existing_path", str)
    assert dicom_routes._resolve_sample_dicom_path() == str(bundled)


@pytest.mark.parametrize("configured", ["sample-data", "sample-data/old", "sample-data/old/1.dcm", "sample-data/missing", "."])
def test_legacy_demo_setting_only_serves_phantom(monkeypatch, tmp_path, configured):
    legacy = tmp_path / "sample-data"
    (legacy / "old").mkdir(parents=True)
    (legacy / "old" / "1.dcm").write_bytes(b"must never scan")
    monkeypatch.setattr(dicom_routes, "LEGACY_SAMPLE_DICOM_PATH", legacy)
    monkeypatch.setattr(dicom_routes, "BUNDLED_SAMPLE_DICOM_PATH", tmp_path / "generated-demo")
    monkeypatch.setattr(dicom_routes, "settings", SimpleNamespace(web_sample_dicom_path=str(tmp_path / configured)))
    series_registry.clear()
    try:
        client = TestClient(fastapi_app)
        response = client.post("/api/v1/dicom/loadSample")
        assert response.status_code == 200
        data = response.json()
        assert "sample-data" not in data["samplePath"]
        assert [(s["patientId"], s["instanceCount"]) for s in data["seriesList"]] == [("SYNTHETIC", 27)]
        assert dicom_routes._resolve_sample_dicom_path() == data["samplePath"]
    finally:
        series_registry.clear()


def test_legacy_demo_symlink_uses_built_phantom(monkeypatch, tmp_path):
    legacy = tmp_path / "sample-data"
    bundled = tmp_path / "generated-demo"
    legacy.mkdir()
    bundled.mkdir()
    link = tmp_path / "demo"
    try:
        link.symlink_to(legacy, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    monkeypatch.setattr(dicom_routes, "LEGACY_SAMPLE_DICOM_PATH", legacy)
    monkeypatch.setattr(dicom_routes, "BUNDLED_SAMPLE_DICOM_PATH", bundled)
    monkeypatch.setattr(dicom_routes, "settings", SimpleNamespace(web_sample_dicom_path=str(link)))
    assert dicom_routes._resolve_sample_dicom_path() == str(bundled.resolve())
