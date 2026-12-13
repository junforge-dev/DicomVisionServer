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
