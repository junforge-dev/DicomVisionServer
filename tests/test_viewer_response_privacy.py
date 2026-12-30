"""Verify the public ASGI entry point, including the Socket.IO transport."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.support.dicom_phantoms import write_ct_series


def test_a_workspace_thumbnail_is_never_reusable_by_a_cache(tmp_path):
    write_ct_series(tmp_path, np.arange(192).reshape(3, 8, 8))
    owner = {"X-DicomVision-Workspace-Id": "thumbnail-owner"}
    client = TestClient(app)
    try:
        loaded = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}, headers=owner)
        assert loaded.status_code == 200
        query = {"seriesId": loaded.json()["seriesId"]}
        preview = client.get("/api/v1/dicom/thumbnail", params=query, headers=owner)
        assert preview.status_code == 200
        assert preview.content.startswith(b"\x89PNG")
        # An image URL may be identical while its authorization context changes.
        denied = client.get("/api/v1/dicom/thumbnail", params=query,
                            headers={"X-DicomVision-Workspace-Id": "other-owner"})
        assert denied.status_code in (403, 404)
        for response in (preview, denied, loaded):
            assert response.headers.get_list("cache-control") == ["no-store"]
    finally:
        client.post("/api/v1/workspace/release", headers=owner)
        client.post("/api/v1/workspace/release", headers={"X-DicomVision-Workspace-Id": "other-owner"})


@pytest.mark.parametrize(("url", "status"), [
    ("/api/v1/workspace/stats", 200),
    ("/api/v1/dicom/thumbnail", 422),
    ("/api/v1/pacs/dicomweb/downloadSeries/jobs/absent", 404),
    ("/socket.io/?EIO=4&transport=polling", 200),
])
def test_session_and_error_responses_are_not_stored(url, status):
    reply = TestClient(app).get(url)
    assert reply.status_code == status
    assert reply.headers.get_list("cache-control") == ["no-store"]
