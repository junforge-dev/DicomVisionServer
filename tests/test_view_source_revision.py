"""An accepted replacement with a lost HTTP response leaves a stale browser row."""

from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydicom import dcmread

from app.main import fastapi_app
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from tests.support.dicom_phantoms import CT_PATIENT_ID, write_ct_series, write_pet_bqml_series


OPEN = "/api/v1/view/create"


@pytest.fixture
def registered(tmp_path):
    workspace = str(uuid4())
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": workspace})
    image = np.arange(3 * 7 * 9).reshape((3, 7, 9))
    files = {
        "CT": write_ct_series(tmp_path / "CT", image).paths,
        "PT": write_pet_bqml_series(tmp_path / "PT", image + 100, patient_id=CT_PATIENT_ID).paths,
    }

    def register(modality, *, change=False):
        if change:
            path = files[modality][0]
            ds = dcmread(path)
            ds.ImageComments = "replacement"
            ds.save_as(path, enforce_file_format=True)
        reply = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path / modality)})
        assert reply.status_code == 200
        row, = reply.json()["seriesList"]
        assert row["dataVersion"]
        return row

    try:
        yield workspace, client, register
    finally:
        view_registry.delete_workspace(workspace)
        series_registry.clear()
        client.close()


def rejected(workspace, response):
    assert response.status_code == 409
    assert response.json() == {"detail": {"code": "source-changed"}}
    assert not view_registry.list_all(workspace)


@pytest.mark.parametrize("kind", ["Stack", "PET", "AX", "COR", "SAG", "MPR", "3D"])
def test_view_checks_the_selected_revision_before_publication(registered, kind):
    workspace, client, register = registered
    modality = "PT" if kind == "PET" else "CT"
    old = register(modality)
    current = register(modality, change=True)
    assert current["seriesId"] == old["seriesId"]
    assert current["dataVersion"] != old["dataVersion"]
    payload = dict(seriesId=old["seriesId"], viewType=kind)
    rejected(workspace, client.post(OPEN, json=dict(payload, expectedDataVersion=old["dataVersion"])))
    for request in (dict(payload, expectedDataVersion=current["dataVersion"]), payload):
        result = client.post(OPEN, json=request)
        assert result.status_code == 200
        view_registry.delete(result.json()["viewId"], workspace_id=workspace)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("changed", ["CT", "PT"])
def test_fusion_revision_follows_request_order_before_modality_sort(registered, swap, changed):
    workspace, client, register = registered
    rows = {kind: register(kind) for kind in ("CT", "PT")}
    first, other = ("PT", "CT") if swap else ("CT", "PT")

    def create():
        return client.post(OPEN, json=dict(viewType="FusionOverlayAxial",
            seriesId=rows[first]["seriesId"], expectedDataVersion=rows[first]["dataVersion"],
            secondarySeriesId=rows[other]["seriesId"], expectedSecondaryDataVersion=rows[other]["dataVersion"]))

    current = register(changed, change=True)
    assert current["seriesId"] == rows[changed]["seriesId"]
    rejected(workspace, create())
    rows[changed] = current
    assert create().status_code == 200


def test_replacement_between_lookup_and_publication_cannot_open_a_stale_view(registered, monkeypatch):
    workspace, client, register = registered
    old = register("CT")
    get = series_registry.get
    replacements = []

    def get_then_replace(*args, **kwargs):
        result = get(*args, **kwargs)
        if not replacements:
            replacements.append(True)
            assert register("CT", change=True)["dataVersion"] != old["dataVersion"]
        return result

    monkeypatch.setattr(series_registry, "get", get_then_replace)
    rejected(workspace, client.post(OPEN, json=dict(viewType="Stack", seriesId=old["seriesId"],
                                                   expectedDataVersion=old["dataVersion"])))
    assert replacements


@pytest.mark.parametrize("field", ["expectedDataVersion", "expectedSecondaryDataVersion"])
@pytest.mark.parametrize("value", ["", "  ", None, "X" * 257])
def test_invalid_version_cannot_downgrade_to_unchecked_legacy_request(field, value):
    client = TestClient(fastapi_app)
    response = client.post(OPEN, json={"seriesId": "not-registered", "viewType": "Stack", field: value})
    assert response.status_code == 422
