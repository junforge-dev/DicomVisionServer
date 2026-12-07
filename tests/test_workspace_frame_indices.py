from dataclasses import replace

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient

from app.core.workspace import WORKSPACE_HEADER
from app.main import fastapi_app
from app.schemas.dicom import LoadFolderRequest
from app.services.series_registry import series_registry
from tests.support.dicom_phantoms import write_ct_series


URL = "/api/v1/workspace/frame-indices"
OWNER = "frame-index-test"
client = TestClient(fastapi_app)


@pytest.fixture
def stack(tmp_path):
    phantom = write_ct_series(tmp_path, np.arange(12).reshape(3, 2, 2), file_order=(2, 0, 1))
    uids = [str(pydicom.dcmread(p, stop_before_pixels=True).SOPInstanceUID) for p in phantom.paths]
    sid = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), OWNER).series_id
    for path in phantom.paths:
        path.unlink()
    try:
        yield sid, uids
    finally:
        series_registry.clear(OWNER)


def post(sid, uids, workspace=OWNER, **extra):
    return client.post(URL, json={"seriesId": sid, "sopInstanceUids": uids, **extra},
                       headers={WORKSPACE_HEADER: workspace})


def test_indices_follow_requested_order_using_registered_metadata_only(stack):
    sid, (last, first, middle) = stack
    assert post(sid, [last, middle, first]).json() == {"seriesId": sid, "indices": [2, 1, 0]}
    assert post(sid, [first, last]).json() == {"seriesId": sid, "indices": [0, 2]}


def test_workspace_mismatch_and_release_are_indistinguishable_from_unknown_series(stack):
    sid, uids = stack
    foreign = post(sid, uids, "frame-index-other")
    series_registry.clear(OWNER)
    released = post(sid, uids)
    assert released.status_code == foreign.status_code == 404
    assert released.json() == foreign.json() == {"detail": "seriesId not found"}


def test_missing_requested_uid_rejects_whole_batch_without_echo(stack):
    sid, uids = stack
    response = post(sid, [uids[0], "1.2.9876"])
    assert response.status_code == 422
    assert "indices" not in response.json()
    assert "1.2.9876" not in response.text and uids[0] not in response.text


@pytest.mark.parametrize("uids", [
    [], ["1.2.3", "1.2.3"], ["1.0" + str(i) for i in range(1025)],
    [42], [None], ["1.2."], ["1..2"], ["1.02"], ["1." + "2" * 63],
    ["1.\u0662"], ["1.2\n"], [" /Private/Patient"], ["1.2\u0000"],
])
def test_invalid_input_is_bounded_strict_and_redacted(uids):
    response = post("opaque-id", uids)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)
    assert "Private" not in response.text


def test_path_inputs_rejected_without_echo():
    for response in (post("opaque-id", ["1.2"], folderPath="/Private/Patient"),
                     post("/Private/Patient", ["1.2"])):
        assert response.status_code == 422
        assert "Private" not in response.text


def test_inclusive_batch_limit(stack):
    sid, _ = stack
    records = series_registry.get(sid, OWNER).instances
    uids = [f"1.2.{i}" for i in range(1024)]
    records[:] = [replace(records[0], sop_instance_uid=u) for u in uids]
    assert post(sid, uids[::-1]).json() == {"seriesId": sid, "indices": list(reversed(range(1024)))}
    assert post(sid, [*uids, "1.2.1024"]).status_code == 422


@pytest.mark.parametrize("bad", ["duplicate", "missing", "malformed", "multiframe", "virtual", "document"])
def test_ineligible_registration_fails_closed_even_for_partial_request(stack, bad):
    sid, uids = stack
    series = series_registry.get(sid, OWNER)
    if bad == "duplicate":
        series.instances.append(replace(series.instances[0]))
    elif bad == "missing":
        series.instances[0].sop_instance_uid = None
    elif bad == "malformed":
        series.instances[0].sop_instance_uid = "/Private/Patient"
    elif bad == "multiframe":
        series.instances[0].number_of_frames = 2
    elif bad == "virtual":
        series.is_virtual = True
    else:
        series.is_image_series = False
    response = post(sid, [uids[0]])
    assert response.status_code == 422
    assert "Private" not in response.text and uids[0] not in response.text
