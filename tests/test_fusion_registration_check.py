"""Verify the registration visible to a caller against overlapping edits from a second view."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import fastapi_app
from app.schemas.view import FusionRegistrationArtifactExportRequest, FusionRegistrationExportRequest
from tests.test_fusion_drawing_frame import OVERLAY, opened, pair  # noqa: F401
from tests.test_fusion_link import sample
from tests.test_fusion_registration_toggle import drag, toggle
from tests.test_remote_drawing_frame import apply, present

URL = "/api/v1/view/fusion/registration/export"
CHECKED = "X-DicomVision-Registration-Checked"
ZERO = dict(translateRowMm=0, translateColMm=0, rotationDegrees=0)


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("mode", ["br", "newDicom"])
@pytest.mark.parametrize("action", ["rotate", "translate"])
def test_another_pane_changes_the_pose_before_submit(pair, tmp_path, local, mode, action):
    view, _ = opened(pair, OVERLAY)
    other, _ = opened(pair, OVERLAY)
    assert view.view_group is other.view_group
    apply(dict(viewId=view.view_id, opType="fusionConfig", fusionPetUnit="source"))
    frame = present(view).fusion_info
    assert frame.supports_registration_check
    assert frame.supports_registration_save_check
    assert sample(view).header.metadata["fusionInfo"]["supportsRegistrationCheck"]
    assert sample(view).header.metadata["fusionInfo"]["supportsRegistrationSaveCheck"]
    original = frame.registration.model_dump(by_alias=True, exclude={"saved"})
    toggle(other, True)
    for step in ("start", "move", "end"):
        apply(drag(other, step, tool=action))
    toggle(other, False)
    changed = present(other).fusion_info.registration.model_dump(by_alias=True, exclude={"saved"})
    assert changed != original
    url = URL if local else URL + "/artifact"
    body = dict(viewId=view.view_id, mode=mode)
    dest = tmp_path / "export"
    if local:
        body["outputDirectory"] = str(dest)
    with TestClient(fastapi_app) as client:
        stale = client.post(url, json={**body, "expectedRegistration": original})
        assert stale.status_code == 409 and CHECKED not in stale.headers
        assert view.view_id not in stale.text and str(tmp_path) not in stale.text
        assert not dest.exists() and not view.view_group.fusion_registration.saved
        ok = client.post(url, json={**body, "expectedRegistration": changed}, headers={"Origin": "http://testserver"})
        assert ok.status_code == 200 and ok.headers[CHECKED] == "1"
        assert CHECKED.lower() in ok.headers["Access-Control-Expose-Headers"].lower()
        assert view.view_group.fusion_registration.saved
        legacy = client.post(url, json=body)
        assert CHECKED not in legacy.headers
        if mode == "br":
            assert legacy.status_code == 200
        else:
            assert legacy.status_code == 422
            assert legacy.json()["detail"]["code"] == "fusion-registration-confirmation-required"


@pytest.mark.parametrize("key", list(ZERO))
def test_absolute_tolerance_for_all_components(pair, key):
    view, _ = opened(pair, OVERLAY)
    body = dict(viewId=view.view_id, mode="br")
    with TestClient(fastapi_app) as client:
        for error, status in ((1e-7, 200), (-1e-7, 200), (1.001e-7, 409), (-1.001e-7, 409)):
            result = client.post(URL+"/artifact", json={**body, "expectedRegistration": {**ZERO, key: error}})
            assert result.status_code == status


@pytest.mark.parametrize("model", [FusionRegistrationArtifactExportRequest, FusionRegistrationExportRequest])
@pytest.mark.parametrize("pose", [None, {}, {"rotationDegrees": 1}] + [
    {**ZERO, "translateRowMm": v} for v in [None, "0", False, float("nan"), float("inf"), -float("inf")]
])
def test_missing_non_numeric_or_non_finite_components_are_not_legacy(model, pose):
    with pytest.raises(ValidationError):
        model(viewId="view", mode="br", outputDirectory="directory", expectedRegistration=pose)
