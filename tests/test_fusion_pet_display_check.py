"""A peer may update the PET display without moving the confirmed pose."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import fastapi_app
from app.schemas.view import FusionRegistrationArtifactExportRequest, FusionRegistrationExportRequest
from tests.test_fusion_drawing_frame import OVERLAY, opened, pair  # noqa: F401
from tests.test_fusion_link import sample
from tests.test_remote_drawing_frame import apply, present


DISPLAY = {"petUnit": "source", "petWindowMin": 0., "petWindowMax": 24.}
CHECKED = "X-DicomVision-PET-Display-Checked"
POSE = "X-DicomVision-Registration-Checked"


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("mode", ["br", "newDicom"])
@pytest.mark.parametrize("field", ["petUnit", "petWindowMax"])
def test_late_export_after_peer_changes_pet_display(tmp_path, pair, local, mode, field):
    view, _ = opened(pair, OVERLAY)
    other, _ = opened(pair, OVERLAY)
    assert view.view_group is other.view_group
    apply(dict(viewId=view.view_id, opType="fusionConfig", fusionPetUnit="source"))
    before = present(view).fusion_info
    values = before.model_dump(by_alias=True)
    pose = values["registration"]
    expected = {key: values[key] for key in DISPLAY}
    target = tmp_path / "output"
    body = dict(viewId=view.view_id, mode=mode, expectedRegistration=pose, expectedPetDisplay=expected)
    if local:
        body["outputDirectory"] = str(target)
    change = (dict(fusionPetUnit="SUVbw") if field == "petUnit"
              else dict(fusionPetWindowMax=before.pet_window_max + 3.125))
    apply(dict(viewId=other.view_id, opType="fusionConfig", **change))
    current = present(other).fusion_info.model_dump(by_alias=True)
    assert current["registration"] == pose and current[field] != expected[field]
    url = "/api/v1/view/fusion/registration/export" + ("" if local else "/artifact")
    with TestClient(fastapi_app) as client:
        late = client.post(url, json=body)
        assert late.status_code == 409 and CHECKED not in late.headers and POSE not in late.headers
        assert not target.exists() and not view.view_group.fusion_registration.saved
        assert before.supports_registration_display_check
        assert sample(view).header.metadata["fusionInfo"]["supportsRegistrationDisplayCheck"]
        body["expectedPetDisplay"] = {key: current[key] for key in DISPLAY}
        res = client.post(url, json=body, headers={"Origin": "http://testserver"})
        if mode == "newDicom" and field == "petUnit":
            assert res.status_code == 422 and not target.exists()
            return
        assert res.status_code == 200 and res.headers[CHECKED] == res.headers[POSE] == "1"
        assert CHECKED.lower() in res.headers["Access-Control-Expose-Headers"].lower()
        if mode == "br" and not local:
            pet = res.json()["pet"]
            assert pet["unit"] == current["petUnit"]
            assert pet["window"] == {"min": current["petWindowMin"], "max": current["petWindowMax"]}


@pytest.mark.parametrize("model", [FusionRegistrationArtifactExportRequest, FusionRegistrationExportRequest])
@pytest.mark.parametrize("display", [
    None, {}, {"petUnit": "source"}, {**DISPLAY, "petUnit": " "}, {**DISPLAY, "petWindowMin": False},
    {**DISPLAY, "petWindowMin": "0"}, {**DISPLAY, "petWindowMax": float("inf")}, {**DISPLAY, "petWindowMax": -1},
])
def test_malformed_display_cannot_bypass_check(model, display):
    with pytest.raises(ValidationError):
        model(viewId="v", outputDirectory="out", mode="br", expectedPetDisplay=display)
