"""A numeric viewport can show PET settings applied locally after the wire frame."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.main import fastapi_app
from app.services.viewer_service import viewer_service
from tests.test_fusion_drawing_frame import OVERLAY, opened, pair  # noqa: F401
from tests.test_fusion_export_grid import _read
from tests.test_fusion_link import sample
from tests.test_fusion_pet_display_check import DISPLAY, CHECKED, POSE
from tests.test_remote_drawing_frame import apply, present

LOCAL = "X-DicomVision-Local-Display-Checked"
HIGH = 13.4064


def _request(view, output, disk, mode="br", unit="source"):
    info = present(view).fusion_info.model_dump(by_alias=True)
    received = {key: info[key] for key in DISPLAY}
    body = dict(viewId=view.view_id, mode=mode, expectedRegistration=info["registration"],
                expectedPetDisplay=received, displayedPetSettings={**DISPLAY, "petUnit": unit, "petWindowMax": HIGH})
    if disk:
        body["outputDirectory"] = str(output)
    url = "/api/v1/view/fusion/registration/export" + ("" if disk else "/artifact")
    return url, body


@pytest.mark.parametrize("disk", [True, False])
@pytest.mark.parametrize(("mode", "original", "local"), [
    ("br", "source", "source"), ("br", "source", "SUVbw"),
    ("newDicom", "source", "source"), ("newDicom", "SUVbw", "source"),
    ("newDicom", "source", "SUVbw"),
])
def test_local_settings_are_used_for_export_only(tmp_path, pair, disk, mode, original, local):
    view, _ = opened(pair, OVERLAY)
    apply(dict(viewId=view.view_id, opType="fusionConfig", fusionPetUnit=original))
    apply(dict(viewId=view.view_id, opType="fusionConfig", fusionPetWindowMax=22.3439998626709))
    output = tmp_path / "out"
    url, body = _request(view, output, disk, mode, local)
    assert body["expectedPetDisplay"]["petUnit"] == original
    reply = TestClient(fastapi_app).post(url, json=body, headers={"Origin": "http://testserver"})
    if mode == "newDicom" and local != "source":
        assert reply.status_code == 422 and not output.exists()
        assert LOCAL not in reply.headers and not view.view_group.fusion_registration.saved
    else:
        assert reply.status_code == 200
        if mode == "br":
            pet = (json.loads(Path(reply.json()["filePath"]).read_bytes()) if disk else reply.json())["pet"]
            assert pet["unit"] == local and pet["window"] == {"min": 0., "max": HIGH}
        else:
            for ds in _read(reply, disk):
                assert float(ds.WindowWidth) == HIGH and float(ds.WindowCenter) == HIGH / 2
        assert reply.headers[LOCAL] == reply.headers[CHECKED] == reply.headers[POSE] == "1"
        assert LOCAL.lower() in reply.headers["Access-Control-Expose-Headers"].lower()
    current = present(view).fusion_info.model_dump(by_alias=True)
    assert {key: current[key] for key in DISPLAY} == body["expectedPetDisplay"]
    assert current["supportsLocalRegistrationDisplay"] is True
    assert sample(view).header.metadata["fusionInfo"]["supportsLocalRegistrationDisplay"] is True


@pytest.mark.parametrize("disk", [True, False])
@pytest.mark.parametrize("case", ["missing", "unknown", "null", "empty", "tiny", "overflow", "stale"])
def test_no_unchecked_display_is_published(tmp_path, pair, disk, case):
    view, _ = opened(pair, OVERLAY)
    output = tmp_path / "out"
    url, body = _request(view, output, disk)
    if case == "missing":
        del body["expectedPetDisplay"]
    elif case == "null":
        body["displayedPetSettings"] = None
    elif case == "unknown":
        body["displayedPetSettings"]["petUnit"] = "missing-unit"
    elif case == "empty":
        body["displayedPetSettings"]["petWindowMax"] = 0.
    elif case == "tiny":
        body["displayedPetSettings"]["petWindowMax"] = 1e-12
    elif case == "overflow":
        body["displayedPetSettings"].update(petWindowMin=-1e308, petWindowMax=1e308)
    else:
        apply(dict(viewId=view.view_id, opType="fusionConfig", fusionPetWindowMax=15.25))
    reply = TestClient(fastapi_app).post(url, json=body)
    assert reply.status_code == (409 if case == "stale" else 422)
    assert not output.exists() and not view.view_group.fusion_registration.saved
    assert not any(key in reply.headers for key in [CHECKED, POSE, LOCAL])


@pytest.mark.parametrize("disk", [True, False])
def test_change_during_local_export_does_not_publish(tmp_path, pair, disk, monkeypatch):
    view, _ = opened(pair, OVERLAY)
    output = tmp_path / "out"
    output.mkdir()
    previous = output / "previous.br"
    previous.write_bytes(b"previous")
    url, body = _request(view, output, disk)
    build = viewer_service._build_fusion_registration_sidecar_payload

    def switch_display(**options):
        result = build(**options)
        assert result["pet"]["window"]["max"] == HIGH
        apply(dict(viewId=view.view_id, opType="fusionConfig", fusionPetWindowMax=15.25))
        return result

    monkeypatch.setattr(viewer_service, "_build_fusion_registration_sidecar_payload", switch_display)
    result = TestClient(fastapi_app).post(url, json=body)
    assert result.status_code == 409 and LOCAL not in result.headers
    assert list(output.iterdir()) == [previous] and previous.read_bytes() == b"previous"
    assert not view.view_group.fusion_registration.saved
    assert present(view).fusion_info.pet_window_max == 15.25
