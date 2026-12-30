"""The session save must check the pose on application, not just on receipt."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from threading import Event

import pytest

from app.schemas.view import FusionRegistrationExportRequest, ViewCreateRequest, ViewOperationRequest
from app.services.viewer_service import viewer_service
from app.services.view_registry import view_registry
from app.sockets import handlers
from tests.test_fusion_registration_source import _export, _load_registration, _open_pair, clean  # noqa: F401
from tests.test_fusion_source_rebind import _replace
from tests.test_registration_command_ack import _connect
from tests.test_socket_handlers import _wait_for

ZERO = {"translateRowMm": 0.0, "translateColMm": 0.0, "rotationDegrees": 0.0}
REJECTED = {"ok": False, "code": "fusion-registration-changed"}


@pytest.mark.parametrize("action", ["end", None])
def test_checked_session_save_acknowledges_only_the_applied_pose(tmp_path, monkeypatch, action):
    view, _ = _export(tmp_path)
    group = view.view_group
    group.fusion_registration.saved = False

    async def run():
        send = _connect(monkeypatch, view)
        before = deepcopy(group)
        for invalid in (None, {}, {**ZERO, "rotationDegrees": float("inf")},
                        {**ZERO, "translateRowMm": False}, {**ZERO, "translateColMm": "0"}, {**ZERO, "rotationDegrees": 1.001e-7},
                        {**ZERO, "translateColMm": 1}, {**ZERO, "translateRowMm": -1}):
            reply = await send("save", action, expectedRegistration=invalid)
            assert reply == REJECTED
            assert group == before
        assert await send("save", "move", expectedRegistration=ZERO) == REJECTED
        assert await send("reset", action, expectedRegistration=ZERO) == REJECTED
        assert group == before
        reply = await send("save", action, expectedRegistration={**ZERO, "rotationDegrees": 1e-7})
        assert reply["ok"] and reply["registrationChecked"]
        assert group.fusion_registration.saved
        old = await send("save", action)
        assert old["ok"] and "registrationChecked" not in old

    asyncio.run(run())
    viewer_service.close_view_by_id(view.view_id)
    assert _open_pair(tmp_path).view_group.fusion_registration.translate_row_mm == 0


@pytest.mark.parametrize("action", ["end", None])
def test_queued_save_cannot_mark_an_unseen_reset_or_replace_the_previous_save(tmp_path, monkeypatch, action):
    view, file = _export(tmp_path)
    assert _load_registration(view, file)
    group = view.view_group
    entered, release = Event(), Event()
    handle = viewer_service.handle_view_operation

    def hold_reset(payload, *args, **kwargs):
        if payload.sub_op_type == "reset":
            entered.set()
            assert release.wait(6)
        return handle(payload, *args, **kwargs)

    async def run():
        send = _connect(monkeypatch, view)
        monkeypatch.setattr(viewer_service, "handle_view_operation", hold_reset)
        reset = asyncio.create_task(send("reset", action))
        try:
            await _wait_for(entered.is_set, timeout=4)
            save = asyncio.create_task(send("save", action, expectedRegistration=file["registration"]))
            await asyncio.sleep(0)
            assert not save.done()
        finally:
            release.set()
        assert (await reset)["ok"]
        assert await save == REJECTED
        assert group.fusion_registration.translate_row_mm == 0
        assert not group.fusion_registration.saved

    asyncio.run(run())
    viewer_service.close_view_by_id(view.view_id)
    assert _open_pair(tmp_path).view_group.fusion_registration.translate_row_mm == 8


@pytest.mark.parametrize("mode", ["new-source", "gesture", "patient-gesture", "closed", "stack"])
def test_rejected_session_save_preserves_existing_interaction_and_frame(tmp_path, monkeypatch, mode):
    view, _ = _export(tmp_path)
    group = view.view_group
    if mode == "new-source":
        _replace(tmp_path, "ct")
    elif mode == "gesture":
        group.fusion_manual_drag = (view.view_id, "translate", "new")
    elif mode == "patient-gesture":
        monkeypatch.setitem(viewer_service._fusion_patient_drags, group.group_id, object())
    elif mode == "stack":
        request = ViewCreateRequest(seriesId=view.series_id, viewType="Stack")
        view = view_registry.get(view_registry.create(request).view_id)

    async def run():
        send = _connect(monkeypatch, view)
        if mode == "closed":
            viewer_service.close_view_by_id(view.view_id)
        emitted = []
        async def collect(*args, **kwargs):
            emitted.append((args, kwargs))
        monkeypatch.setattr(handlers, "_emit_errors", collect)
        before = deepcopy(group)
        assert await send("save", expectedRegistration=ZERO) == REJECTED
        assert group == before and not emitted

    asyncio.run(run())


def test_save_remembers_exported_pose_not_the_later_motion(tmp_path, monkeypatch):
    root, target = tmp_path / "input", tmp_path / "output"
    view, _ = _export(root)
    group = view.view_group
    group.fusion_registration.translate_row_mm = 12
    group.fusion_registration.saved = False
    rename = Path.rename

    def after_rename(path, dest):
        result = rename(path, dest)
        group.fusion_registration.translate_row_mm = 45
        group.fusion_registration.saved = False
        group.fusion_revision += 1
        return result

    monkeypatch.setattr(Path, "rename", after_rename)
    response = viewer_service.export_fusion_registration(FusionRegistrationExportRequest(
        viewId=view.view_id, mode="br", outputDirectory=str(target),
        expectedRegistration={**ZERO, "translateRowMm": 12}))
    assert json.loads(Path(response.file_path).read_text())["registration"]["translateRowMm"] == 12
    assert group.fusion_registration.translate_row_mm == 45
    assert not group.fusion_registration.saved
    viewer_service.close_view_by_id(view.view_id)
    assert _open_pair(root).view_group.fusion_registration.translate_row_mm == 12


def test_other_operation_round_trips_without_registration_evidence():
    request = ViewOperationRequest(viewId="v", opType="pan", x=1, y=2)
    serialized = request.model_dump(by_alias=True)
    assert "expectedRegistration" not in serialized
    assert ViewOperationRequest.model_validate(serialized).expected_registration is None
