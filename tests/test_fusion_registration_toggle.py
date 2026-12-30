"""Explicit registration switches fence both rendering modes, including old drag tails."""

import asyncio
from copy import deepcopy

import pytest
from fastapi import HTTPException

from app.services.viewer_service import viewer_service as service
from app.sockets import handlers
from tests.test_fusion_drawing_frame import OVERLAY, opened, pair
from tests.test_fusion_registration_source import _export, _load_registration
from tests.test_numeric_fusion_interaction import fusion, operation
from tests.test_remote_drawing_frame import apply
from tests.test_socket_handlers import _SocketServerStub


def toggle(view, enabled):
    apply(dict(viewId=view.view_id, opType="fusionConfig", fusionManualRegistration=enabled))


def drag(view, action, tool="translate"):
    return dict(viewId=view.view_id, opType="fusionRegistration", actionType=action, subOpType=tool,
                interactionId="id", x=24, y=-12, rotationDeltaDegrees=13)


def disabled(exc):
    assert exc.value.status_code == 409 and exc.value.detail["code"] == "manual-registration-disabled"


@pytest.mark.parametrize("tool", ["translate", "rotate"])
def test_closing_registration_detaches_the_gesture_and_preserves_the_last_pose(pair, tool):
    view, _ = opened(pair, OVERLAY)
    group = view.view_group
    for enabled in (None, True):
        if enabled is not None:
            toggle(view, enabled)
        for action in ("start", "move"):
            apply(drag(view, action, tool))
        assert group.crosshair_drag_origin_center is not None
        pose = deepcopy(group.fusion_registration)
        assert pose.translate_row_mm or pose.rotation_degrees
        toggle(view, False)
        assert group.crosshair_drag_origin_center is None
        assert group.group_id not in service._fusion_registration_preview_drags
        revision = group.fusion_revision
        for action in ("move", "end", "start"):
            with pytest.raises(HTTPException) as exc:
                apply(drag(view, action, tool))
            disabled(exc)
            assert group.fusion_registration == pose and group.fusion_revision == revision


def test_numeric_toggling_keeps_geometry_but_cancels_the_active_drag(fusion):
    view, plane = fusion
    group = view.view_group
    rev = group.fusion_revision
    pivot = plane.center_world
    anchor = pivot + plane.row_world * 4
    end = anchor + plane.col_world * 3
    toggle(view, True)
    service.handle_view_operation(operation(view, rev, "start", anchor, anchor, pivot), defer_render=True)
    toggle(view, False)
    assert group.group_id not in service._fusion_patient_drags
    with pytest.raises(HTTPException) as exc:
        service.handle_view_operation(operation(view, rev, "end", end, anchor, pivot), defer_render=True)
    disabled(exc)
    assert group.fusion_registration.translate_col_mm == 0
    toggle(view, True)
    for phase, point in (("start", anchor), ("end", end)):
        service.handle_view_operation(operation(view, rev, phase, point, anchor, pivot), defer_render=True)
    assert group.fusion_registration.translate_col_mm == pytest.approx(3)


def test_manual_off_does_not_block_discrete_registration_commands(tmp_path):
    view, artifact = _export(tmp_path)
    toggle(view, False)
    assert _load_registration(view, artifact)
    assert view.view_group.fusion_registration.translate_row_mm == 8
    for command in ("save", "reset"):
        apply(dict(viewId=view.view_id, opType="fusionRegistration", subOpType=command))
    assert view.view_group.fusion_registration.translate_row_mm == 0
    with pytest.raises(HTTPException) as exc:
        apply(drag(view, "start"))
    disabled(exc)


def test_config_and_delayed_drop_are_serialized_before_acknowledgement(pair, monkeypatch):
    view, _ = opened(pair, OVERLAY)
    toggle(view, True)
    apply(drag(view, "start"))
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    monkeypatch.setattr(handlers.view_socket_hub, "bind_view", lambda *_: None)
    monkeypatch.setattr(handlers.view_socket_hub, "has_slice_clients", lambda *_: True)
    server = _SocketServerStub()

    async def dispatch(*args, **kwargs):
        return {"ok": True}
    monkeypatch.setattr(handlers, "_dispatch_operation_result", dispatch)

    async def run():
        events = [dict(viewId=view.view_id, opType="fusionConfig", actionType="end", fusionManualRegistration=False),
                  drag(view, "end")]
        responses = await asyncio.gather(*(handlers._handle_operation(server, "sid", event) for event in events))
        tasks = [s.task for s in handlers._mpr_operation_queues.values() if s.task]
        await asyncio.gather(*tasks)
        return responses

    switch, drop = asyncio.run(run())
    assert switch["ok"] and not drop["ok"] and drop["code"] == "manual-registration-disabled"
    assert not server.events
    assert view.view_group.fusion_registration.translate_row_mm == 0


def test_reopening_the_switch_does_not_resume_an_earlier_pointer(pair):
    view, _ = opened(pair, OVERLAY)
    toggle(view, True)
    apply(drag(view, "start"))
    toggle(view, False)
    toggle(view, True)
    with pytest.raises(HTTPException) as exc:
        apply(drag(view, "end"))
    assert exc.value.detail["code"] == "registration-gesture-expired"
    apply({**drag(view, "start"), "interactionId": "next"})
    with pytest.raises(HTTPException) as exc:
        apply(drag(view, "move"))
    assert exc.value.detail["code"] == "registration-gesture-expired"
    assert view.view_group.fusion_registration.translate_row_mm == 0
    apply({**drag(view, "end"), "interactionId": "next"})
    assert view.view_group.fusion_registration.translate_row_mm != 0
