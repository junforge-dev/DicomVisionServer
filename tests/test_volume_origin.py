"""Rotation uses the press pose and the absolute point even after a return drag."""

import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest

from app.schemas.view import ViewOperationRequest
from app.services.viewer_service import viewer_service
from app.services.volume_rendering.camera_math import normalize_quaternion
from app.sockets import handlers
from app.sockets.runtime import ViewSocketHub
from tests.test_numeric_slice import create_view, volume_series


@pytest.mark.parametrize("origin", [
    (0., 0., 0., 1.),
    normalize_quaternion((.13, -.22, .08, .96)),
], ids=["default", "oblique"])
@pytest.mark.parametrize("last_move", [True, False], ids=["web", "coalesced"])
@pytest.mark.parametrize("offset", [0, 1], ids=["origin", "adjacent"])
def test_rotate_release_uses_current_point_from_press_pose(
    volume_series, monkeypatch, origin, last_move, offset,
):
    view = create_view(volume_series[0], "3D")
    view.width, view.height = 388, 661
    view.is_initialized = True
    view.rotation_quaternion = origin
    hub = ViewSocketHub()
    server = AsyncMock()
    hub.attach_server(server)
    hub.bind_sid_workspace("owner", view.workspace_id)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)
    monkeypatch.setattr(handlers, "_volume_locks", {})
    stills = []

    async def capture(view_id, request):
        # Run the production operation, coalescing and deferred still path.
        # Observe the render pose before invoking the offscreen graphics driver.
        if not request.fast_preview:
            snapshot = request.view_snapshot or viewer_service.snapshot_view_by_id_for_render(view_id)
            stills.append((request.interaction_id, snapshot.rotation_quaternion))
        return True

    monkeypatch.setattr(hub, "_emit_render_message", capture)

    async def send(action, x):
        return await handlers._handle_operation(server, "owner", {
            "viewId": view.view_id, "opType": "rotate3d", "actionType": action,
            "interactionId": "drag", "canvasX": x, "canvasY": 330.5,
            "canvasWidth": view.width, "canvasHeight": view.height,
        })

    async def run():
        assert (await send("start", 194))["ok"]
        assert view.rotation_quaternion == origin
        assert (await send("move", 230))["ok"]
        away = view.rotation_quaternion
        assert not np.allclose(away, origin)
        if last_move:
            assert (await send("move", 194 + offset))["ok"]
            preview = view.rotation_quaternion
        assert view.drag_origin_rotation_quaternion == origin
        assert (await send("end", 194 + offset))["ok"]
        await asyncio.wait_for(hub._delayed_final_render_tasks[view.view_id], 2)
        final = view.rotation_quaternion
        assert stills == [("drag", final)]
        assert view.drag_origin_rotation_quaternion is None
        assert view.drag_origin_arcball_x is view.drag_origin_arcball_y is view.drag_origin_arcball_z is None
        if last_move:
            assert preview == final
        if offset:
            # One pixel from the origin is a small, real rotation.
            assert 0 < np.linalg.norm(np.subtract(final, origin)) < np.linalg.norm(np.subtract(away, origin))
        else:
            assert final == origin
        assert (await send("move", 255))["code"] == "stale-interaction"
        assert view.rotation_quaternion == final

    asyncio.run(run())


@pytest.mark.parametrize("normalized", [True, False], ids=["normalized", "canvas"])
def test_returning_to_origin_keeps_the_anchor_until_release(volume_series, normalized):
    view = create_view(volume_series[0], "3D")
    view.is_initialized = True
    origin = view.rotation_quaternion = normalize_quaternion((.13, -.22, .08, -.96))

    def point(action, x):
        coords = (
            {"x": x / view.width, "y": .5}
            if normalized else
            {"canvasX": x, "canvasY": view.height / 2, "canvasWidth": view.width, "canvasHeight": view.height}
        )
        viewer_service.handle_view_operation(ViewOperationRequest(
            viewId=view.view_id, opType="rotate3d", actionType=action, **coords,
        ))
        return view.rotation_quaternion

    # A tap has no intervening movement and keeps the exact starting quaternion.
    assert point("start", 160) == origin
    assert point("end", 160) == origin
    assert point("start", 160) == origin
    rotated = point("move", 200)
    assert rotated != origin
    assert point("move", 160) == origin
    assert view.drag_origin_rotation_quaternion == origin
    assert point("move", 200) == rotated
    assert point("end", 200) == rotated

    # A later gesture owns the just-committed pose, not the first gesture's.
    assert point("start", 160) == rotated
    assert point("move", 140) != rotated
    assert point("end", 160) == rotated

    # Omitting the release position is different from returning to the origin.
    assert point("start", 160) == rotated
    last_move = point("move", 186)
    assert last_move != rotated
    viewer_service.handle_view_operation(ViewOperationRequest(
        viewId=view.view_id, opType="rotate3d", actionType="end",
    ))
    assert view.rotation_quaternion == last_move
    assert view.drag_origin_rotation_quaternion is None
