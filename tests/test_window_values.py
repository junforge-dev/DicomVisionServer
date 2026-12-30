"""Validate remote window commands before updating any plane or coalescing a drag."""
import asyncio
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.schemas.view import ViewOperationRequest
from app.services.viewer_service import viewer_service
from app.sockets import handlers
from app.sockets.runtime import ViewSocketHub
from tests.test_fusion_registration_source import _export, clean  # noqa: F401
from tests.test_numeric_slice import create_view


@pytest.mark.parametrize("fields", [
    dict(ww=-10, wl=-2.5), dict(ww=0), dict(ww=float("nan")), dict(ww="Infinity"),
    dict(wl=float("-inf")), dict(ww=.1, wl="NaN"), dict(x="NaN", actionType="move"),
    dict(y=float("inf"), actionType="end"), dict(ww=-1, subOpType="restoreSourceWindow"),
])
def test_invalid_window_is_not_a_view_operation(fields):
    with pytest.raises(ValidationError):
        ViewOperationRequest(viewId="v", opType="window", **fields)


@pytest.mark.parametrize("kind", ["Stack", "AX", "FusionOverlayAxial"])
def test_rejected_window_keeps_the_visible_group_and_allows_retry(monkeypatch, tmp_path, kind):
    fusion, _ = _export(tmp_path)
    view = fusion if kind == "FusionOverlayAxial" else create_view(fusion.series_id, kind)
    views = [view]
    if kind == "AX":
        views.extend(create_view(fusion.series_id, other) for other in ("COR", "SAG"))
    for item in views:
        item.width, item.height = 160, 120
        viewer_service.snapshot_view_by_id_for_render(item.view_id)

    async def run():
        server = AsyncMock()
        hub = ViewSocketHub()
        hub.attach_server(server)
        hub.bind_sid_workspace("sid", view.workspace_id)
        for item in views:
            hub.bind_view("sid", item.view_id)
            hub.set_slice_transport("sid", item.view_id, True)
        monkeypatch.setattr(handlers, "view_socket_hub", hub)

        async def send(**fields):
            return await handlers._handle_operation(server, "sid", dict(viewId=view.view_id, opType="window", **fields))

        assert (await send(ww=1500, wl=-600))["ok"]
        original = [viewer_service.render_view_by_id(item.view_id, image_format="png") for item in views]
        server.emit.reset_mock()
        for invalid in [dict(ww=-10, wl=-2.5), dict(ww=0), dict(wl="NaN"), dict(ww="Infinity"),
                        dict(ww=30, wl="-Infinity"), dict(x="NaN", actionType="move"),
                        dict(y=float("inf"), actionType="start"), dict(ww=-1, subOpType="restoreSourceWindow")]:
            assert await send(**invalid) == {"ok": False, "code": "invalid-window"}
        server.emit.assert_not_called()
        for item, before in zip(views, original, strict=True):
            after = viewer_service.render_view_by_id(item.view_id, image_format="png")
            assert after.image_bytes == before.image_bytes
            assert after.meta.frame_id == before.meta.frame_id
            assert (item.window_width, item.window_center) == (1500, -600)
        assert (await send(ww=.0147, wl=-2.5))["ok"]
        assert all((item.window_width, item.window_center) == (.0147, -2.5) for item in views)
        assert (await send(subOpType="restoreSourceWindow", ww=.125, wl=0))["ok"]
        assert all((item.window_width, item.window_center) == (.125, 0) for item in views)
        assert (await send(ww=400))["ok"] and (await send(wl=-40))["ok"]
        assert all((item.window_width, item.window_center) == (400, -40) for item in views)

    asyncio.run(run())


def test_fusion_ct_window_drag_cannot_cross_zero(tmp_path):
    view, _ = _export(tmp_path)
    view.width, view.height = 160, 120
    viewer_service.snapshot_view_by_id_for_render(view.view_id)
    for fields in [dict(ww=25, wl=0), dict(actionType="start"),
                   dict(actionType="move", x=-1000, y=20), dict(actionType="end")]:
        viewer_service.handle_view_operation(
            ViewOperationRequest(viewId=view.view_id, opType="window", **fields), defer_render=True,
        )
    assert view.window_width == 1
    assert view.window_center < 0
