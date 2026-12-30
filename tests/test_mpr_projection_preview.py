"""MIP gesture previews must not claim the terminal setting on a numeric subscriber."""
import asyncio

import pytest

from app.sockets import handlers
from app.sockets.runtime import RenderRequest, ViewSocketHub
from tests.test_mpr_projection_delivery import _config, _drain
from tests.test_mpr_window_delivery import mpr  # noqa: F401
from tests.test_numeric_slice import volume_series  # noqa: F401


def _messages(hub, name, sid):
    return [args[1][0] for args, kwargs in hub._server.emit.await_args_list
            if args[0] == name and kwargs.get("to") == sid]


def test_coalescing_keeps_the_intent_of_the_selected_pixels_only():
    preview = RenderRequest(image_format="jpeg", fast_preview=True, mpr_revision=3, mip_preview=True)
    earlier = RenderRequest(mpr_revision=2)
    settled = RenderRequest(mpr_revision=4)
    assert ViewSocketHub._merge_render_request(earlier, preview).mip_preview
    assert not ViewSocketHub._merge_render_request(preview, settled).mip_preview
    assert not ViewSocketHub._merge_render_request(settled, preview).mip_preview


def test_numeric_slab_move_without_an_interaction_id_carries_the_same_intent_as_a_still(mpr):
    views, hub, _, _, tasks = mpr
    ax = views["AX"]
    hub.bind_sid_workspace("bitmap", ax.workspace_id)
    for view in views.values():
        hub.set_slice_transport("reader", view.view_id, True)
        hub.bind_view("bitmap", view.view_id)

    async def run():
        for action, mm in (("move", 17), ("move", 14), ("end", 10)):
            hub._server.emit.reset_mock()
            result = await handlers._handle_operation(hub._server, "reader", _config(ax, mm, action))
            assert result["ok"]
            await _drain(ax, hub, tasks)
            numbers = {h["viewId"]: h["metadata"] for h in _messages(hub, "slice_result", "reader")}
            stills = {h["viewId"]: h for h in _messages(hub, "image_update", "bitmap")}
            assert set(numbers) == set(stills) == {view.view_id for view in views.values()}
            for view_id, numeric in numbers.items():
                still = stills[view_id]
                assert numeric["mprRevision"] == still["mprRevision"] == ax.view_group.mpr_revision
                assert numeric["projection"] == {"algorithm": "maximum", "thickness": mm}
                assert numeric["mprMipConfig"] == still["mprMipConfig"]
                # Neither flag can distinguish a settled idless frame from its previews.
                assert numeric["mprBatchId"] is None
                assert numeric["mprBatchFinal"] is False
                if action == "move":
                    assert numeric.get("renderIntent") == still["renderIntent"] == "geometry-preview"
                else:
                    assert still["renderIntent"] == "full"
                    assert "renderIntent" not in numeric

    asyncio.run(run())


@pytest.mark.parametrize("op", ["pan", "zoom", "window"])
def test_unrelated_numeric_drags_remain_unchanged_even_while_a_slab_is_enabled(mpr, op):
    views, hub, send, _, _ = mpr
    for view in views.values():
        hub.set_slice_transport("reader", view.view_id, True)
    views["AX"].view_group.mpr_mip.enabled = True

    async def run():
        await send("AX", op, "start", 0, 0)
        await send("AX", op, "move", 8, 6)
        previews = _messages(hub, "slice_result", "reader")
        assert previews
        assert all("renderIntent" not in h["metadata"] for h in previews)
        hub._server.emit.reset_mock()
        await send("AX", op, "end", 16, 10)
        settled = _messages(hub, "slice_result", "reader")
        assert settled
        assert all("renderIntent" not in h["metadata"] for h in settled)

    asyncio.run(run())
