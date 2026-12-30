"""A rendered window must not be discarded by the preceding pan or zoom."""
import asyncio

import pytest

from app.schemas.view import ViewCreateRequest
from app.services.view_registry import view_registry
from tests.test_fusion_drawing_frame import CT, MIP, OVERLAY, PET, pair
from tests.test_mpr_window_delivery import bind_panes
from tests.test_numeric_slice import create_view


@pytest.fixture
def fusion(monkeypatch, pair):
    return linked_views(monkeypatch, pair)


def linked_views(monkeypatch, pair):
    views = {}
    for kind in [CT, OVERLAY, PET, MIP]:
        req = ViewCreateRequest(seriesId=pair[0].series_id, secondarySeriesId=pair[1].series_id,
                                viewType=kind, viewGroupKey="window-delivery")
        view = view_registry.get(view_registry.create(req).view_id)
        view.width = view.height = 256
        view.view_group.fusion_pet_unit = "source"
        views[kind] = view
    return bind_panes(monkeypatch, views)


@pytest.mark.parametrize("preceding", ["pan", "zoom"])
@pytest.mark.parametrize("target", [CT, OVERLAY, PET, MIP, "Stack", "PET"])
def test_window_after_transform(monkeypatch, pair, preceding, target):
    if target in {"Stack", "PET"}:
        view = create_view(pair[int(target == "PET")].series_id, target)
        setup = bind_panes(monkeypatch, {target: view})
    else:
        setup = linked_views(monkeypatch, pair)
    views, _, send, frames, _ = setup

    async def run():
        for action, x in (("start", 0), ("move", 5), ("end", 9)):
            await send(target, preceding, action, x, -x)
        view = views[target]
        before = view.window_width, view.window_center
        await send(target, "window", "start", 0, 0)
        if target not in {"Stack", "PET"}:
            await send(target, preceding, "end", 175, -180, stale=True)
        await send(target, "window", "move", -3, 3)
        if target not in {"Stack", "PET"}:
            assert {f["interactionId"] for f in frames().values()} == {f"{target}-window"}
            assert all(f["fastPreview"] for f in frames().values())
        await send(target, "window", "end", -6, 6)
        after = view.window_width, view.window_center
        latest = frames()
        assert before != after
        assert set(latest) == {v.view_id for v in views.values()}
        assert {frame.get("interactionId") for frame in latest.values()} == {f"{target}-window"}
        assert not any(f.get("fastPreview") for f in latest.values())
        assert latest[view.view_id]["window_info"] == {"ww": after[0], "wl": after[1]}

    asyncio.run(run())


@pytest.mark.parametrize("source", [CT, OVERLAY])
def test_last_window_survives_an_immediately_queued_pan(fusion, source):
    views, _, send, frames, _ = fusion

    async def run():
        initial = views[CT].window_width
        await send(source, "window", "start", 0, 0)
        await send(source, "window", "end", 14, 4, enqueue_only=True)
        await send(OVERLAY, "pan", "start", 0, 0)
        await send(OVERLAY, "pan", "end", 3, 4)
        assert views[CT].window_width != initial
        assert frames()[views[CT].view_id]["window_info"]["ww"] == views[CT].window_width
        assert frames()[views[OVERLAY].view_id]["window_info"]["ww"] == views[CT].window_width
        previous = views[CT].window_width
        await send(source, "window", "end", 60, 60, stale=True)
        assert views[CT].window_width == previous

    asyncio.run(run())


@pytest.mark.parametrize("patient_space", [False, True])
def test_tagged_registration_after_transform_refreshes_all_linked_views(fusion, patient_space):
    views, _, send, frames, _ = fusion

    async def run():
        await send(CT, "pan", "start", 0, 0)
        await send(CT, "pan", "end", 4, 6)
        revision = views[OVERLAY].view_group.fusion_revision
        for action, x in (("start", 0), ("move", 4), ("end", 8)):
            options = {}
            if patient_space:
                options = dict(coordinateSpace="patient-lps", expectedFusionRevision=revision,
                               patientAnchor=[24, 24, 8], patientPivot=[32, 32, 8], patientPoint=[24+x, 24-x, 8])
            await send(OVERLAY, "fusionRegistration", action, x, -x, subOpType="translate", **options)
        assert views[OVERLAY].view_group.fusion_registration.translate_row_mm != 0
        assert {f["interactionId"] for f in frames().values()} == {f"{OVERLAY}-fusionRegistration"}

    asyncio.run(run())


@pytest.mark.parametrize("target", [OVERLAY, MIP])
@pytest.mark.parametrize("style", ["coalesced", "moved", "legacy"])
def test_pan_uses_authoritative_displacement_on_release(fusion, target, style):
    views, _, send, _, _ = fusion
    original = {k: (v.offset_x, v.offset_y) for k, v in views.items()}

    async def run():
        options = {"interactionId": None} if style == "legacy" else {}
        await send(target, "pan", "start", 0, 0, **options)
        await send(target, "pan", "move", 2, 4, enqueue_only=style != "moved", **options)
        await send(target, "pan", "end", 17, -12, **options)
        for kind, view in views.items():
            dx, dy = (2, 4) if style == "legacy" else (17, -12)
            if (kind == MIP) != (target == MIP):
                dx = dy = 0
            before_x, before_y = original[kind]
            assert (view.offset_x, view.offset_y) == pytest.approx((before_x + dx, before_y + dy))
            assert view.drag_origin_offset_x is None and view.drag_origin_offset_y is None

    asyncio.run(run())


def test_pointer_down_in_another_pane_cannot_hide_a_completed_window(fusion):
    views, _, send, frames, _ = fusion

    async def run():
        await send(CT, "window", "start", 0, 0)
        await send(CT, "window", "end", 18, -8, enqueue_only=True)
        await send(OVERLAY, "zoom", "start", 0, 0)
        assert set(frames()) == {view.view_id for view in views.values()}
        assert {f["interactionId"] for f in frames().values()} == {f"{CT}-window"}
        assert frames()[views[CT].view_id]["window_info"]["ww"] == views[CT].window_width
        await send(CT, "window", "move", 600, 800, stale=True)

    asyncio.run(run())
