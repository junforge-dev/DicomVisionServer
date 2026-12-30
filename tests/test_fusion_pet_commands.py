"""Upper-only PET edits keep the displayed zero baseline, even at the smallest tick."""
import asyncio
from threading import Event
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.sockets import handlers
from app.sockets.runtime import ViewSocketHub
from tests.test_fusion_drawing_frame import OVERLAY, PET, opened, pair  # noqa: F401
from tests.test_fusion_link import sample
from tests.test_remote_drawing_frame import apply, present, service
from tests.test_socket_handlers import _wait_for


@pytest.mark.parametrize("first, second, expected", [
    (6.25, 2e-7, 1e-6),       # A legacy input below the manual minimum.
    (1e-6, 1.5e-6, 1.5e-6),   # Half the window width is a meaningful adjustment.
    (0.000284, 0.0002845, 0.0002845),
])
def test_manual_fusion_upper_reaches_both_renderers(pair, first, second, expected):
    view, _ = opened(pair, OVERLAY)
    for high in (first, second):
        apply(dict(viewId=view.view_id, opType="fusionConfig", fusionPetWindowMin=0., fusionPetWindowMax=high))
    for data in (present(view).model_dump(by_alias=True), sample(view).header.metadata):
        for field in ("fusionInfo", "petInfo"):
            assert data[field]["petWindowMin"] == 0.
            assert data[field]["petWindowMax"] == expected


def test_fusion_control_and_display_limits_use_the_same_new_scale(pair):
    view, _ = opened(pair, OVERLAY)

    def edit(**kwargs):
        apply(dict(viewId=view.view_id, opType="fusionConfig", **kwargs))
        return present(view).pet_info

    edit(fusionPetControlWindowMax=1.)
    info = edit(fusionPetControlWindowMax=5., fusionPetWindowMin=0., fusionPetWindowMax=3.75)
    assert (info.pet_window_min, info.pet_window_max, info.control_window_max) == (0., 3.75, 5.)
    for requested in (2e-7, 1.5e-6):
        expected = max(requested, 1e-6)
        info = edit(fusionPetControlWindowMax=requested, fusionPetWindowMax=requested)
        assert (info.pet_window_min, info.pet_window_max, info.control_window_max) == (0., expected, expected)


@pytest.mark.parametrize("bad_control", [0., -1., float("inf")])
def test_invalid_control_does_not_partially_change_the_fusion_view(pair, bad_control):
    view, before = opened(pair, OVERLAY)
    with pytest.raises(HTTPException) as error:
        apply(dict(viewId=view.view_id, opType="fusionConfig", fusionAlpha=.145, fusionPetWindowMax=2.,
                   fusionPetControlWindowMax=bad_control))
    assert error.value.status_code == 400
    after = present(view)
    assert after.fusion_info == before.fusion_info
    assert after.pet_info == before.pet_info


@pytest.mark.parametrize("next_edit", ["unit", "range"])
def test_slow_pet_unit_conversion_cannot_replace_a_newer_edit_from_a_linked_pane(pair, monkeypatch, next_edit):
    overlay, _ = opened(pair, OVERLAY)
    pet, _ = opened(pair, PET)
    assert overlay.view_group is pet.view_group
    server = AsyncMock()
    hub = ViewSocketHub()
    hub.attach_server(server)
    hub.bind_sid_workspace("sid", overlay.workspace_id)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)
    entered, release = Event(), Event()
    original = service.handle_view_operation
    calls = []

    def hold(payload, *args, **kwargs):
        calls.append(payload.view_id)
        if payload.fusion_pet_unit == "kBqml":
            entered.set()
            assert release.wait(5)
        return original(payload, *args, **kwargs)

    monkeypatch.setattr(service, "handle_view_operation", hold)

    async def run():
        def send(view, **kwargs):
            data = dict(viewId=view.view_id, opType="fusionConfig", **kwargs)
            return asyncio.create_task(handlers._handle_operation(server, "sid", data))

        first = send(overlay, fusionPetUnit="kBqml")
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            last = send(pet, fusionPetUnit="source") if next_edit == "unit" else send(pet, fusionPetWindowMax=1.625)
            await _wait_for(lambda: len(calls) > 1 or any(
                item.payload.view_id == pet.view_id
                for state in handlers._mpr_operation_queues.values() for item in state.completed
            ))
        finally:
            release.set()
        replies = await asyncio.gather(first, last)
        assert all(reply["ok"] for reply in replies)

    asyncio.run(run())
    for view in (overlay, pet):
        info = present(view).fusion_info
        assert info.pet_unit == ("source" if next_edit == "unit" else "kBqml")
        if next_edit == "range":
            assert info.pet_window_max == 1.625
