"""A PET unit change is one publication across an MPR group, including ROI statistics."""
import asyncio
from threading import Event
from unittest.mock import AsyncMock

import numpy as np
import pytest

from app.sockets import handlers
from tests.test_mpr_intensity import clean, command, frame, register
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import apply, present, service


def panes(tmp_path):
    series, volume = register(tmp_path, "PT")
    views = [create_view(series.series_id, mode) for mode in ("AX", "COR", "SAG")]
    for view in views:
        frame(view)
    data = command(views[0], {"thresholdMode": "absolute", "thresholdValue": .9})
    data["mprSegmentationConfig"]["voiSpheres"] = [
        {"id": "ball", "centerWorld": [10, 8, 6], "radiusMm": 1}
    ]
    apply(data)
    return views, volume


def observed(view):
    meta = frame(view)
    config = meta["mprSegmentationConfig"]
    region = config["thresholdRegions"][0]
    stats = region["stats"]
    return (meta["petInfo"]["petUnit"], config["intensityContext"]["unit"],
            stats["intensityContext"]["unit"], config["voiSpheres"][0]["stats"]["intensityContext"]["unit"],
            region["thresholdValue"], stats["valueMean"], stats["sampleCount"])


def test_switch_does_not_publish_new_unit_on_old_measurements(tmp_path, monkeypatch):
    views, volume = panes(tmp_path)
    before = [observed(view) for view in views]
    assert before[0][:4] == ("SUVbw",) * 4 and before[0] == before[1] == before[2]
    probe = []
    refresh = service._refresh_mpr_segmentation_stats

    def sample_while_calculating(*args, **kwargs):
        # Pause at the costly part without introducing any scheduler dependence.
        probe.extend(observed(view) for view in views)
        return refresh(*args, **kwargs)

    with monkeypatch.context() as local:
        local.setattr(service, "_refresh_mpr_segmentation_stats", sample_while_calculating)
        result = apply(dict(viewId=views[0].view_id, opType="petConfig", petUnit="kBqml"))
    assert probe == before
    assert set(result.broadcast_view_ids) == {v.view_id for v in views}
    for view in views:
        after = observed(view)
        assert after[:4] == ("kBqml",) * 4
        assert after[6] == before[0][6] > 0
        source = volume / 1000
        assert after[5] == pytest.approx(source[source > after[4]].mean())
        bitmap = present(view).mpr_segmentation_config.threshold_regions[0]
        assert bitmap.stats.value_mean == pytest.approx(after[5])
        assert bitmap.stats.intensity_context.unit == "kBqml"
    apply(dict(viewId=views[-1].view_id, opType="petConfig", petUnit="SUVbw"))
    for view in views:
        restored = observed(view)
        assert restored[:4] == before[0][:4]
        np.testing.assert_allclose(restored[4:], before[0][4:], rtol=1e-6)


def test_parallel_pane_switches_are_ordered_and_queued_edits_use_result(tmp_path, monkeypatch):
    views, _ = panes(tmp_path)
    server = AsyncMock()
    entered, release = Event(), Event()
    advance, calls = service.handle_view_operation, []

    def handle(payload, *args, **kwargs):
        calls.append(payload.pet_unit or payload.op_type)
        if payload.pet_unit == "kBqml" and not entered.is_set():
            entered.set()
            assert release.wait(5)
        return advance(payload, *args, **kwargs)

    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: views[0].workspace_id)
    monkeypatch.setattr(service, "handle_view_operation", handle)
    broadcasts = []

    async def dispatch(server, sid, view, payload, outcome):
        if outcome.broadcast_view_ids:
            broadcasts.append(observed(view))
        return {"ok": True}

    monkeypatch.setattr(handlers, "_dispatch_operation_result", dispatch)
    old = command(views[0], {"thresholdValue": .9}, {"unit": "SUVbw"})
    new = command(views[0], {"thresholdValue": 1.3}, {"unit": "kBqml"})
    for edit in (old, new):
        edit["mprSegmentationConfig"]["voiSpheres"] = [
            {"id": "ball", "centerWorld": [10, 8, 6], "radiusMm": 1}
        ]

    async def switch():
        def start(data):
            return asyncio.create_task(handlers._handle_operation(server, "sid", data))

        def change(view):
            return start(dict(viewId=view.view_id, opType="petConfig", petUnit="kBqml"))

        first = change(views[0])
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            rest = [change(v) for v in views[1:]]
            late, fresh = start(old), start(new)
            await asyncio.sleep(0)
        finally:
            release.set()
        replies = await asyncio.gather(first, *rest, late, fresh)
        assert [reply["ok"] for reply in replies] == [True, True, True, False, True]
        assert replies[3]["code"] == "segmentation-intensity-mismatch"

    asyncio.run(switch())
    assert [entry[:4] for entry in broadcasts] == [("kBqml",) * 4] * 2
    assert calls[:3] == ["kBqml"] * 3
    assert broadcasts[-1][4] == 1.3
    assert [observed(v)[4] for v in views] == [1.3] * 3
    server.emit.assert_not_called()
