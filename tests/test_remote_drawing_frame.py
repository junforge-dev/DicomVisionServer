"""User gestures belong to the presented remote image, even during a resize or delayed render."""
import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import fastapi_app
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewOperationRequest, ViewSetSizeRequest
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service as service
from app.sockets import handlers
from app.sockets.runtime import ViewSocketHub
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


LINE = [{"x": .4, "y": .5}, {"x": .6, "y": .5}]
ROI = [{"x": .4, "y": .4}, {"x": .6, "y": .6}]
MTF = "/api/v1/view/mtf/analyze"
STALE = "displayed-frame-changed"


@pytest.fixture
def source(tmp_path):
    _clear_viewer_state()
    pixels = np.stack([np.full((128, 128), 20 + 100 * z, dtype=np.int16) for z in range(5)])
    pixels[:, 64, 64] = 1000 + 100 * np.arange(5)
    write_ct_series(tmp_path, pixels, spacing_zyx_mm=(1, 1, 1))
    yield series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_id
    _clear_viewer_state()


def resize(view, width, height):
    service.set_view_size(ViewSetSizeRequest(
        viewId=view.view_id, opType="setSize", size={"width": width, "height": height},
    ))


def present(view):
    return service.render_view_by_id(view.view_id, image_format="png").meta


def opened(source, kind="Stack"):
    view = create_view(source, kind)
    resize(view, 256, 256)
    return view, present(view)


def drawing(meta, op="measurement", name="record", action="end", **kwargs):
    return {
        "viewId": meta.view_id, "opType": op, "subOpType": "line" if op == "measurement" else "arrow",
        op + "Id": name, "actionType": action, "expectedFrameId": meta.frame_id,
        "points": LINE, "imageFormat": "png", **kwargs,
    }


def apply(data):
    return service.handle_view_operation(ViewOperationRequest(**data), defer_render=True)


def refused(data):
    with pytest.raises(HTTPException) as exc:
        apply(data)
    assert exc.value.status_code == 409 and exc.value.detail["code"] == STALE


@pytest.mark.parametrize("op", ["measurement", "annotation"])
@pytest.mark.parametrize("action", ["start", "move", "end", "delete"])
@pytest.mark.parametrize("kind", ["Stack", "AX", "COR", "SAG"])
def test_before_resized_bitmap_arrives_old_coordinates_cannot_be_applied(source, op, action, kind):
    view, frame = opened(source, kind)
    apply(drawing(frame, op))
    before = (tuple(view.measurements), tuple(view.annotations))
    resize(view, 384, 192)
    refused(drawing(frame, op, action=action))
    assert (tuple(view.measurements), tuple(view.annotations)) == before


@pytest.mark.parametrize("op", ["measurement", "annotation"])
@pytest.mark.parametrize("old_slice", [False, True])
def test_old_index_cannot_move_an_edit_onto_a_different_sop(source, op, old_slice):
    view, frame = opened(source)
    index = view.current_index
    view.current_index += 1
    now = present(view)
    assert now.frame_id != frame.frame_id
    refused(drawing(frame, op, **({"sliceIndex": index} if old_slice else {})))
    refused(drawing(now, op, sliceIndex=index))
    assert not view.measurements and not view.annotations
    apply(drawing(now, op, sliceIndex=view.current_index))
    record, = view.measurements + view.annotations
    assert record.slice_context.slice_index == view.current_index
    assert record.slice_context.sop_instance_uid == series_registry.get(source).instances[view.current_index].sop_instance_uid
    view.current_index = index
    refused(drawing(now, op, name="late-second"))
    assert len(view.measurements + view.annotations) == 1


@pytest.mark.parametrize("op", ["measurement", "annotation"])
def test_series_edit_can_retain_the_existing_anchor_but_not_an_invented_one(source, op):
    view, frame = opened(source)
    first = view.current_index
    apply(drawing(frame, op, scope="series", sliceIndex=first))
    view.current_index += 1
    current = present(view)
    refused(drawing(current, op, scope="series", sliceIndex=first + 2))
    apply(drawing(current, op, scope="series", sliceIndex=first,
                  points=[{"x": .3, "y": .5}, {"x": .7, "y": .5}]))
    item, = view.measurements + view.annotations
    assert item.scope == "series"
    assert item.points[1].x - item.points[0].x == pytest.approx(51.2)
    where = item.slice_context.slice_index
    assert item.slice_context.sop_instance_uid == series_registry.get(source).instances[where].sop_instance_uid
    if op == "annotation":
        assert where == first
    apply(drawing(current, op, action="delete"))
    assert not view.measurements and not view.annotations


@pytest.mark.parametrize("op", ["measurement", "annotation"])
def test_geometry_change_during_calculation_cannot_publish_partial_records(source, monkeypatch, op):
    view, frame = opened(source)
    original = getattr(service, "_handle_" + op)

    def change(stage, payload):
        result = original(stage, payload)
        view.rotation_degrees = 90
        return result

    monkeypatch.setattr(service, "_handle_" + op, change)
    refused(drawing(frame, op))
    assert not view.measurements and not view.annotations
    assert view.rotation_degrees == 90


@pytest.mark.parametrize("change", ["same-file", "reopen", "close", "flip", "window", "pan"])
def test_source_changes_during_a_gesture_are_not_allowed_to_replace_a_result(source, monkeypatch, change):
    view, frame = opened(source)
    apply(drawing(frame))
    before, = view.measurements
    original = service._handle_measurement

    def change_after_sample(stage, payload):
        result = original(stage, payload)
        path = series_registry.get(source).instances[view.current_index].path
        if change == "same-file":
            path.write_bytes(path.read_bytes() + b"XX")
        elif change == "reopen":
            series_registry.load_folder(LoadFolderRequest(folderPath=str(path.parent)))
        elif change == "close":
            view_registry.delete(view.view_id)
        elif change == "flip":
            view.hor_flip = True
        elif change == "window":
            view.window_width = 789
        else:
            view.offset_x += 25
        return result

    monkeypatch.setattr(service, "_handle_measurement", change_after_sample)
    refused(drawing(frame, points=ROI))
    assert view.measurements == [before]


@pytest.mark.parametrize("kind", ["Stack", "AX", "COR", "SAG"])
def test_multiple_moves_and_confirmed_ends_share_the_presented_identity(source, kind):
    view, frame = opened(source, kind)
    start = frame.frame_id
    for i in range(3):
        for action in ("start", "move", "move", "end"):
            result = apply(drawing(frame, name=str(i), action=action, interactionId=f"step-{i}"))
            if action != "end":
                assert result.draft_measurement["frameId"] == start
                assert result.draft_measurement["measurementId"] == str(i)
                assert result.draft_measurement["interactionId"] == f"step-{i}"
            assert len(view.measurements) == i + int(action == "end")
        frame = present(view)
        assert frame.frame_id == start
        assert frame.supports_frame_check
    apply(drawing(frame, name="1", action="delete"))
    assert [r.measurement_id for r in view.measurements] == ["0", "2"]


def test_legacy_request_keeps_its_response_and_numeric_and_displayed_identities_do_not_mix(source):
    view, frame = opened(source)
    old = drawing(frame, action="move")
    old.pop("expectedFrameId")
    assert "frameId" not in apply(old).draft_measurement
    apply({**old, "actionType": "end"})
    assert len(view.measurements) == 1
    numeric = dict(frameId="numeric", dataVersion="other", sliceIndex=0, navigationGeneration=3)
    for extra in ({"expectedFrameId": ""}, {"expectedFrameId": None}, {"expectedFrameId": "f" * 129},
                  {"numericSliceContext": numeric}, {"opType": "scroll"}, {"rotationDegrees": 90}):
        with pytest.raises(ValidationError):
            ViewOperationRequest(**{**drawing(frame), **extra})


def test_stale_gesture_rejection_is_reported_in_the_socket_ack_without_a_replacement_image(source, monkeypatch):
    view, frame = opened(source)
    server = AsyncMock()
    hub = ViewSocketHub()
    hub.attach_server(server)
    hub.bind_sid_workspace("sid", view.workspace_id)
    hub.bind_view("sid", view.view_id)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)

    async def run():
        async def send(data):
            return await handlers._handle_operation(server, "sid", data)

        ok = await send(drawing(frame))
        assert ok["ok"] and ok["frameId"] == frame.frame_id
        server.emit.reset_mock()
        resize(view, 192, 384)
        denied = await send(drawing(frame, action="delete"))
        assert not denied["ok"] and denied["code"] == STALE and "frameId" not in denied
        assert not any(c.args[0] == "image_update" for c in server.emit.await_args_list)
        assert len(view.measurements) == 1

    asyncio.run(run())


def mtf_request(frame, region):
    payload = {"viewId": frame.view_id, "viewportKey": "single", "points": ROI,
               "expectedFrameId": frame.frame_id}
    if region:
        payload.update(points=[], sourceSliceIndex=frame.slice_info.current,
                       sourceRegion={"sopInstanceUid": frame.mtf_plane.sop_instance_uid,
                                     "pixelCorners": [[51, 51], [76, 76]]})
    return payload


@pytest.mark.parametrize("region", [True, False])
def test_mtf_echoes_the_confirmed_display_and_refuses_a_different_slice_or_canvas(source, region):
    view, frame = opened(source)
    client = TestClient(fastapi_app)
    payload = mtf_request(frame, region)
    good = client.post(MTF, json=payload)
    assert good.status_code == 200 and good.json()["frameId"] == frame.frame_id
    assert good.json()["metrics"]["peakValue"] == 1000 + view.current_index * 100
    for invalid in (None, "", "f"*129):
        assert client.post(MTF, json={**payload, "expectedFrameId": invalid}).status_code == 422
    changed = client.post(MTF, json={**payload, "sourceSliceIndex": view.current_index + 1})
    assert changed.status_code == 409 and changed.json()["detail"]["code"] == STALE
    resize(view, 384, 192)
    stale = client.post(MTF, json=payload)
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == STALE
    payload.pop("expectedFrameId")
    legacy = client.post(MTF, json=payload)
    assert legacy.status_code == 200 and "frameId" not in legacy.json()


def test_mtf_does_not_return_a_late_answer_after_the_plane_changes(source, monkeypatch):
    view, frame = opened(source)
    original = service._resolve_measurement_source_context

    def change(snapshot):
        answer = original(snapshot)
        view.current_index += 1
        return answer

    monkeypatch.setattr(service, "_resolve_measurement_source_context", change)
    response = TestClient(fastapi_app).post(MTF, json=mtf_request(frame, False))
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == STALE


def test_nonintegral_preview_ratio_is_not_used_for_final_stack_measurements(source):
    view, _ = opened(source)
    resize(view, 357, 249)
    frame = present(view)
    apply(drawing(frame))
    assert view.measurements[0].metrics.length == pytest.approx(.2 * 357 * 128 / 249)
    result = present(view)
    assert result.measurements[0].points[0].x == pytest.approx(.4)
    assert result.measurements[0].points[1].x == pytest.approx(.6)


@pytest.mark.parametrize("kind", ["Stack", "AX", "COR", "SAG"])
@pytest.mark.parametrize("full_size", [False, True])
def test_neither_low_nor_full_resolution_preview_authorizes_writes(source, kind, full_size):
    view, final = opened(source, kind)
    preview = service.render_view_by_id(view.view_id, fast_preview=True, fast_preview_full_resolution=full_size).meta
    assert preview.frame_id != final.frame_id
    assert not preview.supports_frame_check
    refused(drawing(preview))
    assert not view.measurements
    apply(drawing(final))
    assert len(view.measurements) == 1
