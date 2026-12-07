import asyncio
import io
from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.workspace import WORKSPACE_HEADER
from app.main import fastapi_app
from app.models.viewer import ViewRecord
from app.schemas.view import ViewExportOverlaysPayload, ViewImageResponse, ViewOperationRequest
from app.services.legacy_export_frames import ExportFrame, ExportFrameCache
from app.services.view_registry import view_registry
from app.services.viewer_operation_handlers import OperationRenderOutcome
from app.services.viewer_service import RenderedImageResult, viewer_service
from app.sockets import handlers, runtime
from tests.test_numeric_slice import create_view, volume_series


@pytest.fixture
def view():
    v = ViewRecord(str(uuid4()), "synthetic", "Stack", workspace_id="token-tests")
    view_registry._view_by_id[v.view_id] = v
    yield v
    if v in view_registry.list_all(v.workspace_id):
        view_registry.delete(v.view_id)


def render(view, color, fmt, **meta):
    image = Image.new("RGB", (96, 64), color)
    return RenderedImageResult(ViewImageResponse(
        viewId=view.view_id, imageFormat=fmt, slice_info={"current": 1, "total": 2},
        window_info={}, **meta,
    ), viewer_service._encode_image(image, fmt))


def publish(view, result, monkeypatch, *, direct=False, preview=False, mode="full", video=False):
    server = AsyncMock()
    hub = runtime.ViewSocketHub()
    hub.attach_server(server)
    hub.bind_view("sid", view.view_id)
    fmt = result.meta.image_format
    if direct:
        monkeypatch.setattr(handlers, "view_socket_hub", hub)
        asyncio.run(handlers._dispatch_operation_result(
            server, "sid", view, ViewOperationRequest(viewId=view.view_id, opType="scroll"),
            OperationRenderOutcome(primary_result=result, primary_image_format=fmt,
                                   primary_fast_preview=preview, primary_metadata_mode=mode)))
    else:
        monkeypatch.setattr(viewer_service, "render_view_by_id", lambda *a, **kw: result)
        monkeypatch.setattr(runtime.webrtc_3d_transport_manager, "get_active_sids",
                            lambda _, sids: sids if video else ())
        asyncio.run(hub._emit_render_message(view.view_id, runtime.RenderRequest(
            image_format=fmt, fast_preview=preview, fast_preview_full_resolution=preview, metadata_mode=mode)))
    return next(call.args[1][0] for call in server.emit.await_args_list if call.args[0] == "image_update")


def post(view, *, workspace=None, **fields):
    return TestClient(fastapi_app).post("/api/v1/view/export", headers={
        WORKSPACE_HEADER: workspace or view.workspace_id, "Origin": "http://localhost:5173",
    }, json={"viewId": view.view_id, "exportFormat": "png", **fields})


@pytest.mark.parametrize(("kind", "fmt", "direct"), [
    ("Stack", "png", True), ("COR", "webp", False), ("3D", "webp", False),
])
def test_delayed_export_is_bit_exact_to_published_still(view, monkeypatch, kind, fmt, direct):
    view.view_type = kind
    a = render(view, (17, 91, 212), fmt)
    payload = publish(view, a, monkeypatch, direct=direct, video=kind == "3D")
    token = payload["exportFrameToken"]
    if kind == "3D":
        assert payload["imageTransport"] == "webp-final"
    b = render(view, "red", fmt)
    assert publish(view, b, monkeypatch)["exportFrameToken"] != token
    monkeypatch.setattr(viewer_service, "_render_by_view_type", lambda *a, **kw: pytest.fail("live fallback"))
    response = post(view, exportFrameToken=token)
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(response.content)) as exported:
        assert exported.format == "PNG" and exported.size == (96, 64)
        assert exported.convert("RGB").tobytes() == bytes([17, 91, 212]) * (96 * 64)
    if fmt == "png":
        assert response.content == a.image_bytes


def test_overlay_selection_uses_rendered_freeform_annotation_and_corner(view, monkeypatch):
    points = [{"x": .1, "y": .2}, {"x": .6, "y": .2}, {"x": .3, "y": .8}]
    a = render(view, "black", "png", cornerInfo={"topLeft": ["A", "hidden"], "tags": {"series": ["Se: 1"]}},
               measurements=[dict(measurementId="roi", toolType="freeform", points=[],
                                  outlinePoints=points, labelLines=["ROI A"])],
               annotations=[dict(annotationId="mark", toolType="arrow", points=points[:2], text="A")])
    token = publish(view, a, monkeypatch)["exportFrameToken"]
    a.meta.measurements[0].outline_points.clear()
    a.meta.annotations[0].text = "B"
    a.meta.corner_info.top_left.clear()
    seen = []
    def draw(image, selected, *, frame_measurements):
        seen.append((selected, frame_measurements))
        return image
    monkeypatch.setattr(viewer_service, "_apply_export_overlays", draw)
    overlays = dict(measurements=[dict(measurementId="roi", toolType="freeform", points=[])],
                    annotations=[dict(annotationId="mark", toolType="arrow", points=[], text="wrong")],
                    cornerInfo={"bottomRight": ["Se: 1", "A"]})
    response = post(view, exportFrameToken=token, overlays=overlays)
    assert response.status_code == 200
    selected, captured = seen.pop()
    assert len(captured[0].outline_points) == 3 and captured[0].label_lines == ["ROI A"]
    assert selected.annotations[0].text == "A" and len(selected.annotations[0].points) == 2
    assert selected.corner_info.top_left == [] and selected.corner_info.bottom_right == ["Se: 1", "A"]
    overlays["measurements"][0]["measurementId"] = "unknown"
    assert post(view, exportFrameToken=token, overlays=overlays).status_code == 409


def test_presented_corners_are_all_burned_in_or_all_disabled(view, monkeypatch):
    base = Image.new("RGB", (640, 480), "black")
    a = replace(render(view, "black", "png", cornerInfo={"topLeft": ["Se: 1"]}),
                image_bytes=viewer_service._encode_image(base, "png"))
    token = publish(view, a, monkeypatch)["exportFrameToken"]
    b = publish(view, render(view, "red", "png", cornerInfo={"topLeft": ["Se: 2"]}), monkeypatch)
    corners = {"topLeft": ["Series: 1", "Chest / synthetic"], "topRight": ["Patient: test A", "Study A"],
               "bottomLeft": ["2 mm", "W: 400 L: 40", "Axial / S 10.0 mm"],
               "bottomRight": ["Zoom: 1.25x", "Rotation: 90", "Image: 1 / 2"]}
    def get(proof, info=corners):
        return post(view, exportFrameToken=token, overlays={"cornerInfo": info, "cornerInfoFrameToken": proof})

    expected = viewer_service._apply_export_overlays(base, ViewExportOverlaysPayload(cornerInfo=corners))
    response = get(token)
    assert response.status_code == 200
    assert Image.open(io.BytesIO(response.content)).convert("RGB").tobytes() == expected.tobytes()
    off = post(view, exportFrameToken=token, overlays={"cornerInfo": None})
    assert off.status_code == 200 and off.content == a.image_bytes
    assert get(b["exportFrameToken"]).status_code == 409
    assert get(None).status_code == 409
    assert post(view, overlays={"cornerInfo": corners, "cornerInfoFrameToken": token}).status_code == 422


@pytest.mark.parametrize("workspace_close", [True, False])
def test_scope_eviction_and_release_never_fall_back(view, monkeypatch, workspace_close):
    a = render(view, "black", "png")
    tokens = [publish(view, a, monkeypatch)["exportFrameToken"] for _ in range(4)]
    monkeypatch.setattr(viewer_service, "_render_by_view_type", lambda *a, **kw: pytest.fail("live fallback"))
    assert post(view, exportFrameToken=tokens[0]).status_code == 409
    assert post(view, exportFrameToken=tokens[-1], workspace="elsewhere").status_code == 409
    assert post(view, exportFrameToken=tokens[-1], viewId="other-view").status_code == 409
    assert post(view, exportFrameToken=tokens[-1], exportFormat="dicom").status_code == 422
    snapshot = dict(frameId="f", dataVersion="d", width=1, height=1)
    assert post(view, exportFrameToken=tokens[-1], clientSnapshot=snapshot).status_code == 422
    if workspace_close:
        view_registry.delete_workspace(view.workspace_id)
    else:
        view_registry.delete(view.view_id)
    assert post(view, exportFrameToken=tokens[-1]).status_code == 409
    assert "exportFrameToken" not in publish(view, a, monkeypatch)


@pytest.mark.parametrize(("fmt", "preview", "mode"), [
    ("jpeg", False, "full"), ("png", True, "full"), ("webp", False, "mpr-pixel-preview"),
])
def test_ineligible_frames_have_no_token(view, monkeypatch, fmt, preview, mode):
    payload = publish(view, render(view, "red", fmt), monkeypatch, preview=preview, mode=mode)
    assert "exportFrameToken" not in payload


def test_lossy_webp_and_auxiliary_layers_do_not_claim_lossless_base(view, monkeypatch):
    still = render(view, "red", "webp")
    lossy = viewer_service._encode_image(Image.new("RGB", (96, 64), "red"), "webp", fast_preview=True)
    assert "exportFrameToken" not in publish(view, replace(still, image_bytes=lossy), monkeypatch)
    assert "exportFrameToken" not in publish(view, replace(still, extra_image_bytes={"layer": b"x"}), monkeypatch)


def test_global_eviction_accounts_for_overlay_bytes_and_does_not_flush_on_oversize():
    cache = ExportFrameCache(max_bytes=11, max_entries=2)
    a, b, c = [ExportFrame(v, "png", b"1", b"234") for v in "abc"]
    old, kept, latest = (cache.put(frame) for frame in (a, b, c))
    assert set(cache.frames) == {kept, latest} and old not in cache.frames
    assert cache.put(replace(a, overlay_json=b"x" * 11)) is None
    assert set(cache.frames) == {kept, latest}
    big = cache.put(replace(a, overlay_json=b"x" * 9))
    assert set(cache.frames) == {big} and cache.used_bytes == 10
    cache.discard_view("a")
    assert cache.used_bytes == 0 and not cache.frames


def test_only_omission_retains_legacy_live_render(view, monkeypatch):
    calls = []
    def live(*args, **kwargs):
        calls.append(1)
        return render(view, "blue", "png")
    monkeypatch.setattr(viewer_service, "_render_by_view_type", live)
    assert post(view, exportFrameToken=None).status_code == 422
    assert post(view, exportFrameToken="").status_code == 422
    assert post(view, exportFrameToken="unknown").status_code == 409
    assert post(view).status_code == 200 and calls == [1]


@pytest.mark.parametrize("kind", ["Stack", "COR"])
def test_synthetic_ct_delayed_http_matches_original_socket_pixels(volume_series, kind):
    view = create_view(volume_series[0], kind)
    hub, server = runtime.ViewSocketHub(), AsyncMock()
    hub.attach_server(server)
    hub.bind_view("sid", view.view_id)

    def settled():
        asyncio.run(hub._emit_render_message(view.view_id, hub.make_render_request(view.view_id)))
        return next(call.args[1] for call in reversed(server.emit.await_args_list)
                    if call.args[0] == "image_update")

    def pixels(encoded):
        with Image.open(io.BytesIO(encoded)) as image:
            return image.convert("RGB").tobytes()

    try:
        meta, first = settled()
        view.window_width, view.window_center = 1, -1000
        _, second = settled()
        assert pixels(first) != pixels(second)
        saved = post(view, exportFrameToken=meta["exportFrameToken"])
        assert saved.status_code == 200 and pixels(saved.content) == pixels(first)
    finally:
        view_registry.delete(view.view_id)
