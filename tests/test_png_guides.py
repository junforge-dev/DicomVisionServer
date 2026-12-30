import base64
import io
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from app.schemas.slice import SliceRequest
from app.schemas.view import PngGuides
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from tests.test_export_frame_token import post, publish, render, view
from tests.test_numeric_slice import create_view, volume_series


ACK = "X-DicomVision-Png-Guides"
SIZE = (256, 128)


def label(text="LPH", **changes):
    return dict(text=text, x=.25, y=.25, fontSize=.125, color="#44ee11") | changes


def mark(**changes):
    return dict(x=.125, y=.75, width=.5, height=2/128, color="#ff1155") | changes


def guides(**changes):
    return dict(directions=[label()], scale=dict(label=label("250 μm", x=.5, y=.5, color="#00bbff"),
                                                marks=[mark(), mark(width=1/256, y=.6875, height=.0625)])) | changes


def bitmap(response):
    assert response.status_code == 200, response.text[:160] if response.status_code != 200 else ""
    return Image.open(io.BytesIO(response.content)).convert("RGB")


@pytest.fixture
def frozen(view, monkeypatch):
    data = viewer_service._encode_image(Image.new("RGB", SIZE, "#484848"), "png")
    frame = replace(render(view, "gray", "png"), image_bytes=data)
    return publish(view, frame, monkeypatch)["exportFrameToken"], data


def check_layout(image):
    rgb = np.asarray(image)
    r, g, b = rgb.astype(int).transpose(2, 0, 1)
    for color, ink, center in [
        ([68, 238, 17], (g - r > 16) & (g - b > 16), (64, 32)),
        ([0, 187, 255], (b - r > 16) & (g - r > 16), (128, 64)),
    ]:
        assert np.any(np.all(rgb == color, axis=-1))
        yy, xx = np.where(ink)
        assert (xx.min()+xx.max())/2 == pytest.approx(center[0], abs=2)
        assert (yy.min()+yy.max())/2 == pytest.approx(center[1], abs=2)
    marks = np.all(rgb == [255, 17, 85], axis=-1)
    expected = np.zeros(marks.shape, dtype=bool)
    expected[96:98, 32:160] = True
    expected[88:96, 32] = True
    np.testing.assert_array_equal(marks, expected)


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
@pytest.mark.parametrize("color,outline", [
    ("#ffffff", (0, 0, 0)), ("#000000", (255, 255, 255)),
    ("#f8fafc", (0, 0, 0)), ("#224466", (255, 255, 255)),
])
def test_ruler_keeps_contrast_over_matching_pixels_without_covering_marks(mode, color, outline):
    # Two touching strokes and two clipped image edges. A late outline
    # must not cut a hole into the baseline that was drawn first.
    rulers = PngGuides.model_validate({
        "scale": {"label": label("20 mm", x=.5, y=.25, fontSize=11 / 128, color=color),
                  "marks": [mark(x=0, y=126 / 128, height=2 / 128, color=color),
                            mark(x=.25, y=116 / 128, width=2 / 256, height=12 / 128, color=color)]}
    })
    with Image.new(mode, SIZE, color) as source, viewer_service._draw_png_guides(source, rulers) as image:
        assert source.mode == image.mode == mode
        assert image.getpixel((64, 127)) == source.getpixel((64, 127))
        # Compare all lower rows against the original and a one-pixel halo.
        expected = np.asarray(source).copy()
        expected[125:128, 0:129, :3] = outline
        expected[115:128, 63:67, :3] = outline
        expected[126:128, :128] = np.asarray(source)[126:128, :128]
        expected[116:128, 64:66] = np.asarray(source)[116:128, 64:66]
        np.testing.assert_array_equal(np.asarray(image)[64:], expected[64:])
        assert source.getpixel((63, 116))[:3] == tuple(bytes.fromhex(color[1:]))


def test_scale_contrast_is_bounded_and_follows_asset_pixel_density():
    def render(font_size):
        guides = PngGuides.model_validate({
            "scale": {"label": label("1", x=.5, y=.125, fontSize=font_size, color="#ff0000"),
                      "marks": [mark(color="#ffffff")]}
        })
        with Image.new("RGB", SIZE, "#333333") as image, viewer_service._draw_png_guides(image, guides) as drawn:
            return np.asarray(drawn)[85:110].copy()

    for size, radius in [(11, 1), (22, 2), (33, 3), (99, 6)]:
        data = render(size / 128)
        expected = np.full_like(data, 51)
        expected[11-radius:13+radius, 32-radius:160+radius] = 0
        expected[11:13, 32:160] = 255
        np.testing.assert_array_equal(data, expected)


def test_frozen_labels_calibrated_marks_and_ack_before_resize(view, frozen):
    token, original = frozen
    args = dict(exportFrameToken=token, pngGuides=guides(frameToken=token))
    response = post(view, **args)
    native = bitmap(response)
    check_layout(native)
    assert response.headers[ACK] == "1" and ACK.lower() in response.headers["access-control-expose-headers"].lower()
    resized = bitmap(post(view, **args, pngLongEdge=512))
    assert resized.tobytes() == native.resize((512, 256), Image.Resampling.BILINEAR).tobytes()
    old = post(view, exportFrameToken=token)
    assert old.content == original and ACK not in old.headers


def test_numeric_uses_confirmed_snapshot_not_live_geometry(volume_series):
    v = create_view(volume_series[0], "Stack")
    frame = request_slice(viewer_service, SliceRequest(viewId=v.view_id, sliceIndex=1), v.workspace_id)
    data = viewer_service._encode_image(Image.new("RGB", SIZE, "#484848"), "png")
    snap = dict(frameId=frame.header.frame_id, dataVersion=frame.header.data_version, sliceIndex=1,
                width=SIZE[0], height=SIZE[1], imagePng=base64.b64encode(data).decode())
    for proof in ({}, {"frameToken": frame.header.frame_id}):
        result = post(v, clientSnapshot=snap, pngGuides=guides(**proof))
        check_layout(bitmap(result))
        assert result.headers[ACK] == "1"
    for snapshot, g in [({**snap, "frameId": "old"}, guides()), (snap, guides(frameToken="other"))]:
        response = post(v, clientSnapshot=snapshot, pngGuides=g)
        assert response.status_code == 409 and ACK not in response.headers


def test_guides_need_the_matching_frozen_token_or_numeric_snapshot(view, frozen, monkeypatch):
    token, _ = frozen
    monkeypatch.setattr(viewer_service, "_render_by_view_type", lambda *a, **kw: pytest.fail("live fallback"))
    for args, status in [
        ({}, 422),
        ({"exportFrameToken": token}, 409),
        ({"exportFrameToken": token, "pngGuides": guides(frameToken="stale")}, 409),
        ({"exportFrameToken": "expired", "pngGuides": guides(frameToken="expired")}, 409),
        *[({"exportFormat": fmt}, 422) for fmt in ("dicom", "dicom-sr", "dicom-gsps")],
    ]:
        response = post(view, **({"pngGuides": guides()} | args))
        assert response.status_code == status and ACK not in response.headers


@pytest.mark.parametrize("invalid", [
    {"directions": [label()] * 5},
    {"scale": {"label": label("1 cm"), "marks": [mark()] * 13}},
    {"scale": {"label": label("1 cm"), "marks": [mark(x=.8)]}},
    {"scale": {"label": label("1 cm"), "marks": [mark(width=0)]}},
    {"directions": [label("A\nP")]}, {"directions": [label(" ")]},
    {"directions": [label("A" * 33)]}, {"directions": [label(x="0.25")]},
    {"directions": [label(y=True)]}, {"directions": [label(x=-.01)]},
    {"directions": [label(fontSize=0)]}, {"directions": [label(fontSize=1.1)]},
    {"directions": [label(color="red")]}, {"directions": [label(color="#112233ff")]},
    {"directions": [label(unexpected=1)]},
])
def test_invalid_guides_are_not_acknowledged(view, frozen, invalid):
    response = post(view, exportFrameToken=frozen[0], pngGuides={"frameToken": frozen[0], **invalid})
    assert response.status_code == 422 and ACK not in response.headers
