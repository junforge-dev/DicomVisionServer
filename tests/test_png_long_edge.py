import base64
import io
from dataclasses import replace
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from app.schemas.slice import SliceRequest
from app.services.slice_service import request_slice
from app.services.viewer import export as export_module
from app.services.viewer_service import viewer_service
from tests.test_export_frame_token import post, publish, render, view
from tests.test_numeric_slice import create_view, volume_series


def raster(data):
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "PNG"
        return image.convert("RGB")


@pytest.mark.parametrize("value", [511, 8193, 0, -1, "512", True, False, 512.0, 512.1, [], {}])
def test_invalid_size_rejected_before_view_lookup(view, value):
    response = post(view, viewId="missing", pngLongEdge=value)
    assert response.status_code == 422


@pytest.mark.parametrize("fmt", ["dicom", "dicom-sr", "dicom-gsps"])
def test_size_is_png_only_but_null_means_no_size(view, fmt):
    assert post(view, viewId="missing", exportFormat=fmt, pngLongEdge=512).status_code == 422
    assert post(view, viewId="missing", exportFormat=fmt, pngLongEdge=None).status_code == 404


def assert_after_composition(native, sized, size):
    assert native.status_code == sized.status_code == 200
    assert sized.headers["content-disposition"] == native.headers["content-disposition"]
    output = raster(sized.content)
    assert output.size == size
    composed = raster(native.content)
    if max(size) > max(composed.size):
        expected = composed.resize(size, Image.Resampling.BILINEAR)
    else:
        expected = av.VideoFrame.from_image(composed).reformat(*size, interpolation="AREA").to_image()
    assert output.tobytes() == expected.tobytes()


def publish_pattern(view, monkeypatch, pattern, edge):
    bitmap = viewer_service._encode_image(Image.fromarray(pattern).convert("RGB"), "png")
    still = replace(render(view, "white", "png"), image_bytes=bitmap)
    token = publish(view, still, monkeypatch)["exportFrameToken"]
    result = post(view, exportFrameToken=token, pngLongEdge=edge)
    assert result.status_code == 200
    return np.asarray(raster(result.content), dtype=np.int16)


@pytest.mark.parametrize(("key", "w", "h"), [("landscape", 823, 607), ("portrait", 607, 823)])
def test_rgb_shrink_against_opaque_qt_quick_capture(view, monkeypatch, key, w, h):
    y, x = np.indices((h, w))
    rgb = np.stack([(19*x + 11*y) % 256, (x//4 % 2)*140 + 72, (7*x + y) % 256], axis=2).astype("uint8")
    actual = publish_pattern(view, monkeypatch, rgb, 512).transpose(2, 0, 1)
    with np.load(Path(__file__).with_name("fixtures") / "qt_rgb32_smooth.npz", allow_pickle=False) as oracle:
        expected = oracle[key]
    assert actual.shape == expected.shape
    error = np.abs(actual - expected)
    for channel, delta in zip("RGB", error, strict=True):
        assert delta.max() <= 1, (channel, delta.max(), np.percentile(delta, 99))
        assert delta.mean() <= 0.55, (channel, delta.mean())


def test_fourfold_enlargement_does_not_invent_contrast(view, monkeypatch):
    pattern = np.tile([64, 64, 64, 192, 192, 192] * 22, (3, 1)).astype("uint8")
    out = publish_pattern(view, monkeypatch, pattern, 528)[:, :, 0]
    assert out.shape == (12, 528)
    assert (out.min(), out.max()) == (64, 192)
    # Measured Qt 6.11.1 RGB32, at the first low-to-high edge.
    np.testing.assert_array_equal(out[0, 8:16], [64, 64, 80, 112, 144, 176, 192, 192])


@pytest.mark.parametrize("portrait", [False, True])
def test_fractional_reduction_shares_thin_mark_between_pixels(view, monkeypatch, portrait):
    # One bright source pixel straddles two 2.5-pixel output footprints.
    pattern = np.tile([0, 0, 255, 0, 0] * 256, (20, 1)).astype("uint8")
    out = publish_pattern(view, monkeypatch, pattern.T.copy() if portrait else pattern, 512)[:, :, 0]
    if portrait:
        out = out.T
    assert out.shape == (8, 512)
    qt = np.tile([50, 51] * 256, (8, 1))  # Qt RGB32 fixed-point averaging.
    np.testing.assert_allclose(out, qt, rtol=0, atol=1)


@pytest.mark.parametrize(("kind", "fmt", "shape", "edge", "expected"), [
    ("3D", "webp", (1024, 321), 512, (512, 160)),
    ("Stack", "png", (5, 7), 512, (365, 512)),
    ("COR", "png", (1, 4097), 512, (1, 512)),
    ("3D", "png", (8, 1), 8192, (8192, 1024)),
    ("Stack", "png", (1024, 1023), 768, (768, 768)),
    ("Stack", "png", (1023, 1024), 768, (767, 768)),
])
def test_frozen_still_proportional_size(view, monkeypatch, kind, fmt, shape, edge, expected):
    view.view_type = kind
    source = viewer_service._encode_image(Image.new("RGB", shape, "navy"), fmt)
    still = replace(render(view, "white", fmt, cornerInfo={"topLeft": ["Frozen A"]}), image_bytes=source)
    meta = publish(view, still, monkeypatch, video=kind == "3D")
    args = dict(exportFrameToken=meta["exportFrameToken"], overlays={"cornerInfo": {"topLeft": ["Frozen A"]}})
    if min(shape) < 10:
        # A label cannot fit the native raster. Upscaling is applied after composition.
        for options in ({}, {"pngLongEdge": edge}):
            rejected = post(view, **args, **options)
            assert rejected.status_code == 422
            assert rejected.json()["detail"] == "Corner information does not fit this image."
        del args["overlays"]
    native = post(view, **args)
    assert_after_composition(native, post(view, **args, pngLongEdge=edge), expected)
    assert post(view, **args, pngLongEdge=None).content == native.content
    if 512 <= max(shape) <= 8192:
        assert post(view, **args, pngLongEdge=max(shape)).content == native.content
        if fmt == "png":
            assert post(view, exportFrameToken=meta["exportFrameToken"], pngLongEdge=max(shape)).content == source


@pytest.mark.parametrize("numeric", [False, True], ids=["live-stack", "numeric-snapshot"])
def test_composed_stack_with_offset_overlay_noop_and_downsize(volume_series, numeric):
    v = create_view(volume_series[0], "Stack")
    v.width, v.height = 515, 1024
    snapshot = None
    if numeric:
        frame = request_slice(viewer_service, SliceRequest(viewId=v.view_id, sliceIndex=1), v.workspace_id)
        data = viewer_service._encode_image(Image.new("RGB", (v.width, v.height), (22, 77, 133)), "png")
        snapshot = dict(frameId=frame.header.frame_id, dataVersion=frame.header.data_version, sliceIndex=1,
                        width=v.width, height=v.height, imagePng=base64.b64encode(data).decode())
    args = dict(clientSnapshot=snapshot, overlays={"measurements": [{
        "toolType": "line", "measurementId": "test", "points": [{"x": .2, "y": .3}, {"x": .7, "y": .62}],
        "labelLines": ["Original scale"],
    }]})
    native = post(v, **args)
    assert native.status_code == 200
    assert raster(native.content).tobytes() != raster(post(v, clientSnapshot=snapshot).content).tobytes()
    assert post(v, **args, pngLongEdge=None).content == post(v, **args, pngLongEdge=1024).content == native.content
    assert_after_composition(native, post(v, **args, pngLongEdge=512), (257, 512))
    assert (v.width, v.height) == (515, 1024)
    if numeric:
        stale = {**snapshot, "frameId": "no-longer-valid"}
        assert post(v, clientSnapshot=stale, pngLongEdge=512).status_code == 409
        oversized = {**snapshot, "width": 4097, "height": 4096}
        assert post(v, clientSnapshot=oversized, pngLongEdge=512).status_code == 422


def test_large_resize_admission_and_failure_release(view, monkeypatch):
    args = dict(exportFrameToken=publish(view, render(view, "red", "png"), monkeypatch)["exportFrameToken"])
    gate = export_module._LARGE_PNG_RESIZE
    with gate:
        with monkeypatch.context() as m:
            m.setattr(Image.Image, "resize", lambda *a, **kw: pytest.fail("allocated before admission"))
            busy = post(view, **args, pngLongEdge=8192)
            assert busy.status_code == 503 and busy.headers["Retry-After"] == "1"
        assert post(view, **args, pngLongEdge=512).status_code == 200
    # Exercise encoder failure on a small actual image rather than allocating 256 MiB in CI.
    monkeypatch.setattr(export_module, "_CANVAS_PIXEL_BUDGET", 1024)
    with monkeypatch.context() as m:
        def fail(*args, **kwargs):
            raise OSError("simulated encoder failure")
        m.setattr(viewer_service, "_encode_image", fail)
        with pytest.raises(OSError, match="simulated encoder failure"):
            post(view, **args, pngLongEdge=512)
    assert post(view, **args, pngLongEdge=512).status_code == 200


def test_large_source_downsize_is_admitted_before_overlay_draw(view, monkeypatch):
    still = replace(render(view, "black", "png", cornerInfo={"topLeft": ["A"]}),
                    image_bytes=viewer_service._encode_image(Image.new("RGB", (1024, 512)), "png"))
    token = publish(view, still, monkeypatch)["exportFrameToken"]
    monkeypatch.setattr(export_module, "_CANVAS_PIXEL_BUDGET", 300_000)
    monkeypatch.setattr(viewer_service, "_apply_export_overlays", lambda *a, **kw: pytest.fail("paint before admission"))
    with export_module._LARGE_PNG_RESIZE:
        assert post(view, exportFrameToken=token, overlays={"cornerInfo": {"topLeft": ["A"]}},
                    pngLongEdge=512).status_code == 503
