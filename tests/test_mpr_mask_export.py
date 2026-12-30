"""A display-only segmentation fallback must not become a selected export layer."""
from base64 import b64encode
from io import BytesIO

import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image
from pydicom import dcmread

from app.schemas.view import ViewExportOverlaysPayload
from app.services.viewer import mpr
from app.sockets.runtime import RenderRequest, ViewSocketHub
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_mpr_intensity import command, register
from tests.test_mpr_projection_export import _export, _frame, _set_projection
from tests.test_numeric_dicom_export import snapshot_for
from tests.test_numeric_slice import create_view, volume_series  # noqa: F401
from tests.test_remote_drawing_frame import apply, service


def rgb(data):
    with Image.open(BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"))


def freeze(view, result):
    request = RenderRequest(image_format=result.meta.image_format)
    payload = ViewSocketHub.build_still_payload(view.view_id, result, request)
    return payload["exportFrameToken"]


def show_region(view, kind):
    if kind == "legacy":
        packet = command(view)
        packet["mprSegmentationConfig"].update(lowerHu=-1000, upperHu=1000, color="#ff0000")
    else:
        options = {"upperThreshold": 240} if kind == "bounded" else {}
        packet = command(view, {"thresholdValue": -1000, "color": "#ff0000", **options})
    apply(packet)


@pytest.mark.parametrize("kind", ["single", "bounded", "legacy"])
@pytest.mark.parametrize("fmt", ["png", "webp"])
def test_frozen_export_excludes_display_dots_even_after_window_change(volume_series, monkeypatch, fmt, kind):
    view = create_view(volume_series[0], "AX")
    base = _frame(view, fmt)
    token = freeze(view, base)
    corners = ViewExportOverlaysPayload(cornerInfo=base.meta.corner_info)
    expected = _export(view, "png", export_frame_token=token, overlays=corners)
    # Lower only the cache/transport cap, keeping image data and all settings identical.
    monkeypatch.setattr(mpr, "MPR_SEGMENTATION_OVERLAY_SAMPLE_LIMIT", 4)
    show_region(view, kind)
    preview = service.render_view_by_id(view.view_id, image_format=fmt, fast_preview=True,
                                        metadata_mode="mpr-segmentation-preview")
    assert preview.mpr_export_base is None
    assert "exportFrameToken" not in ViewSocketHub.build_still_payload(
        view.view_id, preview, RenderRequest(image_format=fmt, fast_preview=True))
    displayed = _frame(view, fmt)
    assert np.any(rgb(displayed.image_bytes) != rgb(base.image_bytes))
    frozen = freeze(view, displayed)
    apply(command(view))
    apply({"viewId": view.view_id, "opType": "window", "ww": 2, "wl": 800})
    assert np.any(rgb(_frame(view, fmt).image_bytes) != rgb(base.image_bytes))
    with pytest.raises(HTTPException) as stale:
        _export(view, "dicom", expected_frame_id=displayed.meta.frame_id)
    assert stale.value.status_code == 409
    saved = _export(view, "png", export_frame_token=frozen)
    np.testing.assert_array_equal(rgb(saved), rgb(base.image_bytes))
    with_corners = _export(view, "png", export_frame_token=frozen, overlays=corners)
    assert np.any(rgb(expected) != rgb(base.image_bytes))
    np.testing.assert_array_equal(rgb(with_corners), rgb(expected))


@pytest.mark.parametrize("kind", ["single", "bounded", "legacy"])
@pytest.mark.parametrize("projection", [False, True])
def test_checked_png_and_secondary_capture_keep_base_and_explicit_overlays(
        volume_series, monkeypatch, kind, projection):
    view = create_view(volume_series[0], "AX")
    _frame(view)
    if projection:
        _set_projection(view, True)
    base = _frame(view)
    corners = ViewExportOverlaysPayload(cornerInfo=base.meta.corner_info)
    expected = _export(view, "png", overlays=corners)
    monkeypatch.setattr(mpr, "MPR_SEGMENTATION_OVERLAY_SAMPLE_LIMIT", 4)
    show_region(view, kind)
    displayed = _frame(view)
    assert np.any(rgb(displayed.image_bytes) != rgb(base.image_bytes))
    for overlay, reference in ((None, base.image_bytes), (corners, expected)):
        args = {"overlays": overlay, "expected_frame_id": displayed.meta.frame_id}
        png = _export(view, "png", **args)
        dicom = dcmread(BytesIO(_export(view, "dicom", **args)))
        np.testing.assert_array_equal(dicom.pixel_array, rgb(reference))
        np.testing.assert_array_equal(rgb(png), rgb(reference))
        if projection:
            assert "MIP" in dicom.DerivationDescription
    assert _frame(view).image_bytes == displayed.image_bytes


def test_under_sample_cap_image_and_export_are_identical(volume_series):
    view = create_view(volume_series[0], "AX")
    base = _frame(view)
    show_region(view, "bounded")
    result = _frame(view)
    samples = result.meta.mpr_segmentation_overlay.regions[0].samples
    assert samples.total_count == samples.sampled_count > 0
    assert result.mpr_export_base is None
    assert result.image_bytes == base.image_bytes
    assert _export(view, "png", export_frame_token=freeze(view, result)) == base.image_bytes


def test_numeric_snapshot_never_inherits_remote_fallback_dots(volume_series, monkeypatch):
    view = create_view(volume_series[0], "AX")
    _frame(view)
    monkeypatch.setattr(mpr, "MPR_SEGMENTATION_OVERLAY_SAMPLE_LIMIT", 4)
    show_region(view, "bounded")
    assert _frame(view).mpr_export_base is not None
    _, snapshot = snapshot_for(view)
    snapshot.measurements = []
    bitmap = Image.new("RGB", (snapshot.width, snapshot.height), color=(33, 86, 17))
    bitmap.putpixel((14, 91), (240, 8, 8))
    encoded = BytesIO()
    bitmap.save(encoded, format="PNG")
    snapshot.image_png = b64encode(encoded.getvalue()).decode("ascii")
    np.testing.assert_array_equal(rgb(_export(view, "png", client_snapshot=snapshot)), np.asarray(bitmap))
    capture = dcmread(BytesIO(_export(view, "dicom", client_snapshot=snapshot)))
    np.testing.assert_array_equal(capture.pixel_array, np.asarray(bitmap))


def test_pet_percent_max_does_not_replace_the_base_palette_in_exports(tmp_path, monkeypatch):
    _clear_viewer_state()
    try:
        series, _ = register(tmp_path, "PT")
        view = create_view(series.series_id, "AX")
        base = _frame(view)
        monkeypatch.setattr(mpr, "MPR_SEGMENTATION_OVERLAY_SAMPLE_LIMIT", 4)
        apply(command(view, {"thresholdMode": "percentMax", "thresholdPercentMax": 20, "color": "#ff0000"}))
        displayed = _frame(view)
        assert np.any(rgb(displayed.image_bytes) != rgb(base.image_bytes))
        assert _export(view, "png", export_frame_token=freeze(view, displayed)) == base.image_bytes
        sc = dcmread(BytesIO(_export(view, "dicom", expected_frame_id=displayed.meta.frame_id)))
        np.testing.assert_array_equal(sc.pixel_array, rgb(base.image_bytes))
    finally:
        _clear_viewer_state()
