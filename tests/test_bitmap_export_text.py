import io
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from pydicom import dcmread

from app.schemas.view import ViewExportOverlaysPayload
from app.services.viewer_service import viewer_service
from app.main import fastapi_app
from tests.test_numeric_slice import create_view, volume_series


def bitmap(text, overlay):
    fields = {"cornerInfo": {"topLeft": [text]}} if overlay == "corner" else {
        "annotations": [{"annotationId": "note", "toolType": "arrow", "points": [
            {"x": .2, "y": .5}, {"x": .7, "y": .5}], "text": text}]}
    return viewer_service._apply_export_overlays(
        Image.new("RGB", (220, 120)), ViewExportOverlaysPayload(**fields)).tobytes()


@pytest.mark.parametrize("overlay", ["corner", "annotation"])
def test_chinese_export_text_is_distinguishable_or_explicitly_unsupported(overlay):
    try:
        first, second = (bitmap(char, overlay) for char in ("甲", "乙"))
    except HTTPException as exc:
        # Headless systems need not have a CJK font installed.
        assert exc.status_code == 422 and "font" in exc.detail
    else:
        assert first != second


def test_missing_export_font_refuses_rather_than_drawing_notdef(monkeypatch):
    original = ImageFont.load_default()
    monkeypatch.setattr(ImageFont, "load_default", lambda: original)
    def unavailable(*args, **kwargs):
        raise OSError("no system fonts")
    monkeypatch.setattr(ImageFont, "truetype", unavailable)
    with pytest.raises(HTTPException, match="font") as exc:
        bitmap("甲", "corner")
    assert exc.value.status_code == 422
    assert bitmap("A", "corner") != bitmap("B", "corner")


@pytest.mark.skipif(not Path("/System/Library/Fonts/Hiragino Sans GB.ttc").is_file(), reason="macOS system font oracle")
def test_mac_png_and_sc_contain_readable_chinese_glyphs(volume_series):
    series_id, _ = volume_series
    view = create_view(series_id, "Stack")
    client = TestClient(fastapi_app)
    request = {"viewId": view.view_id, "exportFormat": "png"}
    baseline = client.post("/api/v1/view/export", json=request)
    baseline.raise_for_status()
    expected = Image.open(io.BytesIO(baseline.content)).convert("RGBA")
    label = "肾脏 ROI 甲乙"
    ImageDraw.Draw(expected).text((10, 10), label, font=ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", 14),
                                  fill=(234, 243, 251, 255), stroke_width=2, stroke_fill=(3, 15, 24, 235))
    expected = np.asarray(expected.convert("RGB"))
    for fmt in ("png", "dicom"):
        response = client.post("/api/v1/view/export", json={
            **request, "exportFormat": fmt, "overlays": {"cornerInfo": {"topLeft": [label]}}})
        response.raise_for_status()
        stream = io.BytesIO(response.content)
        actual = np.asarray(Image.open(stream).convert("RGB")) if fmt == "png" else dcmread(stream).pixel_array
        np.testing.assert_array_equal(actual, expected)
