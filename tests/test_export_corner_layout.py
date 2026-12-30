"""The export must not put a series label over the opposite corner or the compass."""
from itertools import combinations

import pytest
from fastapi import HTTPException
from PIL import Image, ImageDraw

from app.schemas.view import PngGuides, ViewExportOverlaysPayload
from app.services.viewer_service import viewer_service


CORNERS = {
    "topLeft": ["Linked A", "Stack S0.00mm", "Im: 1/3"],
    "topRight": ["Synthetic^Truth", "SYNTHETIC-TRUTH"],
    "bottomLeft": ["2.5mm", "W: 1500 L: -600"],
    "bottomRight": ["Zoom: 1.00x", "Rot: 0° Flip: none"],
}


def reference(width, height):
    def label(text, x, y):
        return dict(text=text, x=x / width, y=y / height, color="#ff8844", fontSize=14 / height)
    return PngGuides.model_validate({
        "directions": [label("A", width / 2, 21), label("P", width / 2, height - 21),
                       label("R", 18, height / 2), label("L", width - 18, height / 2)],
        "scale": {"label": label("2 cm", width / 2, height - 102),
                  "marks": [{"x": .25, "y": (height - 79) / height, "width": .5,
                             "height": 2 / height, "color": "#ffffff"}]}
    })


def render(width, height, corners, guides):
    with Image.new("RGB", (width, height), "gray") as original:
        return viewer_service._encode_final_png(
            original, None, None, overlays=ViewExportOverlaysPayload(cornerInfo=corners), png_guides=guides)


@pytest.mark.parametrize("size", [(135, 273), (145, 273), (175, 260), (390, 340), (548, 250)])
@pytest.mark.parametrize("use_guides", [True, False])
def test_complete_corner_strings_and_compass_never_overlap(size, use_guides, monkeypatch):
    width, height = size
    drawn = []
    put = ImageDraw.ImageDraw.text

    def capture(self, point, text, **kw):
        drawn.append((text, self.textbbox(point, text, font=kw["font"], stroke_width=kw["stroke_width"])))
        return put(self, point, text, **kw)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    guides = reference(width, height) if use_guides else None
    data = render(width, height, CORNERS, guides)
    assert data.startswith(b"\x89PNG")
    expected = [s for group in CORNERS.values() for s in group]
    if use_guides:
        expected += ["A", "P", "R", "L", "2 cm"]
    assert sorted(s for s, _ in drawn) == sorted(expected)
    if use_guides:
        drawn.append(("ruler", (width / 4, height - 79, width * .75, height - 77)))
    for text, (l, t, r, b) in drawn:
        assert 0 <= l < r <= width and 0 <= t < b <= height, text
    for (first, a), (second, b) in combinations(drawn, 2):
        assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (first, second)


@pytest.mark.parametrize("size", [(1, 4097), (5, 7), (170, 30), (135, 273)])
def test_no_clipped_or_silent_omission_when_corner_text_wont_fit(size):
    with pytest.raises(HTTPException) as error:
        render(*size, {**CORNERS, "topLeft": ["IDENTIFIER-" * 40]}, None)
    assert error.value.status_code == 422
    assert error.value.detail == "Corner information does not fit this image."


def test_compass_and_one_long_line_are_kept_separate(monkeypatch):
    drawn = []
    put = ImageDraw.ImageDraw.text

    def see(self, point, text, **kw):
        drawn.append((text, self.textbbox(point, text, font=kw["font"], stroke_width=kw["stroke_width"])))
        return put(self, point, text, **kw)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", see)
    render(135, 273, {"topRight": ["SYNTHETIC-TRUTH"]}, reference(135, 273))
    boxes = dict(drawn)
    a, b = boxes["SYNTHETIC-TRUTH"], boxes["A"]
    assert a[3] <= b[1] or b[3] <= a[1]


def test_short_labels_cannot_run_through_other_edge():
    with pytest.raises(HTTPException, match="Corner information does not fit") as error:
        render(250, 40, {"topLeft": ["A1", "B2", "C3"], "bottomLeft": ["D4", "E5"]}, None)
    assert error.value.status_code == 422


def test_uncrowded_text_retains_the_original_padding_and_full_stroke():
    import io
    from PIL import ImageFont

    with Image.new("RGB", (500, 500), "gray") as expected:
        draw = ImageDraw.Draw(expected)
        font = ImageFont.load_default()
        for text, right, bottom in [("Series A", False, False), ("Review", True, False),
                                    ("1.0 mm", False, True), ("Flip", True, True)]:
            l, t, r, b = draw.textbbox((0, 0), text, font=font, stroke_width=2)
            draw.text((490 - (r - l) if right else 10, 490 - (b - t) if bottom else 10),
                      text, font=font, stroke_width=2, fill=(234, 243, 251), stroke_fill=(3, 15, 24))
        data = render(500, 500, {"topLeft": ["Series A"], "topRight": ["Review"],
                                  "bottomLeft": ["1.0 mm"], "bottomRight": ["Flip"]}, None)
        with Image.open(io.BytesIO(data)) as actual:
            assert actual.convert("RGB").tobytes() == expected.tobytes()
