"""Layout for corner text and calibrated PNG guides in the source raster."""
from collections.abc import Iterator

from fastapi import HTTPException
from PIL import ImageDraw, ImageFont

from app.schemas.dicom import CornerInfoPayload
from app.schemas.view import PngGuides
from app.services.bitmap_overlay_fonts import BitmapOverlayFonts

Box = tuple[int, int, int, int]


def guide_marks(guides: PngGuides, width: int, height: int) -> Iterator[tuple[Box, Box, str]]:
    scale = guides.scale
    if scale is None:
        return
    # The browser uses a 1 CSS px outline around strokes with an 11 CSS px label.
    radius = max(1, min(6, round(scale.label.font_size * height / 11)))
    for mark in scale.marks:
        # Capture rectangles have half-open edges. Pillow includes both endpoints.
        x = min(width - 1, int(mark.x * width + .5))
        y = min(height - 1, int(mark.y * height + .5))
        right = min(width, max(x + 1, int((mark.x + mark.width) * width + .5))) - 1
        bottom = min(height, max(y + 1, int((mark.y + mark.height) * height + .5))) - 1
        yield (x, y, right, bottom), (x - radius, y - radius, right + radius, bottom + radius), mark.color


def guide_labels(guides: PngGuides, width: int, height: int):
    fonts = BitmapOverlayFonts()
    labels = list(guides.directions)
    if guides.scale:
        labels.append(guides.scale.label)
    for label in labels:
        size = max(1, round(label.font_size * height))
        if size > 1024:
            raise HTTPException(422, "PNG guide font exceeds the raster size limit")
        font = fonts.for_line(label.text).font_variant(size=size)
        stroke = max(1, min(6, round(size / 12)))
        left, top, right, bottom = font.getbbox(label.text, stroke_width=stroke)
        if (right - left) * (bottom - top) > 4 * 1024 * 1024:
            raise HTTPException(422, "PNG guide label exceeds the raster size limit")
        point = (label.x * width - (left + right) / 2, label.y * height - (top + bottom) / 2)
        yield label, font, stroke, point


def _overlaps(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def draw_corners(draw: ImageDraw.ImageDraw, fonts: BitmapOverlayFonts, info: CornerInfoPayload,
                 width: int, height: int, guides: PngGuides | None) -> None:
    blocks = (info.top_left, info.top_right, info.bottom_left, info.bottom_right)
    groups = [[(text, fonts.for_line(text)) for raw in group if (text := raw.strip())] for group in blocks]
    if not any(groups):
        return
    reserved = []
    if guides:
        for _, (x, y, r, b), _ in guide_marks(guides, width, height):
            reserved.append((x, y, r + 1, b + 1))
        for label, face, stroke, point in guide_labels(guides, width, height):
            # Include subpixel placement when testing the clearance of a guide.
            x, y, r, b = draw.textbbox(point, label.text, font=face, stroke_width=stroke)
            reserved.append((int(x) - 1, int(y) - 1, int(r) + 2, int(b) + 2))

    def place(compact: bool) -> list[tuple[str, ImageFont.FreeTypeFont, int, int]] | None:
        # First try the original size, padding and baseline of each corner.
        pad = 4 if compact else max(10, round(min(width, height) * .018))
        stroke, gap = (1, 2) if compact else (2, 4)
        occupied = reserved.copy()
        placed = []
        for index, lines in enumerate(groups):
            right, bottom = index % 2, index >= 2
            cursor = height - pad if bottom else pad
            for text, face in reversed(lines) if bottom else lines:
                l, t, r, b = draw.textbbox((0, 0), text, font=face, stroke_width=stroke)
                w, h = max(1, r - l), max(1, b - t)
                x = (width - pad - w if right else pad) + (0 if compact else l)
                y = (cursor - h if bottom else cursor) + (0 if compact else t)
                if x < 0 or x + w > width:
                    return None
                # Alternate rows only where necessary. Keep every character and
                # move toward the centre, leaving each calibrated guide fixed.
                while 0 <= y <= height - h:
                    hit = [other for other in occupied if _overlaps((x, y, x + w, y + h), other)]
                    if not hit:
                        break
                    if not compact:
                        return None
                    y = min(a[1] for a in hit) - h - gap if bottom else max(a[3] for a in hit) + gap
                else:
                    return None
                placed.append((text, face, x - l, y - t))
                occupied.append((x, y, x + w, y + h))
                cursor = (y - gap if bottom else y + h + gap) - (0 if compact else t)
        return placed

    for compact in (False, True):
        result = place(compact)
        if result is not None:
            for text, face, x, y in result:
                draw.text((x, y), text, font=face, fill=(234, 243, 251, 255),
                          stroke_width=1 if compact else 2, stroke_fill=(3, 15, 24, 235))
            return
    raise HTTPException(422, "Corner information does not fit this image.")
