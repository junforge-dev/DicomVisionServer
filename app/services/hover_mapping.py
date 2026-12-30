from __future__ import annotations

from typing import Any

import numpy as np

from app.services.viewport_transformer import covers_bitmap_pixel


def map_normalized_canvas_to_image_row_col(
    normalized_x: float,
    normalized_y: float,
    *,
    image_width: int,
    image_height: int,
    canvas_width: int,
    canvas_height: int,
    image_transform: Any,
) -> tuple[int, int]:
    """Map a normalized canvas coordinate back into 1-based image row/col space.

    Hover pointers are normalized to the outer bitmap edges. The renderer maps
    source pixel centers to bitmap pixel centers. Undo its transform before
    selecting the nearest calibrated source sample, independently of the LUT.
    """

    if image_width <= 0 or image_height <= 0 or canvas_width <= 0 or canvas_height <= 0:
        return (0, 0)

    x = max(0.0, min(1.0, float(normalized_x)))
    y = max(0.0, min(1.0, float(normalized_y)))
    canvas_x = x * canvas_width - 0.5
    canvas_y = y * canvas_height - 0.5

    affine_matrix, offset = image_transform.inverse_components()
    source_point = affine_matrix @ np.asarray([canvas_x, canvas_y], dtype=np.float64) + offset
    source_x = float(source_point[0])
    source_y = float(source_point[1])

    if not (-0.5 <= source_x <= image_width - 0.5 and -0.5 <= source_y <= image_height - 0.5):
        return (0, 0)

    # A subpixel pointer can still land on a blank bitmap pixel when a
    # source cell ends part way through it. Do not report a value over padding.
    pixel = (min(int(x * canvas_width), canvas_width - 1), min(int(y * canvas_height), canvas_height - 1))
    if not covers_bitmap_pixel(affine_matrix, offset, pixel, (image_width, image_height)):
        return (0, 0)

    # Round ties to even on the zero-based grid, as in the numeric viewer.
    # The inclusive far edge still belongs to the last row or column.
    row = min(round(source_y) + 1, image_height)
    col = min(round(source_x) + 1, image_width)
    return (row, col)
