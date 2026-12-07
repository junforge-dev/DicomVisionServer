"""Project a source-pixel ROI into the bitmap without snapping offscreen corners."""
import numpy as np
from fastapi import HTTPException


def visible_outline(points, screen_to_pixel, width, height, *, closed=True):
    a, b, c, d, e, f = screen_to_pixel
    try:
        screen = np.linalg.solve([[a, c], [b, d]], (np.asarray(points) - (e, f)).T).T
    except np.linalg.LinAlgError as exc:
        raise HTTPException(422, "Invalid bitmap projection") from exc
    if not np.isfinite(screen).all():
        raise HTTPException(422, "Non-finite bitmap projection")

    # Clip line segments, not vertices: clamping vertices adds spurious lines
    # along the viewport border. Leave room for the outer stroke.
    segments = []
    for (x, y), (xx, yy) in zip(screen, np.roll(screen, -1, axis=0) if closed else screen[1:]):
        dx, dy = xx - x, yy - y
        if not dx and not dy:
            continue
        lo, hi = 0., 1.
        for p, q in ((-dx, x+3), (dx, width+3-x), (-dy, y+3), (dy, height+3-y)):
            if p < 0:
                lo = max(lo, q/p)
            elif p > 0:
                hi = min(hi, q/p)
            elif q < 0:
                break
            if lo > hi:
                break
        else:
            segments.append(((x+lo*dx, y+lo*dy), (x+hi*dx, y+hi*dy)))
    return segments
