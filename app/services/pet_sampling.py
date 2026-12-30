"""Registered PET support in the original volume, independent of the display grid."""

from __future__ import annotations

import numpy as np
from fastapi import HTTPException

from app.schemas.view import PetSamplingBounds
from app.services.mpr import PlanePose, VolumeGeometry
from app.services.mpr.planes import plane_image_point_to_world


def sampling_bounds(plane: PlanePose, geometry: VolumeGeometry, volume_shape) -> PetSamplingBounds | None:
    if not geometry.patient_referenced:
        # An index-only fallback is not a patient transform.
        return None
    inverse = np.asarray(geometry.world_to_ijk, dtype=np.float64)
    if (inverse.shape != (4, 4) or not np.isfinite(inverse).all() or np.linalg.matrix_rank(inverse[:3, :3]) != 3
            or tuple(volume_shape) != tuple(geometry.shape_ijk) or len(volume_shape) != 3
            or any(size <= 0 for size in volume_shape)):
        raise HTTPException(422, "Cannot verify PET sampling geometry.")
    pixels = np.eye(4, dtype=np.float64)[:, [0, 1, 3]]
    pixels[:3, 0] = np.asarray(plane.col_world) * plane.pixel_spacing_col_mm
    pixels[:3, 1] = np.asarray(plane.row_world) * plane.pixel_spacing_row_mm
    pixels[:3, 2] = plane_image_point_to_world(plane, (0., 0.))
    # Volume storage is [slice,row,column], the wire convention is [x,y,z].
    matrix = inverse[:3][::-1] @ pixels
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix[:, :2]) != 2:
        raise HTTPException(422, "Cannot verify PET sampling geometry.")
    return PetSamplingBounds(pixelToVoxel=matrix.tolist(), shape=tuple(int(n) for n in volume_shape[::-1]))


def _in_bounds(bounds: PetSamplingBounds, x: float, y: float) -> bool:
    return all(-.5 <= a*x + b*y + c < n - .5
               for (a, b, c), n in zip(bounds.pixel_to_voxel, bounds.shape, strict=True))


def mask_outside_volume(scalar: np.ndarray, transform, bounds: PetSamplingBounds | None):
    """Clip a display plane at the real PT cell edges, before applying the LUT."""
    if bounds is None:
        return
    height, width = scalar.shape
    matrix = np.asarray(bounds.pixel_to_voxel) @ np.linalg.inv(transform.matrix)
    x = np.arange(width, dtype=np.float64)
    y = np.arange(height, dtype=np.float64)[:, None]
    for (a, b, c), n in zip(matrix, bounds.shape, strict=True):
        lo, hi = -.5, n - .5
        # Avoid an extra image-sized allocation for axes fully inside the volume.
        dx, dy = a*(width - 1), b*(height - 1)
        if lo <= c + min(0., dx) + min(0., dy) and c + max(0., dx) + max(0., dy) < hi:
            continue
        if b == 0.:
            column = a*x + c
            scalar[:, (column < lo) | (column >= hi)] = np.nan
        elif a == 0.:
            row = b*y[:, 0] + c
            scalar[(row < lo) | (row >= hi)] = np.nan
        else:
            for start in range(0, height, 128):
                chunk = scalar[start:start + 128]
                axis = a*x + b*y[start:start + len(chunk)] + c
                chunk[(axis < lo) | (axis >= hi)] = np.nan


def valid_hover(pixels, transform, bounds, canvas_width, canvas_height, x, y, row, col) -> bool:
    """Check the pointer, its bitmap pixel center and the final ties-to-even sample."""
    if bounds is not None and not _in_bounds(bounds, col - 1, row - 1):
        return False
    inverse, offset = transform.inverse_components()
    px, py = np.clip(x, 0., 1.)*canvas_width, np.clip(y, 0., 1.)*canvas_height
    bitmap = (min(int(px), canvas_width - 1), min(int(py), canvas_height - 1))
    height, width = pixels.shape
    for point in ((px - .5, py - .5), bitmap):
        sx, sy = inverse @ point + offset
        if bounds is not None and not _in_bounds(bounds, sx, sy):
            return False
        ix, iy = min(int(sx + .5), width - 1), min(int(sy + .5), height - 1)
        if not np.isfinite(pixels[iy, ix]):
            return False
    return True
