"""Project selected voxel centres through the camera that made the visible volume frame.

This is a transparent locator, not an opacity transfer function. It never
changes the density volume or interprets projected pixels as measurements.
"""
from __future__ import annotations

import math
import re

import numpy as np

from app.models.viewer import MprSegmentationState, MprThresholdRegionState
from app.services.mpr import VolumeGeometry
from app.services.mpr_intensity import supports_hu_interval
from app.services.selection_samples import selection_blocks, selection_bounds, threshold_mask


class UnavailableProjection(ValueError):
    """No complete projection is available for this particular view."""


_MAX_CELLS = 16 * 1024 * 1024
_CHUNK = 128 * 1024


def _paint(
    output: np.ndarray,
    matrix: np.ndarray,
    selected: np.ndarray,
    origin: tuple[int, int, int],
    color: tuple[int, ...],
) -> int:
    # Array order is slice, row, column. The VTK camera transform expects
    # column, row, slice and already includes anisotropic pixel spacing.
    rows, cols = output.shape[:2]
    z, y, x = (v + offset for v, offset in zip(np.nonzero(selected), origin, strict=True))
    if not x.size:
        return 0
    u, v, w = (a*x + b*y + c*z + d for a, b, c, d in matrix)
    visible = (w > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < w)
    xx = np.floor((u[visible] / w[visible]) * cols).astype(np.intp)
    yy = np.floor((v[visible] / w[visible]) * rows).astype(np.intp)
    output[np.minimum(yy, rows - 1), np.minimum(xx, cols - 1)] = color
    return x.size


def project_selection(
    state: MprSegmentationState,
    volume: np.ndarray,
    geometry: VolumeGeometry,
    projection: tuple[float, ...],
    *,
    width: int,
    height: int,
    budget: int = _MAX_CELLS,
) -> np.ndarray:
    """Display every selected centre or decline the whole layer. Never truncate a selection."""
    matrix = np.asarray(projection, dtype=np.float64)
    if (matrix.size != 12 or not np.isfinite(matrix).all() or width < 1 or height < 1
            or width * height > 4096 * 2048 or not 0 <= state.opacity <= 1):
        raise UnavailableProjection
    matrix = matrix.reshape(3, 4)
    if np.linalg.matrix_rank(matrix) != 3:
        raise UnavailableProjection
    output = np.zeros((height, width, 4), dtype=np.uint8)
    if not state.enabled:
        return output
    spheres = state.voi_spheres or ([state.voi_sphere] if state.voi_sphere else [])
    for item in [*state.threshold_regions, *spheres]:
        if not item.enabled:
            continue
        stats = item.stats
        is_box = isinstance(item, MprThresholdRegionState)
        if (stats is None or getattr(stats, "status", "ready") not in ("empty", "ready")
                or stats.intensity_context != state.intensity_context):
            raise UnavailableProjection
        if is_box and stats.effective_upper_threshold != item.upper_threshold:
            raise UnavailableProjection
        if is_box and item.upper_threshold is not None and (
            not supports_hu_interval(state.intensity_context)
            or item.threshold_mode not in {"absolute", "hu"}
            or stats.effective_threshold_value != item.threshold_value
        ):
            raise UnavailableProjection
        if stats.sample_count == 0:
            continue
        if not re.fullmatch(r"#[a-fA-F0-9]{6}", item.color):
            raise UnavailableProjection
        color = (*bytes.fromhex(item.color[1:]), round(state.opacity * 255))
        region = item.box if is_box else item
        bounds = selection_bounds(geometry, volume.shape, region)
        if bounds is None:
            raise UnavailableProjection
        start, end = bounds
        nz, ny, nx = (int(i) for i in end - start + 1)
        budget -= nz * ny * nx
        if budget < 0 or ny * nx > _CHUNK * 8:
            raise UnavailableProjection
        depth = max(1, min(16, _CHUNK // (ny*nx)))
        count = 0
        if is_box and state.intensity_context.modality == "PT":
            # A threshold alone cannot recover the selected PET component.
            # Reuse the exact classification and crop from statistics.
            mask = item.authoritative_mask
            if (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
                    or mask.shape != (nz, ny, nx) or item.authoritative_mask_origin != tuple(start)
                    or item.authoritative_geometry is None
                    or not np.array_equal(item.authoritative_geometry.ijk_to_world, geometry.ijk_to_world)):
                raise UnavailableProjection
            for i in range(0, nz, depth):
                origin = (int(start[0])+i, int(start[1]), int(start[2]))
                count += _paint(output, matrix, mask[i:i+depth], origin, color)
        else:
            if is_box and (stats.effective_threshold_value is None or not math.isfinite(stats.effective_threshold_value)):
                raise UnavailableProjection
            for origin, block, selected in selection_blocks(volume, geometry, region, bounds, block_depth=depth):
                if is_box:
                    selected &= threshold_mask(block, stats.effective_threshold_value, item.upper_threshold)
                count += _paint(output, matrix, selected, origin, color)
        if count != stats.sample_count:
            raise UnavailableProjection
    return output
