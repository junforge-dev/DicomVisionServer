"""Voxel membership shared by MPR statistics and reference projections."""
from __future__ import annotations

from collections.abc import Iterator
from itertools import product

import numpy as np

from app.models.viewer import MprThresholdRegionBoxState, MprVoiSphereState
from app.services.mpr import VolumeGeometry, world_to_ijk_point

Shape = MprThresholdRegionBoxState | MprVoiSphereState
Bounds = tuple[np.ndarray, np.ndarray]


def threshold_mask(values: np.ndarray, lower: float, upper: float | None) -> np.ndarray:
    """Preserve the old strict threshold. A bounded CT selection includes its upper limit."""
    if upper is None:
        return values > lower
    # Plane samples can be float32. Keep edits adjacent to a sample distinct
    # from that sample, as in the float64 statistics and projection blocks.
    return (values > np.float64(lower)) & (values <= np.float64(upper))


def selection_bounds(geometry: VolumeGeometry, shape: tuple[int, ...], region: Shape) -> Bounds | None:
    """Inclusive voxel bounds in array order, with one cell for rounding and rotated faces."""
    center = np.asarray(region.center_world, dtype=np.float64)
    if isinstance(region, MprVoiSphereState):
        a, b, c = np.eye(3) * max(1.e-6, float(region.radius_mm))
    else:
        a = np.asarray(region.row_world, dtype=np.float64) * (float(region.height_mm) / 2.)
        b = np.asarray(region.col_world, dtype=np.float64) * (float(region.width_mm) / 2.)
        c = np.asarray(region.normal_world, dtype=np.float64) * (float(region.depth_mm) / 2.)
    try:
        corners = np.array([
            world_to_ijk_point(geometry, center + i*a + j*b + k*c)
            for i, j, k in product((-1., 1.), repeat=3)
        ], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if corners.shape != (8, 3) or not np.all(np.isfinite(corners)):
        return None
    lower = np.maximum(0, np.floor(corners.min(axis=0) - 1.).astype(np.int64))
    upper = np.minimum(np.asarray(shape) - 1, np.ceil(corners.max(axis=0) + 1.).astype(np.int64))
    return None if np.any(lower > upper) else (lower, upper)


def selection_blocks(
    voxels: np.ndarray,
    geometry: VolumeGeometry,
    region: Shape,
    bounds: Bounds,
    *,
    block_depth: int = 16,
) -> Iterator[tuple[tuple[int, int, int], np.ndarray, np.ndarray]]:
    """Yield crop origin, pixel values and finite cells inside the physical selection."""
    (i0, j0, k0), (i1, j1, k1) = (tuple(map(int, v)) for v in bounds)
    center = np.asarray(region.center_world, dtype=np.float64)
    affine = np.asarray(geometry.ijk_to_world, dtype=np.float64)
    sphere = isinstance(region, MprVoiSphereState)
    if sphere:
        radius = max(1.e-6, float(region.radius_mm))
        radius_sq = radius * radius
    else:
        row = np.asarray(region.row_world, dtype=np.float64)
        col = np.asarray(region.col_world, dtype=np.float64)
        normal = np.asarray(region.normal_world, dtype=np.float64)
    jj = np.arange(j0, j1 + 1, dtype=np.float64)[None, :, None]
    kk = np.arange(k0, k1 + 1, dtype=np.float64)[None, None, :]

    for start in range(i0, i1 + 1, block_depth):
        stop = min(i1 + 1, start + block_depth)
        ii = np.arange(start, stop, dtype=np.float64)[:, None, None]
        block = np.asarray(voxels[start:stop, j0:j1+1, k0:k1+1], dtype=np.float64)
        dx, dy, dz = (
            a*ii + b*jj + c*kk + d - center[axis]
            for axis, (a, b, c, d) in enumerate(affine[:3])
        )
        if sphere:
            inside = dx*dx + dy*dy + dz*dz <= radius_sq + 1.e-6
        else:
            inside = (
                (np.abs(dx*row[0] + dy*row[1] + dz*row[2]) <= float(region.height_mm) / 2. + 1.e-6)
                & (np.abs(dx*col[0] + dy*col[1] + dz*col[2]) <= float(region.width_mm) / 2. + 1.e-6)
                & (np.abs(dx*normal[0] + dy*normal[1] + dz*normal[2]) <= float(region.depth_mm) / 2. + 1.e-6)
            )
        inside &= np.isfinite(block)
        if np.any(inside):
            yield (start, j0, k0), block, inside
