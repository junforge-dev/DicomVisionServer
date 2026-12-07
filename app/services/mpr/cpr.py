"""Straightened curved planar reformation in the original patient LPS frame."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from numbers import Integral

import numpy as np

from .geometry import VolumeGeometry
from .planes import PlanePose


@dataclass(frozen=True)
class CurvedGrid:
    distances_mm: np.ndarray
    offsets_mm: np.ndarray
    centers: np.ndarray
    tangents: np.ndarray
    laterals: np.ndarray
    binormals: np.ndarray

    def cross_section_pose(self, column: int) -> PlanePose:
        if isinstance(column, bool) or not isinstance(column, Integral) or not 0 <= column < len(self.centers):
            raise ValueError("Cross-section column is outside the sampled path")
        size = len(self.offsets_mm)
        if size * size > 4194304:
            raise ValueError("Cross-section exceeds the output budget")
        spacing = float(self.offsets_mm[1] - self.offsets_mm[0])
        return PlanePose(
            viewport="cpr-section", center_world=self.centers[column], cursor_center_world=self.centers[column],
            row_world=self.binormals[column], col_world=self.laterals[column], normal_world=self.tangents[column],
            pixel_spacing_row_mm=spacing, pixel_spacing_col_mm=spacing, output_shape=(size, size), is_oblique=True,
        )

    def sample_cross_section(self, volume: np.ndarray, geometry: VolumeGeometry, column: int) -> np.ndarray:
        pose = self.cross_section_pose(column)
        return sample_cpr_plane(volume, geometry, pose)


def sample_cpr_plane(volume, geometry, pose):
    rows, columns = pose.output_shape
    if rows * columns > 4194304:
        raise ValueError("Reference plane exceeds the output budget")
    affine = _sampling_transform(volume, geometry)
    output = np.empty(rows * columns, np.float32)
    for start in range(0, output.size, 16384):
        block = output[start:start + 16384]
        row, col = np.divmod(np.arange(start, start + len(block)), columns)
        patient = (pose.center_world + (row[:, None] - (rows-1)/2) * pose.pixel_spacing_row_mm * pose.row_world
                   + (col[:, None] - (columns-1)/2) * pose.pixel_spacing_col_mm * pose.col_world)
        block[:] = _sample(volume, patient @ affine[:3, :3].T + affine[:3, 3])
    return output.reshape(rows, columns)


@dataclass(frozen=True)
class CurvedStrip(CurvedGrid):
    pixels: np.ndarray


def _sample(volume, ijk):
    limit = np.asarray(volume.shape) - 1
    inside = np.all((ijk >= -1e-6) & (ijk <= limit + 1e-6), axis=1)
    coords = np.clip(ijk, 0, limit)
    low = coords.astype(np.intp)
    fraction = coords - low
    numerator = np.zeros(len(ijk))
    denominator = np.zeros(len(ijk))
    for corner in product((0, 1), repeat=3):
        index = np.minimum(low + corner, limit)
        values = volume[tuple(index.T)]
        weights = np.where(corner, fraction, 1 - fraction).prod(axis=1)
        finite = np.isfinite(values)
        numerator += np.where(finite, values, 0.) * weights
        denominator += weights * finite
    out = np.full(len(ijk), np.nan, dtype=np.float32)
    np.divide(numerator, denominator, where=inside & (denominator > 0), out=out)
    return out


def _sample_path(path, step, angle):
    points = np.asarray(path)
    if (points.ndim != 2 or points.shape[1] != 3 or not 2 <= len(points) <= 4096
            or points.dtype.kind not in "fiu" or not np.isfinite(points).all()):
        raise ValueError("Expected 2 to 4096 finite LPS control points")
    points = points.astype(np.float64, copy=False)
    vectors = np.diff(points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    ends = np.r_[0., lengths.cumsum()]
    if not .1 <= ends[-1] <= min(10000, 4096 * step) or min(lengths) < .0001:
        raise ValueError("Degenerate or oversized CPR path")
    directions = vectors / lengths[:, None]
    side = np.empty_like(directions)
    up = np.array([0., 0., 1.])
    if np.linalg.norm(np.cross(up, directions[0])) < 1e-6:
        up = np.eye(3)[np.argmin(abs(directions[0]))]
    side[0] = up - (up @ directions[0]) * directions[0]
    side[0] /= np.linalg.norm(side[0])
    # Transport through every control vertex, even if output columns skip a short segment.
    for i, (a, b) in enumerate(zip(directions[:-1], directions[1:])):
        k = np.cross(a, b)
        cos = a @ b
        if cos <= -1 + 1e-6:
            raise ValueError("Path reversal leaves the cross-section orientation ambiguous")
        turn = np.cross(k, side[i])
        lateral = side[i] + turn + np.cross(k, turn) / (1 + cos)
        lateral -= (lateral @ b) * b
        side[i+1] = lateral / np.linalg.norm(lateral)
    d = np.linspace(0, ends[-1], int(np.ceil(ends[-1] / step)) + 1)
    index = np.minimum(np.searchsorted(ends, d, side="right") - 1, len(lengths) - 1)
    tangent = directions[index]
    centers = points[index] + (d - ends[index])[:, None] * tangent
    centers[-1] = points[-1]
    lateral = np.cos(angle) * side[index] + np.sin(angle) * np.cross(tangent, side[index])
    return d, centers, tangent, lateral, np.cross(tangent, lateral)


def _sampling_transform(volume, geometry):
    if volume.ndim != 3 or volume.shape != geometry.shape_ijk or volume.dtype.kind not in "fiu" or not volume.size:
        raise ValueError("Expected a scalar volume with matching patient geometry")
    affine = geometry.world_to_ijk
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or np.linalg.cond(affine[:3, :3]) > 1e8:
        raise ValueError("Invalid patient to voxel transform")
    return affine


def cpr_grid(path, step_mm, width_mm, angle_radians) -> CurvedGrid:
    if not .05 <= step_mm <= 10 or not 0 < width_mm <= 500 or not np.isfinite(angle_radians):
        raise ValueError("Invalid CPR grid settings")
    d, centers, tangent, lateral, normal = _sample_path(path, step_mm, angle_radians)
    rows = 2 * int(np.ceil(width_mm / (2 * step_mm))) + 1
    if rows > 4097:
        raise ValueError("CPR exceeds the grid budget")
    return CurvedGrid(d, np.linspace(-width_mm / 2, width_mm / 2, rows), centers, tangent, lateral, normal)


def reslice_cpr(volume: np.ndarray, geometry: VolumeGeometry, path, *, step_mm=.5,
                width_mm=40., angle_radians=0., projection="thin", thickness_mm=0.) -> CurvedStrip:
    if not 0 <= thickness_mm <= 100 or projection not in ("thin", "mean", "mip"):
        raise ValueError("Invalid CPR slab settings")
    grid = cpr_grid(path, step_mm, width_mm, angle_radians)
    offsets, centers, lateral, normal = grid.offsets_mm, grid.centers, grid.laterals, grid.binormals
    if len(offsets) * len(centers) > 4194304:
        raise ValueError("CPR exceeds the grid budget")
    affine = _sampling_transform(volume, geometry)
    steps = 1
    if projection != "thin" and thickness_mm > 0:
        source_step = 1 / np.linalg.norm(affine[:3, :3], ord=2)
        sampling = min(source_step, step_mm)
        if thickness_mm > 1000 * sampling:
            raise ValueError("Slab exceeds the sampling budget")
        steps = 2 * int(np.ceil(thickness_mm / (2 * sampling))) + 1
    size = len(offsets) * len(centers)
    if size * steps > 100000000:
        raise ValueError("CPR exceeds the sampling budget")
    depths = np.linspace(-thickness_mm / 2, thickness_mm / 2, steps) if steps > 1 else [0.]
    result = np.empty(size, np.float32)
    for start in range(0, size, 16384):
        block = result[start:start + 16384]
        row, col = np.divmod(np.arange(start, start + len(block)), len(centers))
        ijk = (centers[col] + offsets[row, None] * lateral[col]) @ affine[:3, :3].T + affine[:3, 3]
        axis = normal[col] @ affine[:3, :3].T
        total = np.zeros(len(block), np.float64)
        count = np.zeros(len(block), np.int32)
        block.fill(np.nan)
        for depth in depths:
            sample = _sample(volume, ijk + depth * axis)
            valid = np.isfinite(sample)
            if projection == "mean":
                total[valid] += sample[valid]
                count += valid
            else:
                np.fmax(block, np.where(valid, sample, np.nan), out=block)
        if projection == "mean":
            np.divide(total, count, where=count > 0, out=block)
    return CurvedStrip(**vars(grid), pixels=result.reshape(len(offsets), len(centers)))
