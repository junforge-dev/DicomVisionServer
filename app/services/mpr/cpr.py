"""Straightened curved planar reformation backed by radforge_core.sampling."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from radforge_core.errors import RadForgeValueError
from radforge_core.model.cpr import CprError
from radforge_core.model.dicom_types import PixelSpacing
from radforge_core.sampling import (
    PlanePose as _CorePlanePose,
    build_cpr_grid as _core_build_cpr_grid,
    reslice_cpr as _core_reslice_cpr,
    reslice_plane as _core_reslice_plane,
)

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
            viewport="cpr-section",
            center_world=self.centers[column],
            cursor_center_world=self.centers[column],
            row_world=self.binormals[column],
            col_world=self.laterals[column],
            normal_world=self.tangents[column],
            pixel_spacing_row_mm=spacing,
            pixel_spacing_col_mm=spacing,
            output_shape=(size, size),
            is_oblique=True,
        )

    def sample_cross_section(self, volume: np.ndarray, geometry: VolumeGeometry, column: int) -> np.ndarray:
        pose = self.cross_section_pose(column)
        return sample_cpr_plane(volume, geometry, pose)


@dataclass(frozen=True)
class CurvedStrip(CurvedGrid):
    pixels: np.ndarray


def sample_cpr_plane(volume: np.ndarray, geometry: VolumeGeometry, pose: PlanePose) -> np.ndarray:
    rows, columns = pose.output_shape
    if rows * columns > 4194304:
        raise ValueError("Reference plane exceeds the output budget")
    core_pose = _CorePlanePose(
        center_patient=tuple(float(v) for v in pose.center_world),
        row_direction_patient=tuple(float(v) for v in pose.row_world),
        col_direction_patient=tuple(float(v) for v in pose.col_world),
        normal_patient=tuple(float(v) for v in pose.normal_world),
        width=int(columns),
        height=int(rows),
        spacing=PixelSpacing(
            row=float(pose.pixel_spacing_row_mm),
            column=float(pose.pixel_spacing_col_mm),
        ),
    )
    sampled = _core_reslice_plane(
        volume,
        geometry.ijk_to_world,
        core_pose,
        mip=None,
        interpolation_order=1,
        boundary_mode="constant",
        boundary_cval=np.nan,
    )
    return np.asarray(sampled.pixels, dtype=np.float32)


def _translate_cpr_error(exc: Exception) -> ValueError:
    text = str(exc)
    if "limit" in text.lower() or "exceeds" in text.lower() or "budget" in text.lower():
        return ValueError(f"CPR exceeds the sampling budget ({text})")
    return ValueError(text)


def cpr_grid(path, step_mm: float, width_mm: float, angle_radians: float) -> CurvedGrid:
    try:
        line, offsets = _core_build_cpr_grid(
            path,
            step_mm=float(step_mm),
            width_mm=float(width_mm),
            angle_radians=float(angle_radians),
        )
    except (CprError, RadForgeValueError, ValueError) as exc:
        raise _translate_cpr_error(exc) from exc
    return CurvedGrid(
        distances_mm=np.asarray(line.distances_mm, dtype=np.float64),
        offsets_mm=np.asarray(offsets, dtype=np.float64),
        centers=np.asarray(line.points_patient, dtype=np.float64),
        tangents=np.asarray(line.tangents_patient, dtype=np.float64),
        laterals=np.asarray(line.laterals_patient, dtype=np.float64),
        binormals=np.asarray(line.binormals_patient, dtype=np.float64),
    )


def reslice_cpr(
    volume: np.ndarray,
    geometry: VolumeGeometry,
    path,
    *,
    step_mm: float = 0.5,
    width_mm: float = 40.0,
    angle_radians: float = 0.0,
    projection: str = "thin",
    thickness_mm: float = 0.0,
) -> CurvedStrip:
    try:
        sampled = _core_reslice_cpr(
            volume,
            geometry.ijk_to_world,
            path,
            path_id="cpr",
            step_mm=float(step_mm),
            width_mm=float(width_mm),
            angle_radians=float(angle_radians),
            projection=projection,  # type: ignore[arg-type]
            thickness_mm=float(thickness_mm),
        )
        grid = cpr_grid(path, step_mm, width_mm, angle_radians)
    except (CprError, RadForgeValueError, ValueError) as exc:
        raise _translate_cpr_error(exc) from exc
    return CurvedStrip(
        distances_mm=grid.distances_mm,
        offsets_mm=grid.offsets_mm,
        centers=grid.centers,
        tangents=grid.tangents,
        laterals=grid.laterals,
        binormals=grid.binormals,
        pixels=np.asarray(sampled.pixels, dtype=np.float32),
    )
