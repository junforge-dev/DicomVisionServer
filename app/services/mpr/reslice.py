"""MPR planar & thick-slab reslicing backed by isotome_core.sampling."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from isotome_core.model.dicom_types import PixelSpacing
from isotome_core.sampling import MipConfig as _CoreMipConfig
from isotome_core.sampling import PlanePose as _CorePlanePose
from isotome_core.sampling import reslice_plane as _core_reslice_plane

from .geometry import VolumeGeometry
from .planes import PlanePose

DEFAULT_MIP_ALGORITHM = "maximum"


@dataclass(frozen=True)
class MipConfig:
    enabled: bool = False
    algorithm: str = DEFAULT_MIP_ALGORITHM
    thickness: int = 1
    max_samples: int | None = None


def reslice_plane(
    volume: np.ndarray,
    geometry: VolumeGeometry,
    plane: PlanePose,
    mip: MipConfig | None,
    interpolation_order: int = 1,
    *,
    boundary_mode: str = "nearest",
    boundary_cval: float = 0.0,
    ignore_invalid: bool = False,
) -> np.ndarray:
    height, width = plane.output_shape
    core_pose = _CorePlanePose(
        center_patient=(
            float(plane.center_world[0]),
            float(plane.center_world[1]),
            float(plane.center_world[2]),
        ),
        row_direction_patient=(
            float(plane.row_world[0]),
            float(plane.row_world[1]),
            float(plane.row_world[2]),
        ),
        col_direction_patient=(
            float(plane.col_world[0]),
            float(plane.col_world[1]),
            float(plane.col_world[2]),
        ),
        normal_patient=(
            float(plane.normal_world[0]),
            float(plane.normal_world[1]),
            float(plane.normal_world[2]),
        ),
        width=int(width),
        height=int(height),
        spacing=PixelSpacing(
            row=float(plane.pixel_spacing_row_mm),
            column=float(plane.pixel_spacing_col_mm),
        ),
    )
    if mip is not None and mip.enabled and float(mip.thickness) > 0.0:
        alg = str(mip.algorithm or DEFAULT_MIP_ALGORITHM)
        mode = alg if alg in ("maximum", "minimum", "average", "sum") else DEFAULT_MIP_ALGORITHM
        core_mip = _CoreMipConfig(
            mode=mode,  # type: ignore[arg-type]
            thickness_mm=float(mip.thickness),
            max_samples=mip.max_samples,
        )
    else:
        core_mip = None

    sampled = _core_reslice_plane(
        volume,
        geometry.ijk_to_world,
        core_pose,
        core_mip,
        interpolation_order=max(0, min(int(interpolation_order), 1)),
        boundary_mode="constant" if boundary_mode == "constant" else "nearest",
        boundary_cval=float(boundary_cval),
        ignore_invalid=ignore_invalid,
        # Quantitative MPR preserves missing source neighborhoods; CPR uses
        # the kernel's finite-neighbor interpolation for its curved reference.
        renormalize_missing=False,
    )
    return np.asarray(sampled.pixels, dtype=np.float32)
