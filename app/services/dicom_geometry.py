from __future__ import annotations

from typing import Any

import numpy as np
from isotome_core.dicom_grid import get_standardized_axis_mapping
from isotome_core.pet_grid import PetGridPlan, resample_pet_planes


def get_dataset_orientation(dataset: Any) -> np.ndarray | None:
    value = getattr(dataset, "ImageOrientationPatient", None)
    if value is None or len(value) < 6:
        return None
    try:
        orientation = np.asarray([float(item) for item in value[:6]], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return orientation if np.all(np.isfinite(orientation)) else None


def get_dataset_position(dataset: Any) -> np.ndarray | None:
    value = getattr(dataset, "ImagePositionPatient", None)
    if value is None or len(value) < 3:
        return None
    try:
        position = np.asarray([float(item) for item in value[:3]], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return position if np.all(np.isfinite(position)) else None


def stack_patient_axes(dataset: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """IOP directions for increasing pixel column and row, independent of IPP."""
    try:
        iop = np.asarray(getattr(dataset, "ImageOrientationPatient", None), dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if iop.shape != (6,) or not np.isfinite(iop).all():
        return None
    col, row = iop[:3], iop[3:]
    if (not np.isclose(np.linalg.norm(col), 1, atol=1e-4)
            or not np.isclose(np.linalg.norm(row), 1, atol=1e-4)
            or abs(float(np.dot(col, row))) > 1e-4):
        return None
    return col, row


def normalize_vector(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        return None
    return vector / norm


def build_standardized_volume(
    slice_entries: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]],
    *,
    logger: Any,
    pet_grid: PetGridPlan | None = None,
) -> np.ndarray:
    orientation = next((item[1] for item in slice_entries if item[1] is not None), None)
    if orientation is None:
        return np.stack([item[0] for item in slice_entries], axis=0).astype(np.float32)

    axis_mapping = get_standardized_axis_mapping(orientation)
    if axis_mapping is None:
        return np.stack([item[0] for item in slice_entries], axis=0).astype(np.float32)

    positions = [item[2] for item in slice_entries]
    if pet_grid is not None:
        ordered_entries = [slice_entries[i] for i in pet_grid.order]
    elif any(position is None for position in positions):
        ordered_entries = slice_entries
    else:
        ordered_entries = sorted(
            slice_entries,
            key=lambda item: float(np.dot(item[2], axis_mapping.slice_direction)) if item[2] is not None else 0.0,
        )

    raw_volume = np.stack([item[0] for item in ordered_entries], axis=0).astype(np.float32)
    if pet_grid is not None:
        raw_volume = resample_pet_planes(raw_volume, pet_grid)
    volume = np.transpose(raw_volume, axes=axis_mapping.transpose_order)
    for axis, sign in enumerate(axis_mapping.canonical_signs):
        if sign < 0:
            volume = np.flip(volume, axis=axis)

    logger.info(
        "standardized MPR volume shape=%s raw_axes=%s canonical_signs=%s row_dir=%s col_dir=%s slice_dir=%s",
        volume.shape,
        axis_mapping.patient_axes,
        axis_mapping.canonical_signs,
        np.round(axis_mapping.row_direction, 4).tolist(),
        np.round(axis_mapping.column_direction, 4).tolist(),
        np.round(axis_mapping.slice_direction, 4).tolist(),
    )
    return volume.astype(np.float32, copy=False)
