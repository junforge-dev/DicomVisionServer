"""Fusion gestures in a frozen CT patient plane, independent of presentation."""

from dataclasses import dataclass

import numpy as np
from fastapi import HTTPException

from app.models.viewer import FusionRegistrationState
from app.services.viewer_fusion import build_ct_axial_plane


@dataclass
class PatientFusionDrag:
    interaction_id: str
    view_id: str
    start_revision: int
    last_revision: int
    operation: str
    anchor: np.ndarray
    pivot: np.ndarray
    center: np.ndarray
    row: np.ndarray
    col: np.ndarray
    origin: tuple[float, float, float]
    last_angle: float | None
    angle: float = 0.0


def _point(value):
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise HTTPException(422, "Fusion interaction requires finite patient coordinates")
    return point


def _angle(point, pivot, row, col):
    delta = point - pivot
    x, y = float(delta @ col), float(delta @ row)
    return float(np.arctan2(y, x)) if np.hypot(x, y) > 1e-6 else None


def apply_patient_fusion_registration(service, view, payload):
    group = view.view_group
    operation = payload.sub_op_type or "translate"
    if operation not in {"translate", "rotate"} or payload.action_type not in {"start", "move", "end"}:
        raise HTTPException(422, "Unsupported patient registration gesture")
    if not payload.interaction_id or payload.expected_fusion_revision is None:
        raise HTTPException(422, "Patient registration requires an interaction and sampling revision")
    point = _point(payload.patient_point)
    if payload.action_type == "start":
        if payload.expected_fusion_revision != group.fusion_revision:
            raise HTTPException(409, "Fusion geometry has changed")
        _, ct_series, _ = service._resolve_fusion_group_series(view)
        volume = service._get_series_volume(ct_series)
        geometry = service._get_series_volume_geometry(ct_series, volume.shape)
        plane = build_ct_axial_plane(geometry, volume.shape, group.fusion_axial_index)
        anchor, pivot = _point(payload.patient_anchor), _point(payload.patient_pivot)
        registration = group.fusion_registration
        service._fusion_patient_drags[group.group_id] = PatientFusionDrag(
            payload.interaction_id, view.view_id, group.fusion_revision, group.fusion_revision,
            operation, anchor, pivot, plane.cursor_center_world.copy(),
            plane.row_world.copy(), plane.col_world.copy(),
            (registration.translate_row_mm, registration.translate_col_mm, registration.rotation_degrees),
            _angle(anchor, pivot, plane.row_world, plane.col_world),
        )
        # Numeric previews resample the registered layer; never build a legacy canvas cache.
        service._fusion_registration_preview_drags.pop(group.group_id, None)
        service._clear_fusion_registration_overlay_frame_locks(group)
        return True

    drag = service._fusion_patient_drags.get(group.group_id)
    if (drag is None or drag.interaction_id != payload.interaction_id or drag.view_id != view.view_id
            or drag.start_revision != payload.expected_fusion_revision or drag.operation != operation
            or drag.last_revision != group.fusion_revision):
        raise HTTPException(409, "Registration gesture is stale; start again on the current frame")
    row, col, rotation = drag.origin
    if operation == "translate":
        delta = point - drag.anchor
        row += float(delta @ drag.row)
        col += float(delta @ drag.col)
    else:
        angle = _angle(point, drag.pivot, drag.row, drag.col)
        if angle is not None and drag.last_angle is not None:
            delta = angle - drag.last_angle
            drag.angle += float(np.arctan2(np.sin(delta), np.cos(delta)))
        drag.last_angle = angle
        pivot_delta = drag.pivot - drag.center
        pivot_row, pivot_col = float(pivot_delta @ drag.row), float(pivot_delta @ drag.col)
        cos, sin = np.cos(drag.angle), np.sin(drag.angle)
        row, col = (
            pivot_row + sin * (col - pivot_col) + cos * (row - pivot_row),
            pivot_col + cos * (col - pivot_col) - sin * (row - pivot_row),
        )
        rotation += float(np.rad2deg(drag.angle))
    group.fusion_registration = FusionRegistrationState(
        translate_row_mm=float(row), translate_col_mm=float(col), rotation_degrees=float(rotation), saved=False,
    )
    group.fusion_revision += 1
    drag.last_revision = group.fusion_revision
    if payload.action_type == "end":
        service._fusion_patient_drags.pop(group.group_id, None)
    for peer in service._get_group_views(view):
        service._sync_fusion_view_state_from_group(peer)
        peer.is_initialized = True
    return True
