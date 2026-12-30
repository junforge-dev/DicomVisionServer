"""Fusion gestures in a frozen CT patient plane, independent of presentation."""

from dataclasses import dataclass

import numpy as np
from fastapi import HTTPException

from app.models.viewer import FusionRegistrationState
from app.services.mpr import PlanePose
from app.services.viewer_fusion import build_ct_axial_plane


class ManualRegistrationRejected(HTTPException):
    def __init__(self, *, disabled: bool) -> None:
        super().__init__(409, detail={
            "code": "manual-registration-disabled" if disabled else "registration-gesture-expired",
            "message": "Manual fusion registration is disabled." if disabled else "Restart the registration gesture.",
        })


def registration_drag_key(payload):
    return payload.view_id, (payload.sub_op_type or "translate").strip().lower(), payload.interaction_id


def expired_canvas_drag(group, payload) -> bool:
    return (
        getattr(group, "fusion_manual_registration", None) is True
        and payload.coordinate_space != "patient-lps"
        and payload.action_type in {"move", "end"}
        and group.fusion_manual_drag != registration_drag_key(payload)
    )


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
    sampling_sign: int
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


def sampling_angle_sign(plane: PlanePose) -> int:
    """Convert displayed column-to-row turns to the existing .br sampling convention."""
    # The stored rotation maps CT output samples into PET, so its effect on
    # visible landmarks is the inverse rotation around the slice axis. The
    # slice direction may point either way relative to the two in-plane axes.
    orientation = float(np.cross(plane.col_world, plane.row_world) @ plane.normal_world)
    if not np.isfinite(orientation) or abs(orientation) < 1e-6:
        raise HTTPException(422, "Fusion registration requires a valid CT plane")
    return -1 if orientation > 0 else 1


def rotate_around_registration_pivot(
    origin: tuple[float, float, float],
    pivot_row: float,
    pivot_col: float,
    turn_degrees: float,
    sampling_sign: int,
) -> tuple[float, float, float]:
    """Rotate translation in the displayed CT plane, but store the inverse sampling angle."""
    row, col, rotation = origin
    angle = np.deg2rad(turn_degrees)
    cos, sin = float(np.cos(angle)), float(np.sin(angle))
    dx, dy = col - pivot_col, row - pivot_row
    return (
        pivot_row + sin * dx + cos * dy,
        pivot_col + cos * dx - sin * dy,
        rotation + sampling_sign * turn_degrees,
    )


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
            sampling_angle_sign(plane),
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
        row, col, rotation = rotate_around_registration_pivot(
            drag.origin, pivot_row, pivot_col, float(np.rad2deg(drag.angle)), drag.sampling_sign,
        )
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
