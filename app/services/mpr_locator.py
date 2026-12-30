"""Validate both presented views on either side of a bounded projection."""
from __future__ import annotations

import base64
from copy import copy
from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING

import numpy as np
from fastapi import HTTPException
from PIL import Image

from app.models.viewer import MprSegmentationState
from app.schemas.slice import MprLocatorRequest, MprLocatorResponse
from app.services.selection_projection import UnavailableProjection, project_selection
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry

if TYPE_CHECKING:
    from app.services.viewer_service import ViewerService
    from app.models.viewer import SeriesRecord


@dataclass(frozen=True)
class _Binding:
    series: SeriesRecord
    state: MprSegmentationState
    camera: tuple[float, ...]
    width: int
    height: int
    revisions: tuple[int | None, int | None]
    pet_unit: str


def _binding(service: ViewerService, request: MprLocatorRequest, workspace: str) -> _Binding:
    # Match by live owner and both revisions. Do not use a series-wide
    # segmentation fallback, even for another open view of the same study.
    with series_registry.publication_guard(), view_registry.publication_guard():
        view = view_registry.get(request.view_id, workspace_id=workspace)
        plane = view_registry.get(request.mpr_view_id, workspace_id=workspace)
        group = plane.view_group
        if (not service._is_3d_view_type(view.view_type) or not service._is_mpr_view_type(plane.view_type)
                or group is None or group.group_type != "mpr" or view.series_id != plane.series_id
                or group.series_id != plane.series_id or group.workspace_id != workspace
                or plane.uses_four_d_source or view.uses_four_d_source):
            raise HTTPException(409, "Views are not part of the same MPR source.")
        series = series_registry.get(view.series_id, workspace_id=workspace)
        state = group.mpr_segmentation
        if (not view.is_initialized or not plane.is_initialized or not view.volume_camera
                or group.pending_mpr_reanchor is not None or not state.statistics_confirmed
                or group.mpr_revision != request.expected_mpr_revision
                or state.client_revision != request.client_revision
                or view.volume_camera[0] != request.frame_id
                or service._volume_clip_token(view, *view.volume_camera) != request.volume_clip_token
                or service._build_remote_frame_identity(view, series) != (request.frame_id, request.data_version)):
            raise HTTPException(409, "The displayed volume or selection has changed.")
        if (view.volume_remove_bed or view.volume_clip_points or not state.enabled
                or not view.width or not view.height):
            raise HTTPException(422, "This view cannot show a complete selection projection.")
        return _Binding(series, state, view.volume_camera[1], view.width, view.height,
                        (view.source_revision, plane.source_revision), group.pet_unit)


def _styled(state: MprSegmentationState, request: MprLocatorRequest) -> MprSegmentationState:
    """A local colour edit changes no measurements or stored selection."""
    if request.palette is None and request.opacity is None:
        return state
    result = copy(state)
    if request.opacity is not None:
        result.opacity = request.opacity
    if request.palette is None:
        return result
    colors = {(entry.kind, entry.id): entry.color for entry in request.palette}
    regions = [copy(item) for item in state.threshold_regions]
    spheres = [copy(item) for item in (state.voi_spheres or ([state.voi_sphere] if state.voi_sphere else []))]
    if len(colors) != len(request.palette):
        raise HTTPException(409, "Duplicate selection colour.")
    for kind, items in (("box", regions), ("sphere", spheres)):
        for item in items:
            if item.enabled:
                color = colors.pop((kind, item.id), None)
                if color is None:
                    raise HTTPException(409, "Missing selection colour.")
                item.color = color
    if colors:
        raise HTTPException(409, "The visible selections have changed.")
    result.threshold_regions, result.voi_spheres = regions, spheres
    result.voi_sphere = None
    return result


def request_locator(service: ViewerService, request: MprLocatorRequest, workspace: str) -> MprLocatorResponse:
    bound = _binding(service, request, workspace)
    selection = _styled(bound.state, request)
    volume = service._get_series_volume(bound.series)
    if service._is_pet_series(bound.series):
        display = service._build_fusion_pet_display_volume(bound.series, volume, bound.pet_unit)
        if display.unit != bound.pet_unit:
            raise HTTPException(409, "The PET selection unit has changed.")
        volume = display.volume
    geometry = service._get_series_volume_geometry(bound.series, volume.shape)
    try:
        rgba = project_selection(selection, volume, geometry, bound.camera,
                                 width=bound.width, height=bound.height)
    except UnavailableProjection as exc:
        raise HTTPException(422, "The complete selection is unavailable for this projection.") from exc
    encoded = ""
    if np.any(rgba[:, :, 3]):
        output = BytesIO()
        Image.fromarray(rgba).save(output, format="PNG", compress_level=2)
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
    current = _binding(service, request, workspace)
    if (current.series is not bound.series or current.state is not bound.state
            or current.revisions != bound.revisions or current.pet_unit != bound.pet_unit):
        raise HTTPException(409, "The source or the selection changed during projection.")
    return MprLocatorResponse(**request.model_dump(), png=encoded)
