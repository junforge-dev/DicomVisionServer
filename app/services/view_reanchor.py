"""Keep live views attached to their source when a scan inserts or replaces slices."""
from __future__ import annotations

from copy import copy, deepcopy

from fastapi import HTTPException
import numpy as np

from app.models.viewer import MprSegmentationState, SeriesRecord, ViewRecord, WindowState
from app.services.four_d_service import four_d_service, require_phase_source
from app.services.mpr.geometry import world_to_ijk_point
from app.services.series_references import has_report_geometry
from app.services.mpr_intensity import source_intensity
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.view_group_registry import view_group_registry


def _phase(series: SeriesRecord):
    if series.is_virtual:
        return (series.source_series_id, series.four_d_phase_sort_value,
                series.four_d_phase_label_value, series.four_d_phase_source)
    phase = four_d_service.extract_phase_from_text(series.series_description, series.instances[0].path.stem)
    return phase.label_value if phase is not None else None


def _same_source(old: SeriesRecord, new: SeriesRecord) -> bool:
    return bool(
        old.instances and new.instances
        and old.workspace_id == new.workspace_id
        and old.study_instance_uid and old.study_instance_uid == new.study_instance_uid
        and old.series_instance_uid and old.series_instance_uid == new.series_instance_uid
        and old.modality == new.modality
        and old.source_patient_key is not None and old.source_patient_key == new.source_patient_key
        and old.is_virtual == new.is_virtual and _phase(old) == _phase(new)
    )


def _restore_original(view: ViewRecord, old: SeriesRecord, new: SeriesRecord) -> None:
    i = view.current_index
    if not _same_source(old, new) or not 0 <= i < len(old.instances):
        view.is_initialized = False
        return
    original = old.instances[i]
    sop = original.sop_instance_uid
    if (sop and original.content_digest and sop not in old.ambiguous_sop_instance_uids
            and sop not in new.ambiguous_sop_instance_uids):
        for j, item in enumerate(new.instances):
            if sop == item.sop_instance_uid and original.content_digest == item.content_digest:
                view.current_index = j
                return
    # A replaced image must not inherit the index of a different plane or a
    # window in a different output domain. Its drawings are checked separately.
    if (len(new.instances) != len(old.instances)
            or not sop or sop != new.instances[i].sop_instance_uid
            or original.window_domain != new.instances[i].window_domain
            or original.pet_quantification != new.instances[i].pet_quantification):
        view.is_initialized = False


def notify_registered_views(
    workspace: str, replacements: dict[str, tuple[SeriesRecord, SeriesRecord]],
    *, removed: set[str] | None = None, invalidated_phases: set[str] | None = None,
) -> None:
    """Called under the series guard. Use registered metadata only, never image IO."""
    # PR attachments, neighbour compatibility and mask bookkeeping alone do
    # not move an image. Compare digests only on registration, never on scroll.
    replaced = {sid for sid, (old, new) in replacements.items()
                if len(old.instances) != len(new.instances)
                or any(a.content_digest != b.content_digest for a, b in zip(old.instances, new.instances))}
    affected = replaced | (removed or set())
    invalidated_phases = invalidated_phases or set()
    if not affected and not invalidated_phases:
        return
    for sid in replaced:
        replacements[sid][1].fusion_source_replaced = True
    groups = set()
    with view_registry.publication_guard():
        if affected:
            view_group_registry.retire_fusion_sources(workspace, affected)
        for view in view_registry.list_all(workspace):
            # A new conflicting phase can withdraw an unchanged sibling while
            # its bytes are being encoded. Only a 4D view depends on that link.
            phase_withdrawn = view.uses_four_d_source and view.series_id in invalidated_phases
            if phase_withdrawn or view.series_id in affected or view.secondary_series_id in affected:
                view.source_revision = (view.source_revision or 0) + 1
                if view.view_type == "3D":
                    # Voxel coordinates cannot follow a replacement or a changed grid.
                    view.volume_camera = None
                    view.clear_volume_clip()
            if view.series_id not in replaced:
                continue
            old, new = replacements[view.series_id]
            if view.view_type in {"Stack", "PET"}:
                # Even the same SOP and calibration may have a corrected VOI.
                if view.view_type == "Stack":
                    view.scalar_window.source_window = None
                if view.is_initialized:
                    _restore_original(view, old, new)
                continue
            group = view.view_group
            if group is None or group.group_type != "mpr":
                continue
            same = _same_source(old, new)
            same_domain = (same and old.instances[0].window_domain == new.instances[0].window_domain
                           and old.instances[0].pet_quantification == new.instances[0].pet_quantification)
            if not same_domain:
                view.is_initialized = False
                group.window = WindowState()
                group.pet_control_window_max = None
                group.mpr_segmentation = MprSegmentationState()
            if group.group_id in groups:
                continue
            groups.add(group.group_id)
            uid = old.instances[0].frame_of_reference_uid if same else None
            if not (group.mpr_cursor_grid and group.mpr_cursor_grid[2]
                    and has_report_geometry(old, uid) and has_report_geometry(new, uid)):
                group.mpr_cursor = None
            group.crosshair_drag_active = False
            group.crosshair_drag_origin_center = group.crosshair_drag_origin_image = None
            group.rotation_drag = group.numeric_crosshair_drag = None
            group.mpr_revision += 1
            group.mpr_sampling_revision += 1
            group.pending_mpr_reanchor = object()


def copy_region_definitions(previous: MprSegmentationState, *, same_grid: bool) -> MprSegmentationState:
    """Copy the physical definitions, never the old masks or statistics."""
    state = copy(previous)
    state.intensity_context = copy(previous.intensity_context)
    # The deprecated VOI box uses fractional image indices, not patient LPS.
    state.voi_box = copy(previous.voi_box) if same_grid else None
    state.legacy_enabled = same_grid and previous.legacy_enabled
    state.threshold_regions = [copy(r) for r in previous.threshold_regions]
    for region in state.threshold_regions:
        region.box = copy(region.box)
        region.stats = None
        region.authoritative_geometry = region.authoritative_mask = region.authoritative_mask_origin = None
    state.voi_spheres, state.voi_sphere = deepcopy((previous.voi_spheres, previous.voi_sphere))
    for sphere in state.voi_spheres:
        sphere.stats = None
    if state.voi_sphere is not None:
        state.voi_sphere.stats = None
    return state


def _resample_regions(service, view, series, previous, *, same_grid: bool):
    state = copy_region_definitions(previous, same_grid=same_grid)
    service._refresh_mpr_segmentation_stats_for_view(view, state, series=series)
    return state


def phase_regions(service, target, series, source_group, target_geometry):
    """The pose is compatible, but the target still owns the intensity scale."""
    group = target.view_group
    previous = source_group.mpr_segmentation
    existing = group.mpr_segmentation
    if group.mpr_cursor is None:
        existing = copy(existing)
        existing.intensity_context = source_intensity(service, series, group.pet_unit)
    src, dst = previous.intensity_context, existing.intensity_context
    if (src.modality, src.value_type, src.unit) != (dst.modality, dst.value_type, dst.unit):
        return existing
    if source_group.series_id == series.series_id:
        return deepcopy(previous)
    # A legacy unnamed frame can still be scrolled in sync on identical
    # grids, but is not enough evidence to transfer patient-space regions.
    if not series.instances[0].frame_of_reference_uid or dst.value_type == "source":
        return existing
    return _resample_regions(service, target, series, previous,
                             same_grid=source_group.mpr_cursor_grid == target_geometry.grid_key())


def patient_cursor_in_grid(service, view: ViewRecord, center, geometry, shape) -> bool:
    """Check the sampled patient point, even when the displayed model is rotated."""
    rotation, pivot = service._resolve_mpr_measurement_model_transform(view, fallback_pivot_world=center)
    point = world_to_ijk_point(geometry, pivot + rotation.T @ (center - pivot))
    return bool(np.all(point >= -1e-6) and np.all(point <= np.asarray(shape) - 1 + 1e-6))


def refresh_mpr_cursor(service, view: ViewRecord, series: SeriesRecord | None = None) -> None:
    """Resolve the world point once per live group, not on a private render copy."""
    if getattr(view, "uses_four_d_source", False):
        if series is None:
            series = series_registry.get(view.series_id, workspace_id=view.workspace_id)
        require_phase_source(series)
    group = view.view_group
    if group is None or getattr(group, "pending_mpr_reanchor", None) is None:
        return
    pending = group.pending_mpr_reanchor
    if series is None:
        series = series_registry.get(view.series_id, workspace_id=view.workspace_id)
    # Invalid intermediate scans must not consume the pending point. A later
    # repair can still restore it. Never hold either publication lock here.
    volume = service._get_series_volume(series)
    shape = volume.shape
    geometry = service._get_series_volume_geometry(series, shape)
    source_window = (service._scalar_mpr_source_window(series, volume)
                     if group.window.source_window is not None else None)
    cursor = None
    if group.mpr_cursor is not None and geometry.patient_referenced:
        previous = service._deserialize_mpr_cursor_record(group.mpr_cursor)
        if patient_cursor_in_grid(service, view, previous.center_world, geometry, shape):
            cursor = previous
            state = _resample_regions(service, view, series, group.mpr_segmentation,
                                      same_grid=group.mpr_cursor_grid == geometry.grid_key())
    if cursor is None:
        intensity = source_intensity(service, series, group.pet_unit)
    with series_registry.publication_guard(), view_registry.publication_guard():
        if group.pending_mpr_reanchor is None:
            return
        if (group.pending_mpr_reanchor is not pending
                or series_registry.get(view.series_id, workspace_id=view.workspace_id) is not series):
            raise HTTPException(409, "Source changed while restoring the active image. Retry.")
        if cursor is not None:
            service._sync_group_from_mpr_cursor(group, cursor, geometry, shape)
            group.mpr_segmentation = state
        else:
            service._reset_mpr_group_geometry(group, shape, geometry=geometry, active_viewport=group.active_viewport)
            group.mpr_segmentation.intensity_context = intensity
        if source_window is not None:
            # Rebase reset/drag limits without overwriting a user's active WW/WL.
            group.window.source_window = source_window
        group.pending_mpr_reanchor = None


def require_current_snapshot(view: ViewRecord) -> None:
    """Discard work queued before a rescan, including a rescan during encoding."""
    revision = getattr(view, "source_revision", None)
    if revision is None:
        return
    if getattr(view, "uses_four_d_source", False):
        require_phase_source(series_registry.get(view.series_id, workspace_id=view.workspace_id))
    require_current_revision(view.view_id, view.workspace_id, revision)


def require_current_revision(view_id: str, workspace_id: str, revision: int) -> None:
    """Only the live view is consulted here. No series or pixel I/O."""
    current = view_registry.get(view_id, workspace_id=workspace_id)
    if current.source_revision != revision:
        raise HTTPException(409, "Image source changed while rendering. Retry the current view.")


def copy_display_view(view: ViewRecord) -> ViewRecord:
    """Capture the small set of fields committed together during a PET unit change."""
    group = view.view_group
    if group is not None and group.group_type == "mpr" and group.mpr_segmentation.intensity_context.modality == "PT":
        with view_registry.publication_guard():
            view = copy(view)
            view.view_group = copy(group)
            view.view_group.window = copy(group.window)
            view.pet_unit, view.pet_unit_label = group.pet_unit, group.pet_unit_label
    # A full mask can be large. Never copy its voxels while holding the guard.
    return deepcopy(view)
