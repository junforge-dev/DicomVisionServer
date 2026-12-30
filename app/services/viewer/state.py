from __future__ import annotations

"""View initialization, reset, PET, and shared state handling."""

from app.services.pet_quantification import shared_pet_quantification_context
from app.services.mpr_intensity import source_intensity
from app.services.view_reanchor import patient_cursor_in_grid, phase_regions, refresh_mpr_cursor
from app.services.volume_render_config import registered_volume_stats
from app.services.volume_rendering.camera_math import DEFAULT_ROTATION_QUATERNION
from contextlib import contextmanager
from dataclasses import replace
from app.schemas.view import ExpectedFusionRegistration
from app.services.series_references import fusion_source_fingerprint, require_compatible_fusion_sources
from app.services.viewer.shared import *  # noqa: F403
from app.services.mr_display import finite_pixel_range
from app.services.four_d_service import (
    PHASE_GEOMETRY_REQUIRED, compatible_phase_geometry, require_phase_source, same_phase_owner,
)


class ViewerStateMixin:
    # PET acquisitions are often reconstructed on a small matrix (for example
    # 70 x 140).  Fit is based on physical pixel spacing and needs to be able
    # to exceed the old 10x interaction ceiling on a workstation viewport.
    # Leave a tiny rounding-safe perimeter, but never deliberately under-fit
    # the image merely because it is PET.
    _PET_AUTO_FIT_MARGIN = 0.98

    def _render_by_view_type(
        self,
        view: ViewRecord,
        image_format: ImageFormat = "webp",
        *,
        fast_preview: bool = False,
        fast_preview_full_resolution: bool = False,
        metadata_mode: str = "full",
        progress_callback: ViewRenderProgressCallback | None = None,
        raw_3d_output: bool = False,
    ) -> RenderedImageResult:
        revision = getattr(view, "source_revision", None)
        result = render_by_view_type(
            self,
            view,
            image_format=image_format,
            fast_preview=fast_preview,
            fast_preview_full_resolution=fast_preview_full_resolution,
            metadata_mode=metadata_mode,
            progress_callback=progress_callback,
            raw_3d_output=raw_3d_output,
        )
        return replace(result, source_revision=revision) if revision is not None else result

    def _emit_render_progress(
        self,
        progress_callback: ViewRenderProgressCallback | None,
        phase: str,
        *,
        progress_percent: int | float | None = None,
        loaded_count: int | None = None,
        total_count: int | None = None,
        message: str | None = None,
    ) -> None:
        if progress_callback is None:
            return

        payload: dict[str, object] = {"phase": phase}
        if progress_percent is not None:
            payload["progressPercent"] = max(0, min(100, int(round(float(progress_percent)))))
        if loaded_count is not None:
            payload["loadedCount"] = max(0, int(loaded_count))
        if total_count is not None:
            payload["totalCount"] = max(0, int(total_count))
        if message:
            payload["message"] = message

        try:
            progress_callback(payload)
        except Exception as exc:
            logger.debug("render progress callback failed error_type=%s", type(exc).__name__)

    def _cached_source_window(self, cached: CachedDicom) -> tuple[float, float]:
        width = getattr(cached, "window_width", None) or self._derive_default_window_width(cached)
        center = getattr(cached, "window_center", None)
        return width, center if center is not None else self._derive_default_window_center(cached)

    def _ensure_stack_window_domain(self, view: ViewRecord, instance: InstanceRecord, cached=None) -> None:
        """Keep a manual window within its unit, including across different slopes."""
        if view.view_type != "Stack":
            return
        domain = instance.window_domain
        if view.stack_window_domain is not None and domain != view.stack_window_domain:
            if cached is None:
                cached = compat.dicom_cache.get_registered(instance)
            view.scalar_window.reset_source(*self._cached_source_window(cached))
            view.prefer_voi_lut = True
            view.drag_origin_window_width = view.drag_origin_window_center = None
        else:
            # A same-domain scroll carries the display but changes the source.
            # Defer reading the slice until render or an actual window gesture.
            view.scalar_window.source_window = self._cached_source_window(cached) if cached is not None else None
        view.stack_window_domain = domain

    def _handle_scroll(self, view: ViewRecord, series: SeriesRecord, scroll: int) -> None:
        if not self._is_mpr_view_type(view.view_type):
            next_index = max(0, min(view.current_index + scroll, len(series.instances) - 1))
            if not series.instances or not series.instances[next_index].sop_instance_uid:
                raise HTTPException(status_code=400, detail="DICOM instance does not contain SOPInstanceUID")
            self._ensure_stack_window_domain(view, series.instances[next_index])
            view.current_index = next_index
            return

        volume = self._get_series_volume(series)
        target_viewport = self._resolve_mpr_viewport(view)
        if view.view_group is not None:
            group = view.view_group
            pose_context = self._build_mpr_pose_context(view, volume.shape, series=series)
            plane_pose = pose_context.poses[target_viewport]
            delta_world = (
                np.asarray(plane_pose.normal_world, dtype=np.float64)
                * spacing_along_world_direction(pose_context.geometry, plane_pose.normal_world)
                * float(scroll)
            )
            next_cursor = translate_cursor(pose_context.cursor, delta_world, pose_context.geometry)
            self._sync_group_from_mpr_cursor(group, next_cursor, pose_context.geometry, volume.shape)
        else:
            depth, height, width = volume.shape
            if target_viewport == MPR_VIEWPORT_CORONAL:
                view.mpr_coronal_index = max(0, min(view.mpr_coronal_index + scroll, height - 1))
            elif target_viewport == MPR_VIEWPORT_SAGITTAL:
                view.mpr_sagittal_index = max(0, min(view.mpr_sagittal_index + scroll, width - 1))
            else:
                view.mpr_axial_index = max(0, min(view.mpr_axial_index + scroll, depth - 1))
        view.is_initialized = True

    def _initialize_viewport(self, view: ViewRecord, *, keep_slice: bool = False) -> None:
        ensure_view_size(view)

        series = compat.series_registry.get(view.series_id)
        # First open chooses a representative plane. Display reset is not a
        # navigation operation and must use the actual selected SOP's VOI.
        view.current_index = (
            max(0, min(view.current_index, len(series.instances) - 1))
            if keep_slice else self._resolve_representative_stack_index(series)
        )
        instance = series.instances[view.current_index]
        if not instance.sop_instance_uid:
            raise HTTPException(status_code=400, detail="DICOM instance does not contain SOPInstanceUID")

        cached = compat.dicom_cache.get_registered(instance)
        image_height, image_width = cached.source_pixels.shape[:2]
        view.zoom = self._calculate_stack_fit_zoom_for_size(view, series, cached=cached)
        view.offset_x = 0.0
        view.offset_y = 0.0
        view.rotation_degrees = 0
        # A Stack starts in grayscale, but a palette operation may already
        # have been acknowledged while the pane was waiting for its size.
        view.prefer_voi_lut = True
        view.stack_window_domain = instance.window_domain
        view.scalar_window.reset_source(*self._cached_source_window(cached))
        self._reset_drag_state(view)
        logger.info(
            "viewport initialized view_id=%s image_width=%s image_height=%s zoom=%.4f ww=%s wl=%s",
            view.view_id,
            image_width,
            image_height,
            view.zoom,
            view.window_width,
            view.window_center,
        )

    def _fitted_plane_zoom(
        self,
        view: ViewRecord,
        width: int,
        height: int,
        aspect_x: float,
        aspect_y: float,
        *,
        pet_margin: bool = False,
        canvas_width: int | None = None,
        canvas_height: int | None = None,
    ) -> float:
        """Absolute canvas scale at fit, independent of preview subsampling and device scale."""
        contain = compat.viewport_transformer.calculate_contain_zoom(
            image_width=width,
            image_height=height,
            canvas_width=canvas_width or view.width or width,
            canvas_height=canvas_height or view.height or height,
            pixel_aspect_x=aspect_x,
            pixel_aspect_y=aspect_y,
            clamp_to_interaction_range=not pet_margin,
        )
        if pet_margin:
            return compat.viewport_transformer.clamp_zoom(contain * self._PET_AUTO_FIT_MARGIN)
        return contain

    def _calculate_stack_fit_zoom_for_size(
        self,
        view: ViewRecord,
        series: SeriesRecord,
        *,
        cached: CachedDicom | None = None,
        canvas_width: int | None = None,
        canvas_height: int | None = None,
    ) -> float:
        if cached is None:
            if not series.instances:
                return 1.0
            current_index = max(0, min(int(view.current_index or 0), len(series.instances) - 1))
            instance = series.instances[current_index]
            if not instance.sop_instance_uid:
                return 1.0
            cached = compat.dicom_cache.get_registered(instance)

        image_height, image_width = cached.source_pixels.shape[:2]
        pixel_aspect_x, pixel_aspect_y = self._get_display_aspect_xy_from_spacing(
            self._get_stack_spacing_xy(cached.dataset)
        )
        return self._fitted_plane_zoom(
            view, image_width, image_height, pixel_aspect_x, pixel_aspect_y,
            canvas_width=canvas_width, canvas_height=canvas_height,
        )

    def _resized_stack_zoom(self, view: ViewRecord, *, width: int, height: int) -> float | None:
        """Scale an independent stack relative to its unrotated physical fit.

        The image centre keeps its pan displacement in CSS pixels. Read the
        current slice once so both fits use exactly the same pixel spacing.
        """
        if view.view_group is not None or view.uses_four_d_source or not view.width or not view.height:
            return None
        series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        if not series.instances or self._is_pet_series(series):
            return None
        index = max(0, min(int(view.current_index or 0), len(series.instances) - 1))
        cached = compat.dicom_cache.get_registered(series.instances[index])
        old_fit = self._calculate_stack_fit_zoom_for_size(view, series, cached=cached)
        new_fit = self._calculate_stack_fit_zoom_for_size(
            view, series, cached=cached, canvas_width=width, canvas_height=height,
        )
        return compat.viewport_transformer.clamp_zoom(float(view.zoom) / old_fit * new_fit)

    def _is_stack_view_at_auto_fit_size(
        self,
        view: ViewRecord,
        *,
        canvas_width: int | None,
        canvas_height: int | None,
    ) -> bool:
        if not canvas_width or not canvas_height:
            return False
        if (
            abs(float(view.offset_x)) > 1e-6
            or abs(float(view.offset_y)) > 1e-6
            or int(view.rotation_degrees) != 0
            or bool(view.hor_flip)
            or bool(view.ver_flip)
        ):
            return False

        series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        expected_zoom = self._calculate_stack_fit_zoom_for_size(
            view,
            series,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
        )
        tolerance = max(1e-3, abs(float(expected_zoom)) * 1e-3)
        return abs(float(view.zoom) - float(expected_zoom)) <= tolerance

    def _fit_initialized_stack_view_to_source(self, view: ViewRecord) -> None:
        series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        view.zoom = self._calculate_stack_fit_zoom_for_size(view, series)
        view.offset_x = 0.0
        view.offset_y = 0.0
        self._reset_drag_state(view)
        view.is_initialized = True

    @staticmethod
    def _is_pet_series(series: SeriesRecord | None) -> bool:
        return (
            str(getattr(series, "modality", "") or "").strip().upper() in {"PT", "PET"}
            if series is not None
            else False
        )

    def get_montage_display_config(
        self,
        series_id: str,
        *,
        pet_unit: str | None = None,
        workspace_id: str | None = None,
    ) -> MontageDisplayConfigResponse:
        """Return authoritative display state without creating a mutable viewer view."""

        series = compat.series_registry.get(series_id, workspace_id=workspace_id)
        if not series.is_image_series or not series.instances:
            raise HTTPException(status_code=400, detail="Series does not contain renderable image instances")

        if self._is_pet_series(series):
            native_volume = self._get_series_native_slice_volume(series)
            display = self._build_fusion_pet_display_volume(
                series,
                native_volume,
                pet_unit,
                source_kind="native",
            )
            window_width, window_center = self._derive_default_pet_window_for_display_volume(display)
            _auto_low, auto_high = display.auto_range
            control_window_max = derive_pet_control_range_max(auto_high, display.unit)
            pet_info = self._build_pet_info(
                series,
                display,
                window_width=window_width,
                window_center=window_center,
                pseudocolor_preset=PET_STANDALONE_PSEUDOCOLOR_PRESET,
                control_window_max=control_window_max,
            )
            return MontageDisplayConfigResponse(
                seriesId=series.series_id,
                modality=str(series.modality or "PT"),
                windowInfo=WindowInfo(ww=window_width, wl=window_center),
                petInfo=pet_info,
            )

        _instance, cached = self._get_reference_instance_and_cache(series)
        if cached is None:
            raise HTTPException(status_code=422, detail="Series display metadata could not be decoded")
        window_width = cached.window_width
        window_center = cached.window_center
        if window_width is None or window_center is None:
            pixels = np.asarray(cached.source_pixels)
            if pixels.ndim == 2:
                low, high = compat.series_registry._resolve_thumbnail_window(pixels, window_width, window_center)
                window_width = max(1e-6, high - low)
                window_center = (high + low) / 2.0
            else:
                window_width = 255.0
                window_center = 127.5
        return MontageDisplayConfigResponse(
            seriesId=series.series_id,
            modality=str(series.modality or ""),
            sourceVoiLut=getattr(cached, "voi_lut", None) is not None,
            windowInfo=WindowInfo(ww=window_width, wl=window_center),
        )

    def _initialize_pet_viewport(self, view: ViewRecord, *, keep_slice: bool = False) -> None:
        ensure_view_size(view)

        series = compat.series_registry.get(view.series_id)
        if not self._is_pet_series(series):
            raise HTTPException(status_code=400, detail="PET view requires a PT/PET series")
        if not series.instances:
            raise HTTPException(status_code=400, detail="PET series does not contain image instances")

        pet_volume = self._get_series_native_slice_volume(series)
        pet_display = self._build_fusion_pet_display_volume(
            series,
            pet_volume,
            view.pending_pet_unit,
            source_kind="native",
        )
        view.pet_unit = pet_display.unit
        view.pet_unit_label = pet_display.unit_label
        index = view.current_index if keep_slice else self._resolve_representative_stack_index(series)
        view.current_index = max(0, min(index, pet_display.volume.shape[0] - 1))
        view.zoom = self._calculate_pet_fit_zoom_for_size(view, series, pet_display)
        view.offset_x = 0.0
        view.offset_y = 0.0
        view.rotation_degrees = 0
        view.hor_flip = False
        view.ver_flip = False
        view.pseudocolor_preset = normalize_pseudocolor_preset(
            view.pending_pet_pseudocolor_preset or PET_STANDALONE_PSEUDOCOLOR_PRESET
        )
        view.pending_pet_pseudocolor_preset = None
        auto_low, auto_high = pet_display.auto_range
        view.window_width = auto_high - auto_low
        view.window_center = (auto_high + auto_low) / 2.0
        view.pet_control_window_max = derive_pet_control_range_max(auto_high, pet_display.unit)
        if view.pending_pet_window_min is not None or view.pending_pet_window_max is not None:
            requested_low = float(view.pending_pet_window_min if view.pending_pet_window_min is not None else auto_low)
            requested_high = float(view.pending_pet_window_max if view.pending_pet_window_max is not None else auto_high)
            if requested_high > requested_low:
                view.window_width = requested_high - requested_low
                view.window_center = (requested_high + requested_low) / 2.0
        if view.pending_pet_control_window_max is not None:
            view.pet_control_window_max = max(1e-6, float(view.pending_pet_control_window_max))
        view.pending_pet_unit = None
        view.pending_pet_window_min = None
        view.pending_pet_window_max = None
        view.pending_pet_control_window_max = None
        self._reset_drag_state(view)
        logger.info(
            "PET viewport initialized view_id=%s volume=%s unit=%s zoom=%.4f ww=%s wl=%s",
            view.view_id,
            tuple(int(value) for value in pet_display.volume.shape),
            view.pet_unit,
            view.zoom,
            view.window_width,
            view.window_center,
        )

    def _get_pet_display_shape_and_aspect(
        self,
        series: SeriesRecord,
        pet_display: FusionPetDisplayVolume,
        current_index: int,
    ) -> tuple[int, int, float, float]:
        _, cached = self._get_indexed_instance_and_cache(series, current_index)
        if cached is not None:
            image_height, image_width = cached.source_pixels.shape[:2]
        else:
            image_height = int(pet_display.volume.shape[1]) if pet_display.volume.ndim >= 2 else 1
            image_width = int(pet_display.volume.shape[2]) if pet_display.volume.ndim >= 3 else 1
        spacing_xy = self._get_stack_spacing_xy(cached.dataset) if cached is not None else None
        pixel_aspect_x, pixel_aspect_y = self._get_display_aspect_xy_from_spacing(spacing_xy)
        return image_height, image_width, pixel_aspect_x, pixel_aspect_y

    def _calculate_pet_fit_zoom_for_size(
        self,
        view: ViewRecord,
        series: SeriesRecord,
        pet_display: FusionPetDisplayVolume,
        *,
        canvas_width: int | None = None,
        canvas_height: int | None = None,
    ) -> float:
        current_index = max(0, min(int(view.current_index or 0), len(series.instances) - 1))
        image_height, image_width, pixel_aspect_x, pixel_aspect_y = self._get_pet_display_shape_and_aspect(
            series,
            pet_display,
            current_index,
        )
        return self._fitted_plane_zoom(
            view, image_width, image_height, pixel_aspect_x, pixel_aspect_y,
            pet_margin=True, canvas_width=canvas_width, canvas_height=canvas_height,
        )

    def _initialize_mpr_viewport(self, view: ViewRecord) -> None:
        ensure_view_size(view)

        series = compat.series_registry.get(view.series_id)
        source_volume = self._get_series_volume(series)
        volume = source_volume
        pet_display: FusionPetDisplayVolume | None = None
        if self._is_pet_series(series):
            requested_unit = (
                view.view_group.pet_unit
                if view.view_group is not None and view.view_group.window.window_width is not None
                else None
            )
            pet_display = self._build_fusion_pet_display_volume(series, source_volume, requested_unit)
            volume = pet_display.volume
            view.pet_unit = pet_display.unit
            view.pet_unit_label = pet_display.unit_label
            if view.view_group is not None:
                view.view_group.pet_unit = pet_display.unit
                view.view_group.pet_unit_label = pet_display.unit_label
        if view.view_group is not None:
            if view.view_group.mpr_cursor is None:
                self._reset_mpr_group_geometry(view.view_group, volume.shape, series=series)
        else:
            depth, height, width = volume.shape
            view.mpr_axial_index = depth // 2
            view.mpr_coronal_index = height // 2
            view.mpr_sagittal_index = width // 2
        # First rendering a late pane initializes its camera, not its peers'
        # display or a drag that is already under way on another axis.
        shared_scalar = view.view_group is not None and pet_display is None
        self._reset_mpr_view_display_state(
            view, preserve_window_drag=shared_scalar and view.scalar_window.source_window is not None,
        )
        if pet_display is not None:
            view.pseudocolor_preset = (
                view.view_group.pet_pseudocolor_preset
                if view.view_group is not None
                else PET_STANDALONE_PSEUDOCOLOR_PRESET
            )
        existing_pet_window = (
            (float(view.window_width), float(view.window_center))
            if pet_display is not None and view.window_width is not None and view.window_center is not None
            else None
        )
        if existing_pet_window is not None:
            view.window_width, view.window_center = existing_pet_window
        elif pet_display is not None:
            view.window_width, view.window_center = self._derive_default_pet_window_for_display_volume(pet_display)
        elif shared_scalar:
            window = view.scalar_window
            if window.source_window is None:
                window.source_window = self._scalar_mpr_source_window(series, volume)
            # A preset can have arrived before the group's first frame.
            if window.window_width is None:
                window.window_width = window.source_window[0]
            if window.window_center is None:
                window.window_center = window.source_window[1]
        else:
            self._reset_mpr_view_window(view, series, volume)
        if pet_display is not None and view.view_group is not None:
            _auto_low, auto_high = pet_display.auto_range
            if view.view_group.pet_control_window_max is None:
                view.view_group.pet_control_window_max = derive_pet_control_range_max(
                    auto_high,
                    pet_display.unit,
                )
        self._fit_mpr_view_to_plane(view, series, volume)
        logger.info(
            "mpr viewport initialized view_id=%s volume=%s axial=%s coronal=%s sagittal=%s zoom=%.4f",
            view.view_id,
            volume.shape,
            view.mpr_axial_index,
            view.mpr_coronal_index,
            view.mpr_sagittal_index,
            view.zoom,
        )

    def _sync_mpr_state_from_source_view(
        self,
        target_view: ViewRecord,
        source_view_id: str,
        workspace_id: str | None = None,
    ) -> bool:
        if not self._is_mpr_view_type(target_view.view_type) or target_view.view_group is None:
            return False

        source_view = (
            compat.view_registry.get(source_view_id)
            if workspace_id is None
            else compat.view_registry.get(source_view_id, workspace_id=workspace_id)
        )
        if not self._is_mpr_view_type(source_view.view_type) or source_view.view_group is None:
            return False
        if source_view.view_group.group_id == target_view.view_group.group_id:
            return False

        source_series = (
            compat.series_registry.get(source_view.series_id)
            if workspace_id is None
            else compat.series_registry.get(source_view.series_id, workspace_id=workspace_id)
        )
        target_series = (
            compat.series_registry.get(target_view.series_id)
            if workspace_id is None
            else compat.series_registry.get(target_view.series_id, workspace_id=workspace_id)
        )
        cross_series = source_series.series_id != target_series.series_id
        if cross_series:
            require_phase_source(source_series, target_series)
        if cross_series and (
            not same_phase_owner((source_series, target_series))
            or not compatible_phase_geometry((source_series.instances, target_series.instances))
        ):
            raise HTTPException(status_code=422, detail=PHASE_GEOMETRY_REQUIRED)
        logger.info(
            "mpr state sync source_view_id=%s source_series_id=%s target_view_id=%s target_series_id=%s",
            source_view.view_id,
            source_view.series_id,
            target_view.view_id,
            target_view.series_id,
        )
        refresh_mpr_cursor(self, source_view, source_series)
        source_volume = self._get_series_volume(source_series)
        target_volume = self._get_series_volume(target_series)
        source_context = self._build_mpr_pose_context(source_view, source_volume.shape, series=source_series)
        target_geometry = self._get_series_volume_geometry(target_series, target_volume.shape)
        if cross_series:
            for series, volume in ((source_series, source_volume), (target_series, target_volume)):
                transform = self._get_series_patient_transform(series)
                if transform is None or transform.shape != volume.shape:
                    raise HTTPException(status_code=422, detail=PHASE_GEOMETRY_REQUIRED)
            if not patient_cursor_in_grid(
                self, source_view, source_context.cursor.center_world, target_geometry, target_volume.shape,
            ):
                raise HTTPException(status_code=422, detail="The source patient point lies outside the target phase.")
        source_group = source_view.view_group
        target_group = target_view.view_group
        segmentation = phase_regions(self, target_view, target_series, source_group, target_geometry)

        target_group.active_viewport = source_group.active_viewport
        target_group.crosshair_drag_active = False
        target_group.crosshair_drag_origin_center = None
        target_group.crosshair_drag_origin_image = None
        target_group.rotation_drag = None
        target_group.mpr_crosshair_angles = deepcopy(source_group.mpr_crosshair_angles)
        target_group.mpr_crosshair_mode = self._normalize_mpr_crosshair_mode(source_group.mpr_crosshair_mode)
        target_group.mpr_independent_plane_normals = deepcopy(source_group.mpr_independent_plane_normals)
        target_group.mpr_mip = deepcopy(source_group.mpr_mip)
        target_group.mpr_segmentation = segmentation
        target_group.mpr_use_display_basis_for_cursor_offsets = bool(source_group.mpr_use_display_basis_for_cursor_offsets)
        target_group.mpr_model_rotation_world = deepcopy(source_group.mpr_model_rotation_world)
        target_group.mpr_model_rotation_pivot_world = deepcopy(source_group.mpr_model_rotation_pivot_world)
        self._sync_group_from_mpr_cursor(target_group, source_context.cursor, target_geometry, target_volume.shape)
        # Copying the pose does not initialize a new phase's window and fit.
        # Its first frame will reuse this cursor and resolve its own defaults.
        return True

    def _initialize_3d_viewport(self, view: ViewRecord) -> None:
        ensure_view_size(view)

        series = compat.series_registry.get(view.series_id)
        source_volume = self._get_series_volume(series)
        pet_display: FusionPetDisplayVolume | None = None
        if self._is_pet_series(series):
            pet_display = self._build_fusion_pet_display_volume(series, source_volume, None)
            volume = pet_display.volume
            view.pet_unit = pet_display.unit
            view.pet_unit_label = pet_display.unit_label
        else:
            volume = source_volume
        view.current_index = self._resolve_representative_stack_index(series)

        first_instance = next((instance for instance in series.instances if instance.sop_instance_uid), None)
        if pet_display is not None:
            view.window_width, view.window_center = self._derive_default_pet_window_for_display_volume(pet_display)
        elif first_instance is not None and first_instance.sop_instance_uid:
            cached = compat.dicom_cache.get_registered(first_instance)
            view.window_width = cached.window_width or self._derive_default_window_width(cached)
            view.window_center = cached.window_center if cached.window_center is not None else self._derive_default_window_center(cached)
        else:
            pixel_min, pixel_max = finite_pixel_range(volume)
            view.window_width = max(WINDOW_WIDTH_MIN, pixel_max - pixel_min)
            view.window_center = (pixel_max + pixel_min) / 2.0

        view.zoom = 1.0
        view.offset_x = 0.0
        view.offset_y = 0.0
        view.rotation_quaternion = DEFAULT_ROTATION_QUATERNION
        view.pseudocolor_preset = (
            PET_STANDALONE_PSEUDOCOLOR_PRESET
            if pet_display is not None
            else DEFAULT_PSEUDOCOLOR_PRESET
        )
        token = self._volume_display_token(self._build_series_volume_cache_key(series), pet_display)
        stats = registered_volume_stats(series, volume, token)
        default_volume_preset = select_default_volume_preset(series, volume, stats=stats)
        view.volume_preset = default_volume_preset
        view.volume_render_config = create_adaptive_volume_render_config(
            default_volume_preset,
            volume,
            modality=series.modality,
            stats=stats,
        )
        view.volume_render_config_source = "preset"
        view.volume_render_config_token = None
        view.render_3d_mode = "volume"
        view.surface_render_config = create_adaptive_surface_render_config(
            "bone",
            volume,
            modality=series.modality,
            stats=stats,
        )
        view.surface_render_config_source = "preset"
        view.surface_render_config_token = None
        view.volume_remove_bed = False
        view.volume_camera = None
        view.clear_volume_clip()
        self._reset_drag_state(view)
        logger.info(
            "3d viewport initialized view_id=%s volume=%s preset=%s zoom=%.4f ww=%s wl=%s",
            view.view_id,
            volume.shape,
            view.volume_preset,
            view.zoom,
            view.window_width,
            view.window_center,
        )

    def _resolve_fusion_group_series(self, view: ViewRecord) -> tuple[ViewGroupRecord, SeriesRecord, SeriesRecord]:
        group = view.view_group
        if group is None or str(group.group_type).lower() != "fusion":
            raise HTTPException(status_code=400, detail="Fusion view is missing shared group state")
        ct_series_id = group.fusion_ct_series_id or view.series_id
        pet_series_id = group.fusion_pet_series_id or view.secondary_series_id
        if not pet_series_id:
            raise HTTPException(status_code=400, detail="Fusion view is missing PET series")
        try:
            ct_series = compat.series_registry.get(ct_series_id, workspace_id=view.workspace_id)
            pet_series = compat.series_registry.get(pet_series_id, workspace_id=view.workspace_id)
        except HTTPException:
            compat.view_group_registry.require_live_fusion(group)
            raise
        require_compatible_fusion_sources(ct_series, pet_series)
        compat.view_group_registry.require_live_fusion(group)
        return group, ct_series, pet_series

    @staticmethod
    def _require_registration_pose(group: ViewGroupRecord, expected: ExpectedFusionRegistration | None) -> None:
        if expected is None:
            return
        pose = group.fusion_registration
        if not all(abs(actual - requested) <= 1e-7 for actual, requested in (
            (pose.translate_row_mm, expected.translate_row_mm),
            (pose.translate_col_mm, expected.translate_col_mm),
            (pose.rotation_degrees, expected.rotation_degrees),
        )):
            raise HTTPException(409, "Fusion registration changed. Reopen the fusion view and review registration.")

    @staticmethod
    def _registration_snapshot(group: ViewGroupRecord) -> ViewGroupRecord:
        return replace(group, fusion_registration=replace(group.fusion_registration),
                       fusion_pet_window=replace(group.fusion_pet_window))

    @contextmanager
    def _commit_fusion_registration(
        self, view: ViewRecord, snapshot: ViewGroupRecord, ct: SeriesRecord, pet: SeriesRecord,
    ):
        # File IO must not hold publication locks. Check the captured records again
        # inside the short commit, including same-ID reloads during encoding.
        fusion_source_fingerprint(ct)
        fusion_source_fingerprint(pet)
        with compat.series_registry.publication_guard(), compat.view_registry.publication_guard():
            try:
                current = compat.view_registry.get(view.view_id, workspace_id=view.workspace_id)
                group, current_ct, current_pet = self._resolve_fusion_group_series(current)
            except HTTPException:
                raise HTTPException(409, "Fusion source changed. Reopen the fusion view.") from None
            if (current is not view or group is not view.view_group or group.group_id != snapshot.group_id
                    or current_ct is not ct or current_pet is not pet
                    or group.fusion_revision != snapshot.fusion_revision
                    or replace(group.fusion_registration, saved=False) != replace(snapshot.fusion_registration, saved=False)
                    or group.fusion_pet_unit != snapshot.fusion_pet_unit
                    or group.fusion_pet_window != snapshot.fusion_pet_window):
                raise HTTPException(409, "Fusion sources or settings changed. Review registration and retry.")
            yield group

    @staticmethod
    def _normalize_fusion_pet_unit(value: str | None) -> str:
        return normalize_pet_unit(value)

    @staticmethod
    def _parse_dicom_datetime(date_value: object | None, time_value: object | None = None) -> datetime | None:
        if date_value is None and time_value is None:
            return None
        date_text = str(date_value or "").strip()
        time_text = str(time_value or "").strip()
        text = f"{date_text}{time_text}" if time_text else date_text
        text = text.replace(" ", "").replace(":", "")
        if "." in text:
            head, tail = text.split(".", 1)
            text = f"{head}.{''.join(ch for ch in tail if ch.isdigit())}"
        else:
            text = "".join(ch for ch in text if ch.isdigit())
        if time_text:
            date_digits = "".join(ch for ch in date_text if ch.isdigit())
            time_digits = "".join(ch for ch in time_text if ch.isdigit())
            text = f"{date_digits}{time_digits}"
        if not text:
            return None

        if "." in text:
            main_text, fractional_text = text.split(".", 1)
            text = f"{main_text}{fractional_text[:6].ljust(6, '0')}"
            formats = ("%Y%m%d%H%M%S%f",)
        else:
            formats = ("%Y%m%d%H%M%S", "%Y%m%d%H%M", "%Y%m%d")
        for fmt in formats:
            expected_len = len(datetime(2000, 1, 1, 1, 1, 1, 123456).strftime(fmt))
            try:
                return datetime.strptime(text[:expected_len], fmt)
            except Exception:
                continue
        return None

    @staticmethod
    def _get_first_sequence_item(dataset: Dataset | None, name: str) -> Dataset | None:
        if dataset is None:
            return None
        sequence = getattr(dataset, name, None)
        try:
            return sequence[0] if sequence else None
        except Exception:
            return None

    def _resolve_pet_decay_corrected_dose_bq(self, dataset: Dataset | None) -> float | None:
        radiopharmaceutical = self._get_first_sequence_item(dataset, "RadiopharmaceuticalInformationSequence")
        if dataset is None or radiopharmaceutical is None:
            return None
        dose = self._safe_float(getattr(radiopharmaceutical, "RadionuclideTotalDose", None))
        if dose is None or dose <= 0.0:
            return None

        corrected_value = getattr(dataset, "CorrectedImage", []) or []
        corrected_image = (
            str(corrected_value).upper()
            if isinstance(corrected_value, str)
            else " ".join(str(value).upper() for value in corrected_value)
        )
        decay_correction = str(getattr(dataset, "DecayCorrection", "") or "").upper()
        half_life = self._safe_float(getattr(radiopharmaceutical, "RadionuclideHalfLife", None))
        if "DECY" not in corrected_image or decay_correction not in {"START", "NONE"} or half_life is None or half_life <= 0.0:
            return float(dose)

        injection_datetime = self._parse_dicom_datetime(
            getattr(radiopharmaceutical, "RadiopharmaceuticalStartDateTime", None),
            None,
        ) or self._parse_dicom_datetime(
            getattr(dataset, "SeriesDate", None) or getattr(dataset, "AcquisitionDate", None) or getattr(dataset, "StudyDate", None),
            getattr(radiopharmaceutical, "RadiopharmaceuticalStartTime", None),
        )
        scan_datetime = self._parse_dicom_datetime(
            getattr(dataset, "AcquisitionDateTime", None),
            None,
        ) or self._parse_dicom_datetime(
            getattr(dataset, "AcquisitionDate", None) or getattr(dataset, "SeriesDate", None) or getattr(dataset, "StudyDate", None),
            getattr(dataset, "AcquisitionTime", None) or getattr(dataset, "SeriesTime", None) or getattr(dataset, "StudyTime", None),
        )
        if injection_datetime is None or scan_datetime is None:
            return float(dose)

        elapsed_seconds = max(0.0, (scan_datetime - injection_datetime).total_seconds())
        return float(dose) * float(np.exp(-np.log(2.0) * elapsed_seconds / float(half_life)))

    @staticmethod
    def _safe_float(value: object | None) -> float | None:
        if value is None:
            return None
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if np.isfinite(result) else None

    def _resolve_pet_display_scale(self, dataset: Dataset | None, requested_unit: str) -> tuple[float, str, str]:
        context = build_pet_quantification_context(dataset)
        unit = self._normalize_fusion_pet_unit(requested_unit)
        mapping = context.mapping_for(unit)
        if mapping is None:
            option = context.option_for(unit)
            raise HTTPException(
                status_code=422,
                detail=f"PET unit {option.label} is unavailable: {option.reason or 'required metadata is missing'}",
            )
        return mapping.scale, unit, context.option_for(unit).label

    def _build_fusion_pet_display_volume(
        self,
        pet_series: SeriesRecord,
        pet_volume: np.ndarray,
        requested_unit: str | None,
        *,
        source_kind: str = "standardized",
    ) -> FusionPetDisplayVolume:
        _, cached = self._get_reference_instance_and_cache(pet_series)
        mapping, actual_unit, actual_label, context = self._resolve_pet_display_mapping(
            pet_series,
            requested_unit,
            cached=cached,
        )
        volume_cache_key = self._build_series_volume_cache_key(pet_series)

        display_cache_key = (
            volume_cache_key,
            source_kind,
            actual_unit,
            mapping.scale,
            mapping.offset,
        )
        grid_key = (volume_cache_key, source_kind)
        with self._cache_index_lock:
            display = self._pet_display_volume_cache.get(display_cache_key)
            if display is not None:
                self._pet_display_volume_cache.move_to_end(display_cache_key)
                return display
            windows = self._pet_auto_windows.setdefault(grid_key, PetAutoWindows())

        # Let other grids proceed while the three panes share the same ranges.
        ranges = windows.resolve(pet_volume, context)
        with self._cache_index_lock:
            current = self._pet_auto_windows.get(grid_key) is windows
            if current:
                display = self._pet_display_volume_cache.get(display_cache_key)
                if display is not None:
                    self._pet_display_volume_cache.move_to_end(display_cache_key)
                    return display
                # The source mapping aliases the raw grid. Retain at most one
                # additional converted volume per grid when switching units.
                if actual_unit != PET_UNIT_SOURCE:
                    for key in tuple(self._pet_display_volume_cache):
                        if key[:2] == grid_key and key[2] != PET_UNIT_SOURCE:
                            self._pet_display_volume_cache_bytes -= int(
                                self._pet_display_volume_cache.pop(key).volume.nbytes
                            )
            source_units = str(getattr(cached.dataset, "Units", "") or "").strip() if cached is not None else None
            display = FusionPetDisplayVolume(
                volume=apply_pet_mapping(pet_volume, mapping),
                unit=actual_unit,
                unit_label=actual_label,
                source_units=source_units or None,
                scale=float(mapping.scale),
                offset=float(mapping.offset),
                context=context,
                unit_ranges=ranges,
            )
            display_bytes = int(display.volume.nbytes)
            if current and display_bytes <= PET_DISPLAY_VOLUME_CACHE_MAX_BYTES:
                self._pet_display_volume_cache[display_cache_key] = display
                self._pet_display_volume_cache_bytes += display_bytes
                while self._pet_display_volume_cache_bytes > PET_DISPLAY_VOLUME_CACHE_MAX_BYTES:
                    _, evicted = self._pet_display_volume_cache.popitem(last=False)
                    self._pet_display_volume_cache_bytes -= int(evicted.volume.nbytes)
            return display

    def _resolve_pet_display_mapping(
        self,
        pet_series: SeriesRecord,
        requested_unit: str | None,
        *,
        cached: CachedDicom | None = None,
    ) -> tuple[PetLinearMapping, str, str, PetQuantificationContext]:
        if cached is None:
            _, cached = self._get_reference_instance_and_cache(pet_series)
        dataset = cached.dataset if cached is not None else None
        volume_cache_key = self._build_series_volume_cache_key(pet_series)
        with self._cache_index_lock:
            context = self._pet_quantification_context_cache.get(volume_cache_key)
        if context is None:
            references = {getattr(instance, "pet_start_reference", None) for instance in pet_series.instances}
            reference = next(iter(references), None) if len(references) <= 1 else ""
            base = build_pet_quantification_context(
                dataset, series_reference=reference, stored_range=getattr(cached, "pet_stored_range", None),
            )
            empty_reference = (cached is not None and bool(dataset.get("RealWorldValueMappingSequence"))
                               and cached.pet_stored_range is None)
            frames = []
            for instance in pet_series.instances:
                frame_context = instance.pet_quantification
                if instance.has_pet_rwvm:
                    # RWVM bounds apply to *stored* samples. Ordinary PET uses its
                    # registered metadata and needs no pixel I/O here.
                    frame = compat.dicom_cache.get_registered(instance)
                    if frame.pet_stored_range is None:
                        continue
                    frame_context = build_pet_quantification_context(
                        frame.dataset, series_reference=reference, stored_range=frame.pet_stored_range,
                    )
                    if empty_reference:
                        base, empty_reference = frame_context, False
                if frame_context is not None:
                    frames.append(frame_context)
            context = shared_pet_quantification_context(base, frames)
            with self._cache_index_lock:
                context = self._pet_quantification_context_cache.setdefault(volume_cache_key, context)
        if context.support_status == "unsupported":
            raise HTTPException(
                status_code=422,
                detail=context.support_reason or "This PET acquisition is not supported.",
            )
        actual_unit = (
            self._normalize_fusion_pet_unit(requested_unit)
            if requested_unit is not None
            else context.preferred_unit()
        )
        mapping = context.mapping_for(actual_unit)
        if mapping is None:
            option = context.option_for(actual_unit)
            raise HTTPException(
                status_code=422,
                detail=f"PET unit {option.label} is unavailable: {option.reason or 'required metadata is missing'}",
            )
        actual_label = context.option_for(actual_unit).label
        return mapping, actual_unit, actual_label, context

    def _derive_default_pet_window_for_display_volume(
        self,
        display: FusionPetDisplayVolume,
    ) -> tuple[float, float]:
        low, high = display.auto_range
        # PET uptake values can legitimately live far below 1.0 (for example
        # low-activity BQML/SUV animal acquisitions).  The CT-wide minimum
        # window width of 1 would silently expand 0..0.8 into a different
        # display range. Keep the PET saturation point exact.
        return (max(1e-6, high - low), (high + low) / 2.0)

    @staticmethod
    def _pet_matches_auto_range(
        low: float | None, high: float | None, auto_low: float | None, auto_high: float | None, *, standardized: bool,
    ) -> bool:
        if None in (low, high, auto_low, auto_high):
            return False
        if standardized and auto_high - auto_low < 1e-6:
            center = (auto_low + auto_high) / 2.
            auto_low, auto_high = center - 5e-7, center + 5e-7
        # Allow only center/width round-trip noise. A change below 1e-6 can
        # still be meaningful on a low-activity acquisition.
        tolerance = 8 * np.finfo(float).eps * max(abs(auto_low), abs(auto_high), 1e-6)
        return bool(abs(low - auto_low) <= tolerance and abs(high - auto_high) <= tolerance)

    def _build_pet_info(
        self,
        series: SeriesRecord,
        display: FusionPetDisplayVolume,
        *,
        window_width: float | None,
        window_center: float | None,
        pseudocolor_preset: str,
        control_window_max: float | None = None,
        standalone_view_type: str | None = None,
        pet_pane_pseudocolor_preset: str | None = None,
        fusion_overlay_pseudocolor_preset: str | None = None,
    ) -> PetInfo:
        context = display.context
        if context is None:
            _, cached = self._get_reference_instance_and_cache(series)
            context = build_pet_quantification_context(cached.dataset if cached is not None else None)
        auto_low, auto_high = display.auto_range
        status = (
            "unsupported"
            if context.support_status == "unsupported"
            else "degraded"
            if context.warnings or not context.quantitative
            else "valid"
        )
        lut = pseudocolor_definition(pseudocolor_preset)
        current_low = self._resolve_window_min(window_width, window_center)
        current_high = self._resolve_window_max(window_width, window_center)
        unit_options: list[PetUnitAvailability] = []
        for option in context.unit_options:
            mapping = context.mapping_for(option.unit)
            option_auto_low: float | None = None
            option_auto_high: float | None = None
            option_control_high: float | None = None
            bounds = (auto_low, auto_high) if option.unit == display.unit else display.unit_ranges.get(option.unit)
            if mapping is not None and bounds is not None:
                option_auto_low, option_auto_high = bounds
                option_control_high = derive_pet_control_range_max(option_auto_high, option.unit)
            unit_options.append(
                PetUnitAvailability(
                    unit=option.unit,
                    label=option.label,
                    available=option.available,
                    reason=option.reason,
                    provenance=option.provenance,
                    scale=float(mapping.scale) if mapping is not None else None,
                    offset=float(mapping.offset) if mapping is not None else None,
                    autoWindowMin=option_auto_low,
                    autoWindowMax=option_auto_high,
                    controlWindowMax=option_control_high,
                )
            )
        return PetInfo(
            seriesId=series.series_id,
            supportsPetWindowCheck=True if standalone_view_type else None,
            sourceUnit=context.source_units,
            sourceUnitLabel=context.source_unit_label,
            petUnit=display.unit,
            petUnitLabel=display.unit_label,
            unitOptions=unit_options,
            quantitative=context.quantitative,
            quantificationStatus=status,
            dicomUnits=context.source_units,
            dicomSuvType=context.suv_type,
            mappingProvenance=(
                display.context.mapping_for(display.unit).provenance
                if display.context is not None and display.context.mapping_for(display.unit) is not None
                else context.mapping_provenance
            ),
            supportStatus=context.support_status,
            supportReason=context.support_reason,
            photometricInterpretation=context.photometric_interpretation,
            warnings=list(context.warnings),
            petWindowMin=current_low,
            petWindowMax=current_high,
            autoWindowMin=auto_low,
            autoWindowMax=auto_high,
            controlWindowMax=(
                max(1e-6, float(control_window_max))
                if control_window_max is not None and np.isfinite(float(control_window_max))
                else max(
                    derive_pet_control_range_max(auto_high, display.unit),
                    float(current_high or auto_high),
                )
            ),
            rangeIsAutoSuggestion=self._pet_matches_auto_range(
                current_low, current_high, auto_low, auto_high,
                standardized=standalone_view_type not in {"PET", "Stack"},
            ),
            pseudocolorPreset=pseudocolor_preset,
            lutId=lut.key,
            lutVersion=lut.version,
            lutHash=lut.sha256,
            petPanePseudocolorPreset=pet_pane_pseudocolor_preset,
            fusionOverlayPseudocolorPreset=fusion_overlay_pseudocolor_preset,
            tracerName=context.tracer_name,
            isFdg=context.is_fdg,
        )

    @staticmethod
    def _prepare_pet_standalone_source_pixels(
        source_pixels: np.ndarray,
        window_width: float | None,
        window_center: float | None,
    ) -> np.ndarray:
        """Return quantitative PET pixels unchanged before display mapping.

        PET's low uptake is diagnostically meaningful.  The former edge-based
        suppression replaced a variable portion of it with a synthetic zero
        before the LUT was applied, so the same SUV range could look markedly
        darker than a conventional PET workstation.  The window/LUT pipeline
        already maps true zero to the active palette background; it must not
        manufacture additional zero-valued pixels.
        """
        del window_width, window_center
        return np.asarray(source_pixels, dtype=np.float32)

    def _derive_default_window_for_volume(self, series: SeriesRecord, volume: np.ndarray) -> tuple[float, float]:
        first_instance = next((instance for instance in series.instances if instance.sop_instance_uid), None)
        if first_instance is not None and first_instance.sop_instance_uid:
            cached = compat.dicom_cache.get_registered(first_instance)
            return (
                float(cached.window_width or self._derive_default_window_width(cached)),
                float(cached.window_center if cached.window_center is not None else self._derive_default_window_center(cached)),
            )
        pixel_min, pixel_max = finite_pixel_range(volume)
        return (max(WINDOW_WIDTH_MIN, pixel_max - pixel_min), (pixel_min + pixel_max) / 2.0)

    @staticmethod
    def _get_geometry_axis_spacing(geometry: VolumeGeometry, axis_index: int) -> float:
        axis = np.asarray(geometry.ijk_to_world[:3, axis_index], dtype=np.float64)
        spacing = float(np.linalg.norm(axis))
        if not np.isfinite(spacing) or spacing <= 0.0:
            return 1.0
        return max(spacing, 1e-6)

    def _get_fusion_source_shape_and_spacing(
        self,
        view: ViewRecord,
        *,
        ct_volume: np.ndarray,
        ct_geometry: VolumeGeometry,
        pet_volume: np.ndarray,
        pet_geometry: VolumeGeometry,
    ) -> tuple[int, int, tuple[float, float]]:
        role = self._resolve_fusion_pane_role(view)
        if role == FUSION_PANE_PET_CORONAL_MIP:
            image_height = int(pet_volume.shape[0])
            image_width = int(pet_volume.shape[2])
            spacing_x = self._get_geometry_axis_spacing(pet_geometry, 2)
            spacing_y = self._get_geometry_axis_spacing(pet_geometry, 0)
            return image_height, image_width, (spacing_x, spacing_y)

        group = view.view_group
        axial_index = group.fusion_axial_index if group is not None else int(ct_volume.shape[0]) // 2
        plane = build_ct_axial_plane(ct_geometry, ct_volume.shape, axial_index)
        return (
            int(plane.output_shape[0]),
            int(plane.output_shape[1]),
            (float(plane.pixel_spacing_col_mm), float(plane.pixel_spacing_row_mm)),
        )

    @staticmethod
    def _calculate_fusion_physical_contain_zoom(
        view: ViewRecord,
        *,
        width_mm: float,
        height_mm: float,
        canvas_width: int | None = None,
        canvas_height: int | None = None,
    ) -> float:
        width = max(float(width_mm), 1e-6)
        height = max(float(height_mm), 1e-6)
        return compat.viewport_transformer.calculate_contain_zoom(
            image_width=1,
            image_height=1,
            canvas_width=canvas_width or view.width or 1,
            canvas_height=canvas_height or view.height or 1,
            pixel_aspect_x=width,
            pixel_aspect_y=height,
        )

    def _build_fusion_axial_display_plane_for_view(
        self,
        view: ViewRecord,
        *,
        ct_volume: np.ndarray,
        ct_geometry: VolumeGeometry,
        pet_volume: np.ndarray,
        pet_geometry: VolumeGeometry,
    ) -> PlanePose:
        group = view.view_group
        axial_index = group.fusion_axial_index if group is not None else int(ct_volume.shape[0]) // 2
        registration = group.fusion_registration if group is not None else FusionRegistrationState()
        return build_fusion_axial_display_plane(
            ct_geometry=ct_geometry,
            ct_shape=tuple(int(value) for value in ct_volume.shape),
            pet_geometry=pet_geometry,
            pet_shape=tuple(int(value) for value in pet_volume.shape),
            axial_index=axial_index,
            registration=registration,
        )

    def _calculate_fusion_axial_shared_fit_zoom(
        self,
        view: ViewRecord,
        *,
        ct_volume: np.ndarray,
        ct_geometry: VolumeGeometry,
        pet_volume: np.ndarray,
        pet_geometry: VolumeGeometry,
        canvas_width: int | None = None,
        canvas_height: int | None = None,
    ) -> float:
        plane = self._build_fusion_axial_display_plane_for_view(
            view,
            ct_volume=ct_volume,
            ct_geometry=ct_geometry,
            pet_volume=pet_volume,
            pet_geometry=pet_geometry,
        )
        return self._calculate_fusion_physical_contain_zoom(
            view,
            width_mm=max(float(plane.output_shape[1]) * float(plane.pixel_spacing_col_mm), 1e-6),
            height_mm=max(float(plane.output_shape[0]) * float(plane.pixel_spacing_row_mm), 1e-6),
            canvas_width=canvas_width,
            canvas_height=canvas_height,
        )

    def _calculate_fusion_fit_zoom_for_size(
        self,
        view: ViewRecord,
        *,
        ct_volume: np.ndarray,
        ct_geometry: VolumeGeometry,
        pet_volume: np.ndarray,
        pet_geometry: VolumeGeometry,
        canvas_width: int | None = None,
        canvas_height: int | None = None,
    ) -> float:
        if self._resolve_fusion_pane_role(view) != FUSION_PANE_PET_CORONAL_MIP:
            return self._calculate_fusion_axial_shared_fit_zoom(
                view,
                ct_volume=ct_volume,
                ct_geometry=ct_geometry,
                pet_volume=pet_volume,
                pet_geometry=pet_geometry,
                canvas_width=canvas_width,
                canvas_height=canvas_height,
            )

        image_height, image_width, spacing_xy = self._get_fusion_source_shape_and_spacing(
            view,
            ct_volume=ct_volume,
            ct_geometry=ct_geometry,
            pet_volume=pet_volume,
            pet_geometry=pet_geometry,
        )
        pixel_aspect_x, pixel_aspect_y = self._get_display_aspect_xy_from_spacing(spacing_xy)
        return self._fitted_plane_zoom(
            view, image_width, image_height, pixel_aspect_x, pixel_aspect_y,
            canvas_width=canvas_width, canvas_height=canvas_height,
        )

    def _is_fusion_view_at_auto_fit_size(
        self,
        view: ViewRecord,
        *,
        canvas_width: int | None,
        canvas_height: int | None,
    ) -> bool:
        if not canvas_width or not canvas_height:
            return False
        if (
            abs(float(view.offset_x)) > 1e-6
            or abs(float(view.offset_y)) > 1e-6
            or int(view.rotation_degrees) != 0
            or bool(view.hor_flip)
            or bool(view.ver_flip)
        ):
            return False
        _group, ct_series, pet_series = self._resolve_fusion_group_series(view)
        ct_volume = self._get_series_volume(ct_series)
        pet_volume = self._get_series_volume(pet_series)
        ct_geometry = self._get_series_volume_geometry(ct_series, ct_volume.shape)
        pet_geometry = self._get_series_volume_geometry(pet_series, pet_volume.shape)
        expected_zoom = self._calculate_fusion_fit_zoom_for_size(
            view,
            ct_volume=ct_volume,
            ct_geometry=ct_geometry,
            pet_volume=pet_volume,
            pet_geometry=pet_geometry,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
        )
        tolerance = max(1e-3, abs(float(expected_zoom)) * 1e-3)
        return abs(float(view.zoom) - float(expected_zoom)) <= tolerance

    def _is_pet_view_at_auto_fit_size(
        self,
        view: ViewRecord,
        *,
        canvas_width: int | None,
        canvas_height: int | None,
    ) -> bool:
        if not canvas_width or not canvas_height:
            return False
        if (
            abs(float(view.offset_x)) > 1e-6
            or abs(float(view.offset_y)) > 1e-6
            or int(view.rotation_degrees) != 0
            or bool(view.hor_flip)
            or bool(view.ver_flip)
        ):
            return False

        series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        if not self._is_pet_series(series):
            return False
        pet_volume = self._get_series_native_slice_volume(series)
        pet_display = self._build_fusion_pet_display_volume(
            series,
            pet_volume,
            view.pet_unit,
            source_kind="native",
        )
        expected_zoom = self._calculate_pet_fit_zoom_for_size(
            view,
            series,
            pet_display,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
        )
        tolerance = max(1e-3, abs(float(expected_zoom)) * 1e-3)
        return abs(float(view.zoom) - float(expected_zoom)) <= tolerance

    def _fit_initialized_pet_view_to_source(self, view: ViewRecord) -> None:
        series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        if not self._is_pet_series(series):
            return
        pet_volume = self._get_series_native_slice_volume(series)
        pet_display = self._build_fusion_pet_display_volume(
            series,
            pet_volume,
            view.pet_unit,
            source_kind="native",
        )
        view.pet_unit = pet_display.unit
        view.pet_unit_label = pet_display.unit_label
        view.current_index = max(0, min(int(view.current_index or 0), pet_display.volume.shape[0] - 1))
        view.zoom = self._calculate_pet_fit_zoom_for_size(view, series, pet_display)
        view.offset_x = 0.0
        view.offset_y = 0.0
        self._reset_drag_state(view)
        view.is_initialized = True

    def _fit_initialized_fusion_view_to_source(self, view: ViewRecord) -> None:
        _group, ct_series, pet_series = self._resolve_fusion_group_series(view)
        ct_volume = self._get_series_volume(ct_series)
        pet_volume = self._get_series_volume(pet_series)
        ct_geometry = self._get_series_volume_geometry(ct_series, ct_volume.shape)
        pet_geometry = self._get_series_volume_geometry(pet_series, pet_volume.shape)
        self._fit_fusion_view_to_source(
            view,
            ct_volume=ct_volume,
            ct_geometry=ct_geometry,
            pet_volume=pet_volume,
            pet_geometry=pet_geometry,
        )
        self._sync_fusion_view_state_from_group(view)

    def _fit_fusion_view_to_source(
        self,
        view: ViewRecord,
        *,
        ct_volume: np.ndarray,
        ct_geometry: VolumeGeometry,
        pet_volume: np.ndarray,
        pet_geometry: VolumeGeometry,
    ) -> None:
        if self._resolve_fusion_pane_role(view) != FUSION_PANE_PET_CORONAL_MIP:
            view.zoom = self._calculate_fusion_axial_shared_fit_zoom(
                view,
                ct_volume=ct_volume,
                ct_geometry=ct_geometry,
                pet_volume=pet_volume,
                pet_geometry=pet_geometry,
            )
            view.offset_x = 0.0
            view.offset_y = 0.0
            view.rotation_degrees = 0
            view.hor_flip = False
            view.ver_flip = False
            self._reset_drag_state(view)
            return

        image_height, image_width, spacing_xy = self._get_fusion_source_shape_and_spacing(
            view,
            ct_volume=ct_volume,
            ct_geometry=ct_geometry,
            pet_volume=pet_volume,
            pet_geometry=pet_geometry,
        )
        pixel_aspect_x, pixel_aspect_y = self._get_display_aspect_xy_from_spacing(spacing_xy)
        view.zoom = compat.viewport_transformer.calculate_contain_zoom(
            image_width=image_width,
            image_height=image_height,
            canvas_width=view.width or image_width,
            canvas_height=view.height or image_height,
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
        )
        view.offset_x = 0.0
        view.offset_y = 0.0
        view.rotation_degrees = 0
        view.hor_flip = False
        view.ver_flip = False
        self._reset_drag_state(view)

    def _initialize_fusion_viewport(self, view: ViewRecord) -> None:
        ensure_view_size(view)
        group, ct_series, pet_series = self._resolve_fusion_group_series(view)
        _, ct_cached = self._get_reference_instance_and_cache(ct_series)
        _, pet_cached = self._get_reference_instance_and_cache(pet_series)
        ct_frame_uid = str(getattr(ct_cached.dataset, "FrameOfReferenceUID", "") or "") if ct_cached else ""
        pet_frame_uid = str(getattr(pet_cached.dataset, "FrameOfReferenceUID", "") or "") if pet_cached else ""
        group.fusion_frame_of_reference_matched = not (
            ct_frame_uid and pet_frame_uid and ct_frame_uid != pet_frame_uid
        )
        if not group.fusion_frame_of_reference_matched:
            logger.warning(
                "PET/CT Frame of Reference mismatch, manual registration needed group_id=%s",
                group.group_id,
            )
        ct_volume = self._get_series_volume(ct_series)
        pet_volume = self._get_series_volume(pet_series)
        ct_geometry = self._get_series_volume_geometry(ct_series, ct_volume.shape)
        pet_geometry = self._get_series_volume_geometry(pet_series, pet_volume.shape)
        if not group.fusion_initialized:
            group.fusion_axial_index = ct_volume.shape[0] // 2
            ct_ww, ct_wl = self._derive_default_window_for_volume(ct_series, ct_volume)
            pet_display = self._build_fusion_pet_display_volume(pet_series, pet_volume, None)
            group.fusion_pet_unit = pet_display.unit
            pet_ww, pet_wl = self._derive_default_pet_window_for_display_volume(pet_display)
            group.window.window_width = ct_ww
            group.window.window_center = ct_wl
            group.fusion_pet_window.window_width = pet_ww
            group.fusion_pet_window.window_center = pet_wl
            group.fusion_pet_control_window_max = derive_pet_control_range_max(
                pet_display.auto_range[1],
                pet_display.unit,
            )
            group.fusion_pet_pseudocolor_preset = normalize_pseudocolor_preset(
                group.fusion_pet_pseudocolor_preset or PET_STANDALONE_PSEUDOCOLOR_PRESET
            )
            group.fusion_ct_pseudocolor_preset = normalize_pseudocolor_preset(
                group.fusion_ct_pseudocolor_preset or DEFAULT_PSEUDOCOLOR_PRESET
            )
            group.fusion_pet_pane_pseudocolor_preset = normalize_pseudocolor_preset(
                group.fusion_pet_pane_pseudocolor_preset or FUSION_PET_AXIAL_PSEUDOCOLOR_PRESET
            )
            group.fusion_mip_pseudocolor_preset = normalize_pseudocolor_preset(
                group.fusion_mip_pseudocolor_preset or FUSION_PET_MIP_PSEUDOCOLOR_PRESET
            )
            group.fusion_initialized = True
        self._fit_fusion_view_to_source(
            view,
            ct_volume=ct_volume,
            ct_geometry=ct_geometry,
            pet_volume=pet_volume,
            pet_geometry=pet_geometry,
        )
        self._sync_fusion_view_state_from_group(view)
        view.is_initialized = True

    def _sync_fusion_view_state_from_group(self, view: ViewRecord) -> None:
        group = view.view_group
        if group is None:
            return
        role = self._resolve_fusion_pane_role(view)
        view.current_index = int(group.fusion_axial_index)
        if role == FUSION_PANE_PET_AXIAL:
            view.window_width = group.fusion_pet_window.window_width
            view.window_center = group.fusion_pet_window.window_center
            view.pseudocolor_preset = group.fusion_pet_pane_pseudocolor_preset
        elif role == FUSION_PANE_PET_CORONAL_MIP:
            view.window_width = group.fusion_pet_window.window_width
            view.window_center = group.fusion_pet_window.window_center
            view.pseudocolor_preset = group.fusion_mip_pseudocolor_preset
        elif role == FUSION_PANE_OVERLAY_AXIAL:
            view.window_width = group.window.window_width
            view.window_center = group.window.window_center
            view.pseudocolor_preset = group.fusion_pet_pseudocolor_preset
        else:
            view.window_width = group.window.window_width
            view.window_center = group.window.window_center
            view.pseudocolor_preset = group.fusion_ct_pseudocolor_preset

    def _reset_fusion_view_group(self, view: ViewRecord) -> None:
        group = view.view_group
        if group is None:
            self._initialize_fusion_viewport(view)
            return
        self._clear_fusion_registration_overlay_frame_locks(group)
        self._fusion_registration_preview_drags.pop(group.group_id, None)
        group.fusion_initialized = False
        group.fusion_pet_pseudocolor_preset = PET_STANDALONE_PSEUDOCOLOR_PRESET
        group.fusion_ct_pseudocolor_preset = DEFAULT_PSEUDOCOLOR_PRESET
        group.fusion_pet_pane_pseudocolor_preset = FUSION_PET_AXIAL_PSEUDOCOLOR_PRESET
        group.fusion_mip_pseudocolor_preset = FUSION_PET_MIP_PSEUDOCOLOR_PRESET
        # The next initialization resolves the preferred available PET unit.
        # Keep this empty meanwhile instead of publishing a transient Source
        # state that can race the SUV response in the client.
        group.fusion_pet_unit = ""
        group.fusion_pet_control_window_max = None
        group.fusion_window_target = "ct"
        group.fusion_alpha = 0.52
        group.fusion_registration = FusionRegistrationState()
        group.fusion_revision += 1
        for group_view in self._get_group_views(view):
            group_view.offset_x = 0.0
            group_view.offset_y = 0.0
            group_view.zoom = 1.0
            group_view.rotation_degrees = 0
            group_view.hor_flip = False
            group_view.ver_flip = False
            self._reset_drag_state(group_view)
            self._initialize_fusion_viewport(group_view)

    def _reset_active_fusion_pane(self, view: ViewRecord) -> None:
        """Reset only the active fusion capability without discarding registration or the other modality."""

        group = view.view_group
        if group is None:
            self._initialize_fusion_viewport(view)
            return
        group, ct_series, pet_series = self._resolve_fusion_group_series(view)
        ct_volume = self._get_series_volume(ct_series)
        pet_volume = self._get_series_volume(pet_series)
        role = self._resolve_fusion_pane_role(view)

        if role == FUSION_PANE_CT_AXIAL:
            ct_ww, ct_wl = self._derive_default_window_for_volume(ct_series, ct_volume)
            group.window.window_width = ct_ww
            group.window.window_center = ct_wl
            group.fusion_ct_pseudocolor_preset = DEFAULT_PSEUDOCOLOR_PRESET
        elif role in {FUSION_PANE_PET_AXIAL, FUSION_PANE_PET_CORONAL_MIP}:
            pet_display = self._build_fusion_pet_display_volume(pet_series, pet_volume, None)
            pet_ww, pet_wl = self._derive_default_pet_window_for_display_volume(pet_display)
            group.fusion_pet_unit = pet_display.unit
            group.fusion_pet_window.window_width = pet_ww
            group.fusion_pet_window.window_center = pet_wl
            group.fusion_pet_control_window_max = derive_pet_control_range_max(
                pet_display.auto_range[1],
                pet_display.unit,
            )
            if role == FUSION_PANE_PET_AXIAL:
                group.fusion_pet_pane_pseudocolor_preset = FUSION_PET_AXIAL_PSEUDOCOLOR_PRESET
            else:
                group.fusion_mip_pseudocolor_preset = FUSION_PET_MIP_PSEUDOCOLOR_PRESET
        else:
            group.fusion_pet_pseudocolor_preset = PET_STANDALONE_PSEUDOCOLOR_PRESET
            group.fusion_window_target = "ct"
            group.fusion_alpha = 0.52

        self._clear_fusion_registration_overlay_frame_locks(group)
        self._fusion_registration_preview_drags.pop(group.group_id, None)
        group.fusion_revision += 1
        for group_view in self._get_fusion_geometry_views(view):
            group_view.offset_x = 0.0
            group_view.offset_y = 0.0
            group_view.zoom = 1.0
            group_view.rotation_degrees = 0
            group_view.hor_flip = False
            group_view.ver_flip = False
            self._reset_drag_state(group_view)
            self._initialize_fusion_viewport(group_view)
        for group_view in self._get_group_views(view):
            self._sync_fusion_view_state_from_group(group_view)
            group_view.is_initialized = True

    def _reset_view(self, view: ViewRecord) -> None:
        if self._is_mpr_view_type(view.view_type):
            self._reset_mpr_view_group(view)
        elif self._is_3d_view_type(view.view_type):
            view.rotation_degrees = 0
            view.hor_flip = False
            view.ver_flip = False
            self._initialize_3d_viewport(view)
        elif self._is_fusion_view_type(view.view_type):
            self._reset_fusion_view_group(view)
        elif self._is_pet_view_type(view.view_type):
            self._initialize_pet_viewport(view, keep_slice=view.is_initialized)
        else:
            view.rotation_degrees = 0
            view.hor_flip = False
            view.ver_flip = False
            view.pseudocolor_preset = DEFAULT_PSEUDOCOLOR_PRESET
            self._initialize_viewport(view, keep_slice=view.is_initialized)

        view.is_initialized = True

    def _reset_view_zoom_state(self, view: ViewRecord, series: SeriesRecord) -> bool:
        ensure_view_size(view)

        if self._is_mpr_view_type(view.view_type):
            source_volume = self._get_series_volume(series)
            volume = source_volume
            if self._is_pet_series(series):
                requested_unit = (
                    view.view_group.pet_unit
                    if view.view_group is not None and view.view_group.pet_unit
                    else view.pet_unit
                )
                pet_display = self._build_fusion_pet_display_volume(series, source_volume, requested_unit)
                volume = pet_display.volume
                view.pet_unit = pet_display.unit
                view.pet_unit_label = pet_display.unit_label
                if view.view_group is not None:
                    view.view_group.pet_unit = pet_display.unit
                    view.view_group.pet_unit_label = pet_display.unit_label
            self._fit_mpr_view_to_plane(view, series, volume)
            self._reset_drag_state(view)
            view.is_initialized = True
            return True

        if self._is_pet_view_type(view.view_type):
            self._fit_initialized_pet_view_to_source(view)
            return True

        if self._is_fusion_view_type(view.view_type):
            self._fit_initialized_fusion_view_to_source(view)
            self._reset_drag_state(view)
            view.is_initialized = True
            return True

        if self._is_3d_view_type(view.view_type):
            view.zoom = 1.0
            self._reset_drag_state(view)
            view.is_initialized = True
            return True

        if not series.instances:
            return False
        current_index = max(0, min(int(view.current_index or 0), len(series.instances) - 1))
        instance = series.instances[current_index]
        if not instance.sop_instance_uid:
            return False
        cached = compat.dicom_cache.get_registered(instance)
        view.zoom = self._calculate_stack_fit_zoom_for_size(view, series, cached=cached)
        self._reset_drag_state(view)
        view.is_initialized = True
        return True

    def _reset_mpr_view_group(self, view: ViewRecord) -> None:
        group_views = self._get_mpr_group_views(view)
        group = view.view_group
        pet_window = None
        if group is not None:
            active_viewport = self._normalize_mpr_active_viewport(group.active_viewport)
            series = compat.series_registry.get(view.series_id)
            source_volume = self._get_series_volume(series)
            if self._is_pet_series(series):
                pet_display = self._build_fusion_pet_display_volume(series, source_volume, None)
                group.pet_unit = pet_display.unit
                group.pet_unit_label = pet_display.unit_label
                group.pet_pseudocolor_preset = PET_STANDALONE_PSEUDOCOLOR_PRESET
                group.pet_control_window_max = derive_pet_control_range_max(pet_display.auto_range[1], pet_display.unit)
                pet_window = self._derive_default_pet_window_for_display_volume(pet_display)
                volume = pet_display.volume
            else:
                volume = source_volume
            self._reset_mpr_group_geometry(group, volume.shape, series=series, active_viewport=active_viewport)
        else:
            series = None
            volume = None

        for group_view in group_views:
            if group is not None and series is not None and volume is not None:
                self._reset_mpr_view_display_state(group_view)
                if pet_window is not None:
                    group_view.pet_unit = group.pet_unit
                    group_view.pet_unit_label = group.pet_unit_label
                    group_view.pseudocolor_preset = group.pet_pseudocolor_preset
                    group_view.window_width, group_view.window_center = pet_window
                else:
                    self._reset_mpr_view_window(group_view, series, volume)
                self._fit_mpr_view_to_plane(group_view, series, volume)
            else:
                self._initialize_mpr_viewport(group_view)
            group_view.is_initialized = True

    def _reset_mpr_crosshair_state(self, view: ViewRecord) -> bool:
        group = view.view_group
        if group is None:
            return False
        series = compat.series_registry.get(view.series_id)
        source_volume = self._get_series_volume(series)
        volume = (
            self._build_fusion_pet_display_volume(series, source_volume, group.pet_unit).volume
            if self._is_pet_series(series)
            else source_volume
        )
        volume_shape = volume.shape
        default_frame = self._build_default_mpr_frame_state(volume_shape)
        geometry = self._get_series_volume_geometry(series, volume_shape)
        default_cursor = legacy_frame_to_cursor(default_frame, geometry, reference_center=default_frame.center)
        active_viewport = self._normalize_mpr_active_viewport(group.active_viewport)

        group.active_viewport = active_viewport
        group.crosshair_drag_active = False
        group.crosshair_drag_origin_center = None
        group.crosshair_drag_origin_image = None
        group.rotation_drag = None
        group.mpr_crosshair_angles.clear()
        group.mpr_crosshair_mode = MPR_CROSSHAIR_MODE_ORTHOGONAL
        group.mpr_independent_plane_normals.clear()
        group.mpr_use_display_basis_for_cursor_offsets = False
        self._sync_group_from_mpr_cursor(group, default_cursor, geometry, volume_shape)
        self._reset_mpr_rotation_state(group)

        for group_view in self._get_mpr_group_views(view):
            self._reset_drag_state(group_view)
            group_view.is_initialized = True
        return True

    def _reset_rotate_3d_state(self, view: ViewRecord) -> bool:
        if self._is_mpr_view_type(view.view_type):
            group = view.view_group
            if group is None:
                return False
            self._set_mpr_model_rotation_matrix(group, np.eye(3, dtype=np.float64))
            group.mpr_model_rotation_pivot_world = None
            group.rotation_drag = None
            for group_view in self._get_mpr_group_views(view):
                self._reset_drag_state(group_view)
                group_view.is_initialized = True
            return True

        if not self._is_3d_view_type(view.view_type):
            return False
        view.rotation_quaternion = DEFAULT_ROTATION_QUATERNION
        self._reset_drag_state(view)
        view.is_initialized = True
        return True

    def _reset_mpr_group_geometry(
        self,
        group: ViewGroupRecord,
        volume_shape: tuple[int, int, int],
        *,
        series: SeriesRecord | None = None,
        geometry: VolumeGeometry | None = None,
        active_viewport: str | None = None,
    ) -> None:
        group.active_viewport = self._normalize_mpr_active_viewport(active_viewport)
        group.crosshair_drag_active = False
        group.crosshair_drag_origin_center = None
        group.crosshair_drag_origin_image = None
        group.rotation_drag = None
        group.mpr_crosshair_angles.clear()
        group.mpr_crosshair_mode = MPR_CROSSHAIR_MODE_ORTHOGONAL
        group.mpr_independent_plane_normals.clear()
        group.mpr_mip = self._create_default_mpr_mip_state()
        group.mpr_segmentation = self._create_default_mpr_segmentation_state()
        if series is not None:
            group.mpr_segmentation.intensity_context = source_intensity(self, series, group.pet_unit)
        group.mpr_use_display_basis_for_cursor_offsets = False
        self._set_mpr_model_rotation_matrix(group, np.eye(3, dtype=np.float64))
        group.mpr_model_rotation_pivot_world = None
        default_frame = self._build_default_mpr_frame_state(volume_shape)
        if geometry is None:
            geometry = self._get_series_volume_geometry(series, volume_shape) if series is not None else build_identity_geometry(volume_shape)
        default_cursor = legacy_frame_to_cursor(default_frame, geometry, reference_center=default_frame.center)
        self._sync_group_from_mpr_cursor(group, default_cursor, geometry, volume_shape)
        self._reset_mpr_rotation_state(group)

    @staticmethod
    def _normalize_mpr_active_viewport(value: object) -> str:
        if value in (MPR_VIEWPORT_AXIAL, MPR_VIEWPORT_CORONAL, MPR_VIEWPORT_SAGITTAL):
            return str(value)
        return MPR_VIEWPORT_AXIAL

    def _reset_mpr_view_display_state(self, view: ViewRecord, *, preserve_window_drag: bool = False) -> None:
        view.current_index = view.mpr_axial_index
        view.offset_x = 0.0
        view.offset_y = 0.0
        view.zoom = 1.0
        view.rotation_degrees = 0
        view.hor_flip = False
        view.ver_flip = False
        view.pseudocolor_preset = DEFAULT_PSEUDOCOLOR_PRESET
        self._reset_drag_state(view, preserve_window_drag=preserve_window_drag)

    def _scalar_mpr_source_window(self, series: SeriesRecord, volume: np.ndarray) -> tuple[float, float]:
        if str(getattr(series, "modality", None) or "").upper() == "MR":
            from app.services.mr_display import automatic_mr_window

            # The standardized MR grid already excludes stored padding via NaN.
            return automatic_mr_window(volume)
        return self._derive_default_window_for_volume(series, volume)

    def _reset_mpr_view_window(self, view: ViewRecord, series: SeriesRecord, volume: np.ndarray) -> None:
        if self._is_pet_series(series):
            unit = view.view_group.pet_unit if view.view_group is not None else view.pet_unit
            low, high = derive_pet_auto_range(volume, unit)
            # PET is a quantitative floating-point modality.  Its useful
            # display range is commonly well below 1 SUV (and can be far
            # smaller in Source/BQML-derived units), so the CT-oriented
            # WINDOW_WIDTH_MIN=1 guard would silently expand e.g. 0..0.08 to
            # 0..1 and make the first MPR render much darker than reset/2D.
            view.window_width = max(1e-6, high - low)
            view.window_center = (high + low) / 2.0
            return
        view.scalar_window.reset_source(*self._scalar_mpr_source_window(series, volume))

    def _calculate_mpr_fit_zoom_for_size(
        self,
        view: ViewRecord,
        series: SeriesRecord,
        volume: np.ndarray,
        *,
        canvas_width: int | None = None,
        canvas_height: int | None = None,
    ) -> float:
        target_viewport = self._resolve_mpr_viewport(view)
        pose_context = self._build_mpr_pose_context(view, volume.shape, series=series)
        # Fitting only needs the full plane geometry. Do not evaluate an
        # entire slab (or populate the image cache) while handling a resize.
        pose = pose_context.poses[target_viewport]
        height, width = pose.output_shape
        pixel_aspect_x, pixel_aspect_y = self._get_mpr_display_aspect_xy_from_pose(pose)
        if target_viewport == MPR_VIEWPORT_AXIAL:
            view.current_index, _ = self._get_mpr_viewport_index_info(
                view, volume.shape, target_viewport, cursor=pose_context.cursor, geometry=pose_context.geometry,
            )
        return self._fitted_plane_zoom(
            view, width, height, pixel_aspect_x, pixel_aspect_y,
            pet_margin=self._is_pet_series(series), canvas_width=canvas_width, canvas_height=canvas_height,
        )

    def _fit_mpr_view_to_plane(self, view: ViewRecord, series: SeriesRecord, volume: np.ndarray) -> None:
        view.zoom = self._calculate_mpr_fit_zoom_for_size(view, series, volume)

    def _is_mpr_view_at_auto_fit_size(
        self,
        view: ViewRecord,
        *,
        canvas_width: int | None,
        canvas_height: int | None,
    ) -> bool:
        if not canvas_width or not canvas_height:
            return False
        if (
            abs(float(view.offset_x)) > 1e-6
            or abs(float(view.offset_y)) > 1e-6
            or int(view.rotation_degrees) != 0
            or bool(view.hor_flip)
            or bool(view.ver_flip)
        ):
            return False
        series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        volume = self._get_series_volume(series)
        if self._is_pet_series(series):
            pet_display = self._build_fusion_pet_display_volume(series, volume, view.pet_unit)
            volume = pet_display.volume
        expected_zoom = self._calculate_mpr_fit_zoom_for_size(
            view,
            series,
            volume,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
        )
        tolerance = max(1e-3, abs(float(expected_zoom)) * 1e-3)
        return abs(float(view.zoom) - float(expected_zoom)) <= tolerance

    def _fit_initialized_mpr_view_to_source(self, view: ViewRecord) -> None:
        series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        volume = self._get_series_volume(series)
        if self._is_pet_series(series):
            pet_display = self._build_fusion_pet_display_volume(series, volume, view.pet_unit)
            volume = pet_display.volume
            view.pet_unit = pet_display.unit
            view.pet_unit_label = pet_display.unit_label
        self._fit_mpr_view_to_plane(view, series, volume)
        view.offset_x = 0.0
        view.offset_y = 0.0
        self._reset_drag_state(view)
        view.is_initialized = True
