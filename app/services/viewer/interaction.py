from __future__ import annotations

"""Hover, measurement, annotation, and operation entry points."""

import math
from dataclasses import replace
from datetime import datetime, timezone

from app.models.measurement import MeasurementMetrics
from app.services.drawing_source import current_drawing, source_version
from app.schemas.ramp import RampRequest, RampResponse, RampSourceRequest, RampSourceResponse, RampReferenceRequest, RampReferenceResponse
from app.services.ramp_reference import reference_png
from app.schemas.view import QaStackSliceIdentity
from app.services.qa_source import qa_source_proofs
from app.services.pet_sampling import valid_hover
from app.services.ramp_qa import measure_ramp
from app.services.measurement_geometry import freeform_pixel_boundary
from app.services.mr_display import is_mr, scalar_unit
from app.services.series_references import current_presentation_states
from app.services.view_reanchor import refresh_mpr_cursor
from app.services.viewer.shared import *  # noqa: F403


ALIGNMENT_MEASUREMENT_TOOL_TYPES = frozenset({"alignment-horizontal", "alignment-vertical"})
ALIGNMENT_SPACING_UNAVAILABLE_LABEL = "DICOM Pixel Spacing unavailable"
ALIGNMENT_UNSUPPORTED_VIEW_LABEL = "Available only in 2D CT views"


class ViewerInteractionMixin:
    def handle_view_operation(
        self,
        payload: ViewOperationRequest,
        workspace_id: str | None = None,
        *,
        defer_render: bool = False,
    ) -> OperationRenderOutcome:
        return handle_view_operation(self, payload, workspace_id=workspace_id, defer_render=defer_render)

    def _build_remote_frame_identity(
        self,
        view: ViewRecord,
        series: SeriesRecord | None,
        *, fast_preview: bool = False,
    ) -> tuple[str, str]:
        group = view.view_group
        is_mpr = self._is_mpr_view_type(view.view_type)
        is_fusion = group is not None and group.group_type == "fusion"
        data_version = self._build_series_volume_cache_key(series) if series is not None else ""
        if is_fusion:
            _, ct, pet = self._resolve_fusion_group_series(view)
            data_version += ":" + self._build_series_volume_cache_key(ct) + ":" + self._build_series_volume_cache_key(pet)

        if is_mpr:
            # COR/SAG are planes through the shared cursor, not stack instance indices.
            viewport = self._resolve_mpr_viewport(view)
            indices = (view.mpr_axial_index, view.mpr_coronal_index, view.mpr_sagittal_index)
            mip = view.mpr_mip
            slab = mip.viewports.get(viewport)
            plane = (viewport, indices, self._get_mpr_revision(group), getattr(group, "mpr_sampling_revision", None),
                     mip.enabled, mip.algorithm, slab.thickness if slab else None, view.mpr_segmentation.client_revision)
        elif is_fusion:
            plane = (view.fusion_pane_role, group.fusion_axial_index, group.fusion_revision, group.fusion_pet_unit,
                     self._fusion_registration_visual_key(group.fusion_registration),
                     group.fusion_alpha, group.fusion_ct_pseudocolor_preset, group.fusion_pet_pseudocolor_preset,
                     group.fusion_pet_pane_pseudocolor_preset, group.fusion_mip_pseudocolor_preset,
                     group.fusion_pet_window.window_width, group.fusion_pet_window.window_center)
        elif self._is_3d_view_type(view.view_type):
            plane = (view.rotation_quaternion, view.render_3d_mode, view.volume_preset, view.volume_remove_bed,
                     view.volume_clip_mode, view.volume_clip_points, view.volume_clip_rotation_quaternion,
                     view.volume_render_config, view.surface_render_config, view.pet_unit)
            if view.transform.volume_clip_projection is not None:
                plane = (*plane, view.transform.volume_clip_projection)
        else:
            plane = (view.current_index, view.pet_unit)

        # Hover coordinates are normalized to the presented canvas. A pan, flip,
        # fit, or resize can change the source pixel under the same pointer.
        # Live exports also bind the display choices, including same-plane window changes.
        identity = (view.view_id, view.series_id, view.secondary_series_id, view.view_type, data_version, plane,
                    view.window_width, view.window_center, view.prefer_voi_lut, view.pseudocolor_preset,
                    view.width, view.height,
                    view.zoom, view.offset_x, view.offset_y, view.rotation_degrees,
                    view.hor_flip, view.ver_flip, getattr(view, "phase_index", None))
        if fast_preview:
            # Preview interpolation and extent can differ even at equal bitmap dimensions.
            identity = (*identity, "preview")
        frame_id = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:24]
        return frame_id, data_version

    def handle_view_hover(
        self,
        payload: ViewHoverRequest,
        workspace_id: str | None = None,
    ) -> ViewHoverResponse:
        live_view = compat.view_registry.get(payload.view_id, workspace_id=workspace_id)
        # Render also works on a private view snapshot. Sampling a mutable live
        # transform and identifying it afterwards can attach a new ID to old pixels.
        view = deepcopy(live_view)
        registration = compat.series_registry.registration_version(view.workspace_id)
        try:
            series = compat.series_registry.get(view.series_id, workspace_id=workspace_id)
        except HTTPException:
            series = None
        group = view.view_group
        mpr_revision = getattr(group, "mpr_revision", None)
        fusion_revision = getattr(group, "fusion_revision", None) if getattr(group, "group_type", "") == "fusion" else None
        frame_id, data_version = self._build_remote_frame_identity(view, series)
        stale = bool((payload.frame_id and payload.frame_id != frame_id)
                     or (payload.data_version and payload.data_version != data_version))
        row, col, pixel_value, value_label, value_unit = 0, 0, None, None, None
        if self._is_fusion_view_type(view.view_type):
            stale = stale or view.fusion_drawing_frame is None or view.fusion_drawing_frame.frame_id != frame_id
        if not stale:
            row, col, pixel_value, value_label, value_unit = self._resolve_hover_sample_for_workspace(
                view, payload.x, payload.y, workspace_id=workspace_id)
            stale = (registration is not compat.series_registry.registration_version(view.workspace_id)
                     or (frame_id, data_version) != self._build_remote_frame_identity(live_view, series))
            if stale:
                row, col, pixel_value = 0, 0, None
        return ViewHoverResponse(
            viewId=view.view_id,
            row=row,
            col=col,
            pixelValue=pixel_value,
            valueLabel=value_label,
            valueUnit=value_unit,
            displayText=self._format_hover_display_text(row, col, pixel_value, value_unit),
            frameId=frame_id,
            dataVersion=data_version,
            mprRevision=mpr_revision,
            fusionRevision=fusion_revision,
            stale=stale,
        )

    @staticmethod
    def _format_hover_display_text(
        row: int,
        col: int,
        pixel_value: float | None,
        value_unit: str | None,
    ) -> str | None:
        """Build the authoritative cursor readout sent to clients."""

        if row < 1 or col < 1 or pixel_value is None or not np.isfinite(pixel_value):
            return None
        if str(value_unit or "").strip().upper() == "HU":
            value_text = str(int(round(float(pixel_value))))
        else:
            value_text = f"{float(pixel_value):.3f}".rstrip("0").rstrip(".")
        unit_text = str(value_unit or "").strip()
        return f"X:{col:>4d} Y:{row:>4d} {value_text:>6}{f' {unit_text}' if unit_text else ''}"

    def build_mpr_state_update_payload(
        self,
        view_id: str,
        *,
        workspace_id: str | None = None,
        mpr_revision: int | None = None,
    ) -> dict[str, object] | None:
        return self.build_mpr_state_update_payloads(
            (view_id,),
            workspace_id=workspace_id,
            mpr_revision=mpr_revision,
        ).get(view_id)

    def build_mpr_state_update_payloads(
        self,
        view_ids: tuple[str, ...],
        *,
        workspace_id: str | None = None,
        mpr_revision: int | None = None,
    ) -> dict[str, dict[str, object]]:
        grouped_views: OrderedDict[tuple[str, str], list[ViewRecord]] = OrderedDict()
        for view_id in dict.fromkeys(view_ids):
            view = compat.view_registry.get(view_id, workspace_id=workspace_id)
            if not self._is_mpr_view_type(view.view_type):
                continue
            group_key = view.view_group.group_id if view.view_group is not None else view.view_id
            grouped_views.setdefault((str(group_key), view.series_id), []).append(view)

        payloads: dict[str, dict[str, object]] = {}
        for views in grouped_views.values():
            if not views:
                continue
            source_view = views[0]
            series = compat.series_registry.get(source_view.series_id, workspace_id=workspace_id)
            # A state-only event can reach the client before the first image.
            refresh_mpr_cursor(self, source_view, series)
            volume = self._get_series_volume(series)
            for view in views:
                ensure_view_size(view)
                if not view.is_initialized:
                    self._initialize_mpr_viewport(view)
                    view.is_initialized = True
            pose_context = self._build_mpr_pose_context(source_view, volume.shape, series=series)
            for view in views:
                payload = self._build_mpr_state_update_payload_from_context(
                    view,
                    volume_shape=volume.shape,
                    pose_context=pose_context,
                    mpr_revision=mpr_revision,
                )
                if payload is not None:
                    payloads[view.view_id] = payload
        return payloads

    def _build_mpr_state_update_payload_from_context(
        self,
        view: ViewRecord,
        *,
        volume_shape: tuple[int, int, int],
        pose_context: MprPoseContext,
        mpr_revision: int | None = None,
    ) -> dict[str, object] | None:
        if not self._is_mpr_view_type(view.view_type):
            return None

        ensure_view_size(view)

        target_viewport = self._resolve_mpr_viewport(view)
        target_plane_pose = pose_context.poses[target_viewport]
        pixel_aspect_x, pixel_aspect_y = self._get_mpr_display_aspect_xy_from_pose(target_plane_pose)
        full_plane_height, full_plane_width = target_plane_pose.output_shape
        render_plan = self._build_render_plan_for_shape(
            view,
            full_plane_height,
            full_plane_width,
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
        )
        metadata_image_transform = compat.viewport_transformer.build_image_to_canvas_transform(
            image_width=full_plane_width,
            image_height=full_plane_height,
            canvas_width=render_plan.render_view.width or 0,
            canvas_height=render_plan.render_view.height or 0,
            view=render_plan.render_view,
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
        )
        current, total = self._get_mpr_viewport_index_info(
            view,
            volume_shape,
            target_viewport,
            cursor=pose_context.cursor,
            geometry=pose_context.geometry,
        )
        if target_viewport == MPR_VIEWPORT_AXIAL:
            view.current_index = current
        mpr_crosshair_overlay = self._build_mpr_crosshair_overlay(
            render_plan.render_view,
            volume_shape,
            target_plane_pose.output_shape,
            metadata_image_transform,
            pose_context=pose_context,
        )
        frame_payload = self._build_mpr_frame_payload(pose_context.cursor, pose_context.geometry)
        cursor_payload = self._build_mpr_cursor_payload(pose_context.cursor)
        plane_payload = self._build_mpr_plane_payload(
            view,
            target_viewport,
            plane_pose=target_plane_pose,
            geometry=pose_context.geometry,
            image_transform=metadata_image_transform,
        )
        crosshair_payload = self._build_mpr_crosshair_info(mpr_crosshair_overlay)
        payload: dict[str, object] = {
            "viewId": view.view_id,
            "slice_info": SliceInfo(current=current, total=total).model_dump(by_alias=True),
            "mprRevision": mpr_revision if mpr_revision is not None else self._get_mpr_revision(view.view_group),
            "mprCrosshairMode": self._get_mpr_crosshair_mode(view.view_group),
            "mprSegmentationConfig": self._serialize_mpr_segmentation_config(
                view.mpr_segmentation
            ).model_dump(by_alias=True),
        }
        if frame_payload is not None:
            payload["mprFrame"] = frame_payload.model_dump(by_alias=True)
        if cursor_payload is not None:
            payload["mprCursor"] = cursor_payload.model_dump(by_alias=True)
        if plane_payload is not None:
            payload["mprPlane"] = plane_payload.model_dump(by_alias=True)
        if crosshair_payload is not None:
            payload["mpr_crosshair"] = crosshair_payload.model_dump(by_alias=True)
        return payload

    def get_series_corner_info(
        self,
        payload: CornerInfoRequest,
        workspace_id: str | None = None,
    ) -> CornerInfoResponse:
        series = compat.series_registry.get(payload.series_id, workspace_id=workspace_id)
        _, reference_cached = self._get_reference_instance_and_cache(series)
        overlay = self._build_series_corner_info_overlay(
            series,
            reference_cached.dataset if reference_cached is not None else None,
        )
        return CornerInfoResponse(cornerInfo=self._serialize_corner_info_overlay(overlay))

    def get_montage_corner_info(
        self,
        series_id: str,
        slice_index: int,
        *,
        window_width: float | None = None,
        window_center: float | None = None,
        workspace_id: str | None = None,
    ) -> CornerInfoResponse:
        """Return full corner metadata for one montage slice without mutating a view."""

        series = compat.series_registry.get(series_id, workspace_id=workspace_id)
        if not series.is_image_series or not series.instances:
            raise HTTPException(status_code=400, detail="Series does not contain renderable image instances")
        if slice_index < 0 or slice_index >= len(series.instances):
            raise HTTPException(status_code=404, detail="Montage slice index is out of range")

        _, cached = self._get_indexed_instance_and_cache(series, slice_index)
        if cached is None:
            raise HTTPException(status_code=422, detail="Montage slice metadata could not be decoded")

        view = ViewRecord(
            view_id=f"montage-corner-info:{series.series_id}:{slice_index}",
            series_id=series.series_id,
            view_type="PET" if str(series.modality or "").strip().upper() in {"PT", "PET"} else "Stack",
            workspace_id=series.workspace_id,
        )
        view.current_index = slice_index
        view.window_width = (
            float(window_width)
            if window_width is not None and math.isfinite(float(window_width)) and float(window_width) > 0
            else (
                cached.window_width
                if cached.window_width is not None
                else self._derive_default_window_width(cached)
            )
        )
        view.window_center = (
            float(window_center)
            if window_center is not None and math.isfinite(float(window_center))
            else (
                cached.window_center
                if cached.window_center is not None
                else self._derive_default_window_center(cached)
            )
        )

        series_overlay = self._build_series_corner_info_overlay(series, cached.dataset)
        slice_overlay = self._build_slice_corner_info_overlay(
            view,
            series,
            cached.dataset,
            current_index=slice_index,
            total_slices=len(series.instances),
            viewport_label="PET" if view.view_type == "PET" else "Stack",
        )

        def merge_lines(base: tuple[str, ...], overlay: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(dict.fromkeys((*base, *overlay)))

        merged_overlay = CornerInfoOverlay(
            top_left=merge_lines(series_overlay.top_left, slice_overlay.top_left),
            top_right=merge_lines(series_overlay.top_right, slice_overlay.top_right),
            bottom_left=merge_lines(series_overlay.bottom_left, slice_overlay.bottom_left),
            bottom_right=merge_lines(series_overlay.bottom_right, slice_overlay.bottom_right),
            tags={
                **series_overlay.tags,
                **slice_overlay.tags,
            },
        )
        return CornerInfoResponse(cornerInfo=self._serialize_corner_info_overlay(merged_overlay))

    def analyze_mtf(
        self,
        payload: ViewMtfAnalyzeRequest,
        workspace_id: str | None = None,
    ) -> ViewMtfAnalyzeResponse:
        compat.view_registry.get(payload.view_id, workspace_id=workspace_id)
        return self._mtf_analysis_service.analyze(payload)

    def _ramp_source(self, view_id, index, workspace_id, expected=None):
        view = compat.view_registry.get(view_id, workspace_id=workspace_id)
        if view.view_type != "Stack":
            raise HTTPException(status_code=422, detail="Wire-ramp QA requires an original grayscale Stack.")
        series = compat.series_registry.get(view.series_id, workspace_id=workspace_id)
        if index >= len(series.instances) or not series.instances[index].sop_instance_uid:
            raise HTTPException(status_code=409, detail="The requested ramp source no longer matches this view.")
        instance = series.instances[index]
        target = QaStackSliceIdentity(seriesId=view.series_id,index=index,sopInstanceUid=instance.sop_instance_uid)
        if expected is not None and expected != target:
            raise HTTPException(status_code=409, detail="The requested ramp source no longer matches this view.")
        # The QA identity endpoint explicitly fingerprints the file's current samples.
        try:
            cached = compat.dicom_cache.get(target.sop_instance_uid, instance.path)
        except OSError as exc:
            raise HTTPException(409, "The ramp source is unavailable; reload the series.") from exc
        ds = cached.dataset
        identity = (("SOPInstanceUID", target.sop_instance_uid), ("SeriesInstanceUID", series.series_instance_uid),
                    ("StudyInstanceUID", series.study_instance_uid))
        if (any(value and str(ds.get(tag, "")).strip() != value for tag, value in identity)
                or not series.matches_source_patient(ds)):
            raise HTTPException(409, "The requested ramp source no longer matches this view.")
        spacing = self._get_stack_spacing_xy(ds)
        pixels = cached.source_pixels
        if (spacing is None or pixels.ndim != 2 or getattr(ds, "SamplesPerPixel", None) != 1
                or getattr(ds, "PhotometricInterpretation", None) not in ("MONOCHROME1", "MONOCHROME2")):
            raise HTTPException(status_code=422, detail="Wire-ramp QA needs monochrome pixels with valid patient PixelSpacing.")
        if hasattr(ds, "PixelPaddingValue"):
            pixels = cached.numeric_pixels()
        if cached.ramp_source_proofs is None:
            domain = f"ramp-source-v1:{ds.PhotometricInterpretation}:{scalar_unit(ds)}:{getattr(ds, 'Units', '')}"
            cached.ramp_source_proofs = qa_source_proofs(ds, pixels, spacing, domain=domain)
        fingerprint, legacy = cached.ramp_source_proofs
        return pixels, RampSourceResponse(sourceSlice=target, fingerprint=fingerprint, legacyFingerprint=legacy,
                                          width=pixels.shape[1], height=pixels.shape[0], spacingXyMm=spacing), cached

    def identify_qa_ramp(self, payload: RampSourceRequest, workspace_id: str) -> RampSourceResponse:
        return self._ramp_source(payload.view_id, payload.index, workspace_id)[1]

    def render_qa_ramp_reference(self, payload: RampReferenceRequest, workspace_id: str) -> RampReferenceResponse:
        pixels, source, cached = self._ramp_source(payload.view_id, payload.source_slice.index, workspace_id, payload.source_slice)
        if source.fingerprint != payload.fingerprint:
            raise HTTPException(status_code=409, detail="Reference pixels or geometry no longer match the measured frame.")
        window = payload.window
        png = reference_png(pixels, window.ww if window else cached.window_width,
                            window.wl if window else cached.window_center,
                            cached.dataset.PhotometricInterpretation == "MONOCHROME1", payload.preset,
                            dataset=cached.dataset, voi_lut=None if window else cached.voi_lut)
        return RampReferenceResponse(**source.model_dump(by_alias=True), png=png)

    def analyze_qa_ramp(self, payload: RampRequest, workspace_id: str) -> RampResponse:
        pixels, source, _ = self._ramp_source(payload.view_id, payload.source_slice.index, workspace_id, payload.source_slice)
        cols, rows = zip(*payload.pixel_corners)
        if not (-.5 <= min(cols) <= max(cols) <= pixels.shape[1]-.5
                and -.5 <= min(rows) <= max(rows) <= pixels.shape[0]-.5):
            raise HTTPException(status_code=422, detail="Ramp rectangle extends outside the source frame.")
        left, right = math.ceil(min(cols)), math.floor(max(cols))
        top, bottom = math.ceil(min(rows)), math.floor(max(rows))
        roi = pixels[top:bottom+1, left:right+1]
        try:
            result = measure_ramp(roi, source.spacing_xy_mm, payload.direction, payload.method, payload.angle_degrees)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return RampResponse(**result.model_dump(by_alias=True), sourceSlice=source.source_slice,
                            sourceFingerprint=source.fingerprint, algorithmVersion="ramp-v1", computedAt=datetime.now(timezone.utc).isoformat(),
                            pixelBounds=(left, top, right, bottom), sampleCount=roi.size, requestedMethod=payload.method)

    def analyze_qa_water(
        self,
        payload: ViewQaWaterAnalyzeRequest,
        workspace_id: str | None = None,
    ) -> ViewQaWaterAnalyzeResponse:
        view = compat.view_registry.get(payload.view_id, workspace_id=workspace_id)
        series = compat.series_registry.get(view.series_id, workspace_id=workspace_id)
        if not series.instances or not all(item.ct_hu_supported for item in series.instances):
            raise HTTPException(status_code=422, detail="Water phantom QA requires a calibrated HU CT series.")
        target = payload.source_slice
        if (payload.air_placement is not None or payload.air_placements is not None) and (target is None or payload.metrics != ["air"]):
            raise HTTPException(status_code=422, detail="Manual air placement requires a source slice and the external air task.")
        if target is not None:
            if (view.view_type != "Stack" or target.series_id != view.series_id
                    or target.index >= len(series.instances)
                    or series.instances[target.index].sop_instance_uid != target.sop_instance_uid):
                raise HTTPException(status_code=409, detail="The requested QA slice no longer matches this view.")
        sample_view = replace(view, current_index=target.index if target else view.current_index)
        dataset = None
        if sample_view.view_type == "Stack":
            instance = series.instances[sample_view.current_index]
            if instance.sop_instance_uid:
                dataset = compat.dicom_cache.get_registered(instance).dataset
                if not series.matches_source_patient(dataset):
                    raise HTTPException(409, "The requested QA source no longer matches this view.")
        return self._water_phantom_qa_service.analyze(payload, sample_view, source_dataset=dataset)

    def _resolve_hover_row_col(self, view: ViewRecord, normalized_x: float, normalized_y: float) -> tuple[int, int]:
        return self._resolve_hover_row_col_for_workspace(view, normalized_x, normalized_y)

    def _resolve_hover_row_col_for_workspace(
        self,
        view: ViewRecord,
        normalized_x: float,
        normalized_y: float,
        workspace_id: str | None = None,
    ) -> tuple[int, int]:
        row, col, _, _, _ = self._resolve_hover_sample_for_workspace(
            view,
            normalized_x,
            normalized_y,
            workspace_id=workspace_id,
        )
        return (row, col)

    def _resolve_hover_sample_for_workspace(
        self,
        view: ViewRecord,
        normalized_x: float,
        normalized_y: float,
        workspace_id: str | None = None,
    ) -> tuple[int, int, float | None, str | None, str | None]:
        if not view.width or not view.height or self._is_3d_view_type(view.view_type):
            return (0, 0, None, None, None)

        source_pixels, dataset, modality, value_label, value_unit = self._get_hover_source_context(
            view,
            workspace_id=workspace_id,
        )
        if source_pixels.ndim < 2 or source_pixels.shape[0] <= 0 or source_pixels.shape[1] <= 0:
            return (0, 0, None, value_label, value_unit)
        image_width, image_height, image_transform, canvas_width, canvas_height = self._build_hover_mapping_context(
            view,
            workspace_id=workspace_id,
            source_dimensions=(int(source_pixels.shape[1]), int(source_pixels.shape[0])),
        )
        row, col = map_normalized_canvas_to_image_row_col(
            normalized_x,
            normalized_y,
            image_width=image_width,
            image_height=image_height,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            image_transform=image_transform,
        )
        if row < 1 or col < 1:
            return (0, 0, None, value_label, value_unit)

        if value_label in {"PET", "PET MIP"}:
            frame = view.fusion_drawing_frame
            if not valid_hover(source_pixels, image_transform, frame.pet_sampling_bounds if frame else None,
                               canvas_width, canvas_height, normalized_x, normalized_y, row, col):
                return (row, col, None, value_label, value_unit)
        sample = np.asarray(source_pixels)[row - 1, col - 1]
        if np.ndim(sample) != 0:
            return (row, col, None, value_label, value_unit)
        pixel_value = float(sample)
        if not np.isfinite(pixel_value):
            return (row, col, None, value_label, value_unit)

        return (row, col, pixel_value, value_label, value_unit)

    def _get_hover_source_context(
        self,
        view: ViewRecord,
        workspace_id: str | None = None,
    ) -> tuple[np.ndarray, Any | None, str, str, str | None]:
        if self._is_fusion_view_type(view.view_type):
            frame = self._require_fusion_drawing_frame(view)
            return frame.pixels, None, frame.label, frame.label, frame.unit
        series = compat.series_registry.get(view.series_id, workspace_id=workspace_id)
        modality = str(series.modality or "").strip().upper()
        instance_index = max(0, min(int(view.current_index), len(series.instances) - 1)) if series.instances else 0
        instance = series.instances[instance_index] if series.instances else None
        cached = (
            compat.dicom_cache.get_registered(instance)
            if instance is not None and instance.sop_instance_uid
            else None
        )
        dataset = cached.dataset if cached is not None else None

        if self._is_mpr_view_type(view.view_type):
            volume = self._get_series_volume(series)
            pet_display: FusionPetDisplayVolume | None = None
            if self._is_pet_series(series):
                requested_unit = view.view_group.pet_unit if view.view_group is not None else view.pet_unit
                pet_display = self._build_fusion_pet_display_volume(series, volume, requested_unit)
                volume = pet_display.volume
            if not view.is_initialized:
                self._initialize_mpr_viewport(view)
                view.is_initialized = True
            target_viewport = self._resolve_mpr_viewport(view)
            source_pixels, _, _ = self._extract_mpr_plane(view, volume, target_viewport, ignore_invalid=True)
            if pet_display is not None:
                return source_pixels, dataset, modality, "PET", pet_display.unit_label
        elif self._is_pet_series(series):
            pet_display = self._build_fusion_pet_display_volume(
                series,
                self._get_series_native_slice_volume(series),
                view.pet_unit,
                source_kind="native",
            )
            index = max(0, min(int(view.current_index), pet_display.volume.shape[0] - 1))
            source_pixels = np.asarray(pet_display.volume[index], dtype=np.float32)
            return source_pixels, dataset, modality, "PET", pet_display.unit_label
        elif cached is not None:
            source_pixels = (cached.numeric_pixels()
                             if hasattr(dataset, "PixelPaddingValue") and cached.source_pixels.ndim == 2 else cached.source_pixels)
        else:
            source_pixels = np.empty((0, 0), dtype=np.float32)

        unit = scalar_unit(dataset)
        return np.asarray(source_pixels), dataset, modality, modality or "Value", unit

    def _build_hover_mapping_context(
        self,
        view: ViewRecord,
        workspace_id: str | None = None,
        source_dimensions: tuple[int, int] | None = None,
    ) -> tuple[int, int, Any, int, int]:
        """Prepare the source-image dimensions and inverse transform used for hover lookup."""

        if self._is_fusion_view_type(view.view_type):
            frame = self._require_fusion_drawing_frame(view)
            height, width = frame.pixels.shape
            return width, height, frame.transform, view.width or 0, view.height or 0

        image_width, image_height = source_dimensions or self._get_hover_source_dimensions(
            view,
            workspace_id=workspace_id,
        )
        pixel_aspect_x = 1.0
        pixel_aspect_y = 1.0
        if self._is_mpr_view_type(view.view_type):
            series = compat.series_registry.get(view.series_id, workspace_id=workspace_id)
            target_viewport = self._resolve_mpr_viewport(view)
            volume = self._get_series_volume(series)
            pose_context = self._build_mpr_pose_context(view, volume.shape, series=series)
            pixel_aspect_x, pixel_aspect_y = self._get_mpr_display_aspect_xy_from_pose(
                pose_context.poses[target_viewport]
            )
        elif view.view_type in {"Stack", "PET"}:
            series = compat.series_registry.get(view.series_id, workspace_id=workspace_id)
            _, cached = self._get_indexed_instance_and_cache(series, view.current_index)
            pixel_aspect_x, pixel_aspect_y = self._get_display_aspect_xy_from_spacing(
                self._get_stack_spacing_xy(cached.dataset if cached is not None else None)
            )
        # Settled Stack/PET and MPR frames use the full viewport. Reconstructing
        # the rounded fast-preview dimensions here shifts fractional coordinates.
        image_transform = compat.viewport_transformer.build_image_to_canvas_transform(
            image_width=image_width,
            image_height=image_height,
            canvas_width=view.width or 0,
            canvas_height=view.height or 0,
            view=view,
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
        )
        return (
            image_width,
            image_height,
            image_transform,
            view.width or 0,
            view.height or 0,
        )

    def _get_hover_source_dimensions(self, view: ViewRecord, workspace_id: str | None = None) -> tuple[int, int]:
        if self._is_mpr_view_type(view.view_type):
            series = compat.series_registry.get(view.series_id, workspace_id=workspace_id)
            volume = self._get_series_volume(series)
            if not view.is_initialized:
                self._initialize_mpr_viewport(view)
                view.is_initialized = True
            target_viewport = self._resolve_mpr_viewport(view)
            plane_pixels, _, _ = self._extract_mpr_plane(view, volume, target_viewport)
            return (int(plane_pixels.shape[1]), int(plane_pixels.shape[0]))

        series = compat.series_registry.get(view.series_id, workspace_id=workspace_id)
        instance = series.instances[view.current_index]
        if not instance.sop_instance_uid:
            return (0, 0)
        cached = compat.dicom_cache.get_registered(instance)
        return (int(cached.source_pixels.shape[1]), int(cached.source_pixels.shape[0]))

    def _resolve_normalized_point_to_image_point(
        self,
        view: ViewRecord,
        normalized_x: float,
        normalized_y: float,
    ) -> MeasurementPoint:
        image_width, image_height, image_transform, canvas_width, canvas_height = self._build_hover_mapping_context(view)
        if image_width <= 0 or image_height <= 0 or canvas_width <= 0 or canvas_height <= 0:
            raise HTTPException(status_code=400, detail="View is not ready for measurement")

        x = max(0.0, min(1.0, float(normalized_x)))
        y = max(0.0, min(1.0, float(normalized_y)))
        max_canvas_x = max(float(canvas_width) - 1e-6, 0.0)
        max_canvas_y = max(float(canvas_height) - 1e-6, 0.0)
        canvas_x = min(max(x * float(canvas_width), 0.0), max_canvas_x)
        canvas_y = min(max(y * float(canvas_height), 0.0), max_canvas_y)

        affine_matrix, offset = image_transform.inverse_components()
        source_point = affine_matrix @ np.asarray([canvas_x, canvas_y], dtype=np.float64) + offset
        return MeasurementPoint(x=float(source_point[0]), y=float(source_point[1]))

    @staticmethod
    def _require_fusion_drawing_frame(view):
        if view.fusion_drawing_frame is None:
            raise HTTPException(409, "Wait for a complete fusion image before drawing.")
        return view.fusion_drawing_frame

    def _resolve_measurement_source_context(
        self,
        view: ViewRecord,
    ) -> tuple[np.ndarray, tuple[float, float] | None, MeasurementSliceContext]:
        if self._is_fusion_view_type(view.view_type):
            frame = self._require_fusion_drawing_frame(view)
            return frame.pixels, frame.spacing_xy, frame.context
        if self._is_mpr_view_type(view.view_type):
            series = compat.series_registry.get(view.series_id)
            volume = self._get_series_volume(series)
            if self._is_pet_series(series):
                requested_unit = view.view_group.pet_unit if view.view_group is not None else view.pet_unit
                volume = self._build_fusion_pet_display_volume(series, volume, requested_unit).volume
            target_viewport = self._resolve_mpr_viewport(view)
            plane_pixels, current_index, _ = self._extract_mpr_plane(view, volume, target_viewport, ignore_invalid=True)
            pose_context = self._build_mpr_pose_context(view, volume.shape, series=series)
            # An identity fallback plane is a display grid, not millimeter calibration.
            transform = self._get_series_patient_transform(series)
            spacing = (self._get_mpr_spacing_xy_from_pose(pose_context.poses[target_viewport])
                       if transform is not None and transform.shape == volume.shape else None)
            return (
                plane_pixels,
                spacing,
                MeasurementSliceContext(kind="mpr", slice_index=current_index, source_version=source_version(self, series)),
            )

        series = compat.series_registry.get(view.series_id)
        instance = series.instances[view.current_index]
        if not instance.sop_instance_uid:
            raise HTTPException(status_code=400, detail="DICOM instance does not contain SOPInstanceUID")
        cached = compat.dicom_cache.get_registered(instance)
        source_pixels = cached.source_pixels
        if source_pixels.ndim == 2 and (is_mr(cached.dataset) or hasattr(cached.dataset, "PixelPaddingValue")):
            source_pixels = cached.numeric_pixels()
        if self._is_pet_series(series):
            pet_display = self._build_fusion_pet_display_volume(
                series,
                self._get_series_native_slice_volume(series),
                view.pet_unit,
                source_kind="native",
            )
            index = max(0, min(int(view.current_index), pet_display.volume.shape[0] - 1))
            source_pixels = np.asarray(pet_display.volume[index], dtype=np.float32)
        return (
            source_pixels,
            self._get_stack_spacing_xy(cached.dataset),
            MeasurementSliceContext(
                kind="stack", slice_index=view.current_index, sop_instance_uid=instance.sop_instance_uid,
                source_version=source_version(self, series), instance_digest=getattr(instance, "content_digest", None),
            ),
        )

    def _resolve_measurement_intensity_unit(self, view: ViewRecord) -> str | None:
        if self._is_fusion_view_type(view.view_type):
            return self._require_fusion_drawing_frame(view).unit
        try:
            series = compat.series_registry.get(view.series_id)
        except Exception:
            # Measurements can be restored before the backing series registry
            # has finished loading.  Geometry and cached metrics must remain
            # usable in that state; the quantitative unit is added on the next
            # refresh once the series metadata is available.
            return None
        if self._is_pet_series(series):
            requested_unit = (
                view.view_group.pet_unit
                if self._is_mpr_view_type(view.view_type) and view.view_group is not None
                else view.pet_unit
            )
            is_native_stack = not self._is_mpr_view_type(view.view_type)
            return self._build_fusion_pet_display_volume(
                series,
                (
                    self._get_series_native_slice_volume(series)
                    if is_native_stack
                    else self._get_series_volume(series)
                ),
                requested_unit,
                **({"source_kind": "native"} if is_native_stack else {}),
            ).unit_label
        if str(getattr(series, "modality", None) or "").upper() in {"MR", "CT"}:
            _, cached = self._get_indexed_instance_and_cache(series, view.current_index if not self._is_mpr_view_type(view.view_type) else 0)
            return scalar_unit(cached.dataset) if cached is not None else None
        return None

    def _resolve_mpr_measurement_plane_pose(self, view: ViewRecord) -> PlanePose:
        series = compat.series_registry.get(view.series_id)
        volume = self._get_series_volume(series)
        target_viewport = self._resolve_mpr_viewport(view)
        return self._build_mpr_pose_context(view, volume.shape, series=series).poses[target_viewport]

    def _resolve_mpr_measurement_model_transform(
        self,
        view: ViewRecord,
        *,
        fallback_pivot_world: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        group = view.view_group
        if group is None:
            return np.eye(3, dtype=np.float64), np.asarray(fallback_pivot_world, dtype=np.float64)
        return (
            self._get_mpr_model_rotation_matrix(group),
            self._get_mpr_model_rotation_pivot_world(group, fallback_pivot_world),
        )

    def _capture_mpr_measurement_world_points(
        self,
        view: ViewRecord,
        image_points: tuple[MeasurementPoint, ...],
    ) -> tuple[tuple[float, float, float], ...]:
        if not self._is_mpr_view_type(view.view_type):
            return ()

        plane_pose = self._resolve_mpr_measurement_plane_pose(view)
        rotation, pivot = self._resolve_mpr_measurement_model_transform(
            view,
            fallback_pivot_world=plane_pose.cursor_center_world,
        )
        inverse_rotation = rotation.T
        world_points: list[tuple[float, float, float]] = []
        for point in image_points:
            displayed_world = plane_image_point_to_world(plane_pose, (point.x, point.y))
            source_world = pivot + inverse_rotation @ (displayed_world - pivot)
            world_points.append(tuple(float(value) for value in source_world))
        return tuple(world_points)

    def _project_mpr_measurement_points(self, view, world_points, plane_pose):
        rotation, pivot = self._resolve_mpr_measurement_model_transform(
            view,
            fallback_pivot_world=plane_pose.cursor_center_world,
        )
        projected_points: list[MeasurementPoint] = []
        for source_world_value in world_points:
            source_world = np.asarray(source_world_value, dtype=np.float64)
            displayed_world = pivot + rotation @ (source_world - pivot)
            x, y = world_point_to_plane_image(plane_pose, displayed_world)
            projected_points.append(MeasurementPoint(x=x, y=y))

        return tuple(projected_points)

    def _project_mpr_measurement_to_current_plane(
        self,
        view: ViewRecord,
        measurement: MeasurementRecord,
    ) -> MeasurementRecord:
        if not measurement.world_points:
            return measurement
        plane = self._resolve_mpr_measurement_plane_pose(view)
        next_points = self._project_mpr_measurement_points(view, measurement.world_points, plane)
        source_pixels, spacing_xy, current_context = self._resolve_measurement_source_context(view)
        metrics, label_lines = build_measurement_metrics(
            measurement.tool_type,
            next_points,
            source_pixels,
            spacing_xy,
            freeform_mode=measurement.freeform_mode,
            intensity_unit=self._resolve_measurement_intensity_unit(view),
        )
        next_context = (
            MeasurementSliceContext(
                kind=measurement.slice_context.kind,
                slice_index=current_context.slice_index,
                sop_instance_uid=measurement.slice_context.sop_instance_uid,
            )
            if measurement.scope == "series"
            else measurement.slice_context
        )
        return replace(
            measurement,
            points=next_points,
            slice_context=next_context,
            metrics=metrics,
            label_anchor=next_points[1],
            label_lines=label_lines,
        )

    @staticmethod
    def _resolve_measurement_tool_type(payload: ViewOperationRequest) -> str | None:
        tool_type = str(payload.sub_op_type or "").strip().lower()
        return tool_type if tool_type in MEASUREMENT_TOOL_TYPES else None

    def _resolve_measurement_image_points(
        self,
        view: ViewRecord,
        payload: ViewOperationRequest,
    ) -> tuple[MeasurementPoint, ...]:
        return tuple(
            self._resolve_normalized_point_to_image_point(view, point.x, point.y)
            for point in (payload.points or [])
        )

    @staticmethod
    def _is_empty_measurement(tool_type: str, points: tuple[MeasurementPoint, ...]) -> bool:
        if tool_type in {"curve", "freeform"}:
            return len(points) < get_measurement_point_requirement(tool_type).min_points
        if tool_type == "angle" or len(points) < 2:
            return False
        start, end = points[:2]
        return abs(end.x - start.x) < 1e-3 and abs(end.y - start.y) < 1e-3

    @staticmethod
    def _serialize_measurement_metrics(metrics) -> dict[str, float | str | None]:
        return {
            "length": metrics.length,
            "width": metrics.width,
            "height": metrics.height,
            "area": metrics.area,
            **({"perimeter": metrics.perimeter} if metrics.perimeter is not None else {}),
            "angleDegrees": metrics.angle_degrees,
            "mean": metrics.mean,
            "sd": metrics.standard_deviation,
            "min": metrics.minimum,
            "max": metrics.maximum,
            "unit": metrics.unit,
            "areaUnit": metrics.area_unit,
        }

    def _build_measurement_preview_payload(
        self,
        *,
        view: ViewRecord,
        viewport_key: str,
        tool_type: str,
        slice_index: int,
        label_lines: tuple[str, ...] | list[str] = (),
        metrics=None,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "viewId": view.view_id,
            "viewportKey": viewport_key,
            "toolType": tool_type,
            "labelLines": list(label_lines),
            "sliceIndex": slice_index,
        }
        if metrics is not None:
            payload["metrics"] = self._serialize_measurement_metrics(metrics)
        return payload

    @staticmethod
    def _freeform_mode(view, payload):
        if payload.sub_op_type != "freeform":
            return "polygon"
        for previous in view.measurements:
            if previous.measurement_id == payload.measurement_id:
                return previous.freeform_mode
        return payload.freeform_mode or "smooth"

    @staticmethod
    def _drawing_metrics(view, tool_type, points, pixels, spacing_xy, *, intensity_unit, freeform_mode):
        metrics, labels = build_measurement_metrics(
            tool_type, points, pixels, spacing_xy, intensity_unit=intensity_unit, freeform_mode=freeform_mode,
        )
        frame = getattr(view, "fusion_drawing_frame", None)
        if frame is not None and tool_type in {"rect", "ellipse", "freeform"}:
            if frame.ct_pixels is not None:
                _, ct = build_measurement_metrics(
                    tool_type, points, frame.ct_pixels, spacing_xy, intensity_unit=frame.ct_unit, freeform_mode=freeform_mode,
                )
                # Keep the shared geometry once, followed by both groups of statistics.
                labels = (*labels[:2], frame.label, *labels[2:], "CT", *ct[2:])
            elif frame.label == "PET MIP":
                labels = (frame.label, *labels)
        return metrics, labels

    def _build_measurement_preview(self, view: ViewRecord, payload: ViewOperationRequest) -> dict[str, object] | None:
        tool_type = self._resolve_measurement_tool_type(payload)
        if tool_type is None or not payload.points:
            return None

        viewport_key = payload.viewport_key or self._resolve_measurement_viewport_key(view)
        if self._is_alignment_measurement(tool_type) and not self._is_supported_alignment_view(view):
            return self._build_measurement_preview_payload(
                view=view,
                viewport_key=viewport_key,
                tool_type=tool_type,
                slice_index=view.current_index,
                label_lines=(ALIGNMENT_UNSUPPORTED_VIEW_LABEL,),
            )

        image_points = self._resolve_measurement_image_points(view, payload)
        source_pixels, spacing_xy, slice_context = self._resolve_measurement_source_context(view)

        if tool_type == "angle" and len(image_points) < get_measurement_point_requirement(tool_type).min_points:
            return self._build_measurement_preview_payload(
                view=view,
                viewport_key=viewport_key,
                tool_type=tool_type,
                slice_index=slice_context.slice_index,
            )

        if not has_required_measurement_points(tool_type, len(image_points)):
            return None

        if self._is_empty_measurement(tool_type, image_points):
            return self._build_measurement_preview_payload(
                view=view,
                viewport_key=viewport_key,
                tool_type=tool_type,
                slice_index=slice_context.slice_index,
            )

        if self._is_alignment_measurement(tool_type) and not self._has_alignment_physical_context(view, spacing_xy):
            return self._build_measurement_preview_payload(
                view=view,
                viewport_key=viewport_key,
                tool_type=tool_type,
                slice_index=slice_context.slice_index,
                label_lines=(ALIGNMENT_SPACING_UNAVAILABLE_LABEL,),
            )

        metrics, label_lines = self._drawing_metrics(
            view, tool_type,
            image_points,
            source_pixels,
            spacing_xy,
            freeform_mode=self._freeform_mode(view,payload),
            intensity_unit=self._resolve_measurement_intensity_unit(view),
        )
        return self._build_measurement_preview_payload(
            view=view,
            viewport_key=viewport_key,
            tool_type=tool_type,
            slice_index=slice_context.slice_index,
            label_lines=label_lines,
            metrics=metrics,
        )

    def _handle_measurement(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        tool_type = self._resolve_measurement_tool_type(payload)
        if tool_type is None:
            raise HTTPException(status_code=400, detail="Unsupported measurement tool type")
        if not payload.points:
            raise HTTPException(status_code=400, detail="Measurement points are required")

        if self._is_alignment_measurement(tool_type) and not self._is_supported_alignment_view(view):
            raise HTTPException(status_code=400, detail=ALIGNMENT_UNSUPPORTED_VIEW_LABEL)

        if not has_required_measurement_points(tool_type, len(payload.points)):
            return False

        image_points = self._resolve_measurement_image_points(view, payload)

        if self._is_empty_measurement(tool_type, image_points):
            return False

        source_pixels, spacing_xy, slice_context = self._resolve_measurement_source_context(view)
        slice_context = self._with_operation_slice_index(slice_context, payload.slice_index)
        freeform_mode = self._freeform_mode(view,payload)
        if self._is_alignment_measurement(tool_type) and not self._has_alignment_physical_context(view, spacing_xy):
            metrics, label_lines = self._build_alignment_spacing_unavailable_metrics()
        else:
            metrics, label_lines = self._drawing_metrics(
                view, tool_type,
                image_points,
                source_pixels,
                spacing_xy,
                freeform_mode=freeform_mode,
                intensity_unit=self._resolve_measurement_intensity_unit(view),
            )
            if tool_type == "freeform" and metrics.area is None:
                raise HTTPException(status_code=422, detail="Invalid or overly complex freeform ROI")
        world_points = self._capture_mpr_measurement_world_points(view, image_points)

        label_anchor = image_points[1] if tool_type != "angle" else image_points[1]
        measurement_id = str(payload.measurement_id or "").strip() or str(uuid4())
        next_measurement = MeasurementRecord(
            measurement_id=measurement_id,
            tool_type=tool_type,
            points=image_points,
            freeform_mode=freeform_mode,
            slice_context=slice_context,
            metrics=metrics,
            label_anchor=label_anchor,
            world_points=world_points,
            label_lines=label_lines,
            scope=self._normalize_drawing_scope(payload.scope),
        )
        existing_index = next(
            (index for index, measurement in enumerate(view.measurements) if measurement.measurement_id == measurement_id),
            None,
        )
        if existing_index is None:
            view.measurements.append(next_measurement)
        else:
            view.measurements[existing_index] = next_measurement
        view.is_initialized = True
        return True

    @staticmethod
    def _delete_measurement(view: ViewRecord, measurement_id: str | None) -> bool:
        target_measurement_id = str(measurement_id or "").strip()
        if not target_measurement_id:
            return False

        existing_count = len(view.measurements)
        if not existing_count:
            return False

        view.measurements = [
            measurement for measurement in view.measurements if measurement.measurement_id != target_measurement_id
        ]
        if len(view.measurements) == existing_count:
            return False

        view.is_initialized = True
        return True

    @staticmethod
    def _clear_measurements(view: ViewRecord) -> bool:
        if not view.measurements:
            return False

        view.measurements = []
        view.is_initialized = True
        return True

    @staticmethod
    def _resolve_annotation_tool_type(payload: ViewOperationRequest) -> str | None:
        tool_type = str(payload.tool_type or payload.sub_op_type or "").strip().lower()
        return tool_type if tool_type in {"arrow"} else None

    def _resolve_annotation_image_points(
        self,
        view: ViewRecord,
        payload: ViewOperationRequest,
    ) -> tuple[MeasurementPoint, ...]:
        return tuple(
            self._resolve_normalized_point_to_image_point(view, point.x, point.y)
            for point in (payload.points or [])
        )

    @staticmethod
    def _is_empty_annotation(points: tuple[MeasurementPoint, ...]) -> bool:
        if len(points) < 2:
            return True
        start, end = points[:2]
        return abs(end.x - start.x) < 1e-3 and abs(end.y - start.y) < 1e-3

    @staticmethod
    def _normalize_annotation_size(value: str | None) -> str:
        size = str(value or "").strip().lower()
        return size if size in {"sm", "md", "lg"} else "md"

    @staticmethod
    def _normalize_annotation_color(value: str | None) -> str:
        color = str(value or "").strip()
        return color or "#ffd166"

    @staticmethod
    def _normalize_drawing_scope(value: str | None) -> DrawingScope:
        return "series" if str(value or "").strip().lower() == "series" else "image"

    @staticmethod
    def _with_operation_slice_index(
        slice_context: MeasurementSliceContext,
        slice_index: int | None,
    ) -> MeasurementSliceContext:
        if slice_index is None or slice_context.kind == "fusion":
            return slice_context
        return replace(slice_context, slice_index=max(0, int(slice_index)))

    def _handle_annotation(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        tool_type = self._resolve_annotation_tool_type(payload)
        if tool_type is None:
            raise HTTPException(status_code=400, detail="Unsupported annotation tool type")
        if not payload.points:
            raise HTTPException(status_code=400, detail="Annotation points are required")

        image_points = self._resolve_annotation_image_points(view, payload)
        if self._is_empty_annotation(image_points):
            return False

        _, _, slice_context = self._resolve_measurement_source_context(view)
        slice_context = self._with_operation_slice_index(slice_context, payload.slice_index)
        annotation_id = str(payload.annotation_id or payload.measurement_id or "").strip() or str(uuid4())
        next_annotation = AnnotationRecord(
            annotation_id=annotation_id,
            tool_type=tool_type,
            points=image_points,
            slice_context=slice_context,
            text=str(payload.text or ""),
            color=self._normalize_annotation_color(payload.color),
            size=self._normalize_annotation_size(payload.size),
            scope=self._normalize_drawing_scope(payload.scope),
        )
        existing_index = next(
            (index for index, annotation in enumerate(view.annotations) if annotation.annotation_id == annotation_id),
            None,
        )
        if existing_index is None:
            view.annotations.append(next_annotation)
        else:
            view.annotations[existing_index] = next_annotation
        view.is_initialized = True
        return True

    @staticmethod
    def _delete_annotation(view: ViewRecord, annotation_id: str | None) -> bool:
        target_annotation_id = str(annotation_id or "").strip()
        if not target_annotation_id or not view.annotations:
            return False

        existing_count = len(view.annotations)
        view.annotations = [
            annotation for annotation in view.annotations if annotation.annotation_id != target_annotation_id
        ]
        if len(view.annotations) == existing_count:
            return False

        view.is_initialized = True
        return True

    @staticmethod
    def _clear_annotations(view: ViewRecord) -> bool:
        if not view.annotations:
            return False

        view.annotations = []
        view.is_initialized = True
        return True

    @staticmethod
    def _on_current_fusion_grid(record, context: MeasurementSliceContext):
        old_x, old_y = record.slice_context.fusion_ct_padding_xy
        x, y = context.fusion_ct_padding_xy
        if (x, y) == (old_x, old_y):
            return record

        # Always project from the saved points. Successive resizes must not
        # accumulate a shift or change the coordinates used by another render.
        def shifted(point):
            return MeasurementPoint(point.x + (x - old_x), point.y + (y - old_y))

        points = tuple(shifted(point) for point in record.points)
        if isinstance(record, MeasurementRecord):
            return replace(record, points=points, label_anchor=shifted(record.label_anchor))
        return replace(record, points=points)

    def _build_visible_measurements(
        self, view: ViewRecord, series: SeriesRecord | None = None,
    ) -> tuple[MeasurementRecord, ...]:
        if not view.measurements:
            return ()

        current_slice = self._resolve_current_measurement_slice_index(view)
        visible: list[MeasurementRecord] = []
        for record in view.measurements:
            measurement = current_drawing(self, view, record, series)
            if measurement is None:
                continue
            if measurement.slice_context.kind == "fusion":
                frame = self._require_fusion_drawing_frame(view)
                if frame.matches(measurement.slice_context, measurement.scope):
                    projected = self._on_current_fusion_grid(measurement, frame.context)
                    visible.append(self._with_current_series_measurement_metrics(view, projected))
                continue
            if measurement.slice_context.kind == "stack":
                if not self._is_mpr_view_type(view.view_type) and (
                    measurement.scope == "series" or measurement.slice_context.slice_index == current_slice
                ):
                    visible.append(self._with_current_series_measurement_metrics(view, measurement))
                continue
            if self._is_mpr_view_type(view.view_type) and (
                measurement.scope == "series" or measurement.slice_context.slice_index == current_slice
            ):
                try:
                    projected = self._project_mpr_measurement_to_current_plane(view, measurement)
                except Exception as exc:
                    logger.debug("Failed to reproject MPR measurement error_type=%s", type(exc).__name__)
                    projected = measurement
                visible.append(self._with_current_series_measurement_metrics(view, projected))
        return tuple(visible)

    def _with_current_series_measurement_metrics(
        self,
        view: ViewRecord,
        measurement: MeasurementRecord,
    ) -> MeasurementRecord:
        if measurement.scope != "series" and measurement.slice_context.kind != "fusion":
            return measurement

        try:
            source_pixels, spacing_xy, current_context = self._resolve_measurement_source_context(view)
            if self._is_alignment_measurement(measurement.tool_type) and not self._has_alignment_physical_context(view, spacing_xy):
                metrics, label_lines = self._build_alignment_spacing_unavailable_metrics()
            else:
                metrics, label_lines = self._drawing_metrics(
                    view, measurement.tool_type,
                    measurement.points,
                    source_pixels,
                    spacing_xy,
                    freeform_mode=measurement.freeform_mode,
                    intensity_unit=self._resolve_measurement_intensity_unit(view),
                )
        except Exception as exc:
            logger.debug(
                "Failed to refresh series-scope measurement metrics for current slice error_type=%s",
                type(exc).__name__,
            )
            if measurement.slice_context.kind == "fusion":
                raise HTTPException(409, "Unable to confirm the fusion ROI on this image.") from exc
            return measurement

        return replace(
            measurement,
            metrics=metrics,
            label_lines=label_lines,
            slice_context=current_context if current_context.kind == "fusion" else MeasurementSliceContext(
                kind=measurement.slice_context.kind,
                slice_index=current_context.slice_index,
                sop_instance_uid=(
                    current_context.sop_instance_uid
                    if measurement.slice_context.kind == "stack"
                    else measurement.slice_context.sop_instance_uid
                ),
            ),
        )

    def _build_visible_annotations(
        self, view: ViewRecord, series: SeriesRecord | None = None,
    ) -> tuple[AnnotationRecord, ...]:
        if not view.annotations:
            return ()

        current_slice = self._resolve_current_measurement_slice_index(view)
        visible: list[AnnotationRecord] = []
        for record in view.annotations:
            annotation = current_drawing(self, view, record, series)
            if annotation is None:
                continue
            if annotation.slice_context.kind == "fusion":
                frame = self._require_fusion_drawing_frame(view)
                if frame.matches(annotation.slice_context, annotation.scope):
                    visible.append(self._on_current_fusion_grid(annotation, frame.context))
                continue
            if annotation.slice_context.kind == "stack":
                if not self._is_mpr_view_type(view.view_type) and (
                    annotation.scope == "series" or annotation.slice_context.slice_index == current_slice
                ):
                    visible.append(annotation)
                continue
            if self._is_mpr_view_type(view.view_type) and (
                annotation.scope == "series" or annotation.slice_context.slice_index == current_slice
            ):
                visible.append(annotation)
        return tuple(visible)

    @staticmethod
    def _serialize_measurements(
        measurements: tuple[Any, ...],
        *,
        image_transform: Any,
        canvas_width: int,
        canvas_height: int,
    ) -> list[MeasurementOverlayPayload]:
        if canvas_width <= 0 or canvas_height <= 0:
            return []

        matrix = image_transform.matrix
        width = max(float(canvas_width), 1.0)
        height = max(float(canvas_height), 1.0)

        def serialize_point(point: MeasurementPoint) -> dict[str, float]:
            projected = matrix @ np.asarray([point.x, point.y, 1.0], dtype=np.float64)
            return {
                "x": float(projected[0]) / width,
                "y": float(projected[1]) / height,
            }

        return [
            MeasurementOverlayPayload(
                measurementId=measurement.measurement_id,
                toolType=measurement.tool_type,
                points=[serialize_point(point) for point in measurement.points],
                **({"freeformMode":measurement.freeform_mode,
                    "pixelToViewport":(matrix[0,0]/width, matrix[1,0]/height, matrix[0,1]/width,
                                       matrix[1,1]/height, matrix[0,2]/width, matrix[1,2]/height),
                    "outlinePoints":[serialize_point(MeasurementPoint(*p)) for p in freeform_pixel_boundary(
                        tuple((v.x,v.y) for v in measurement.points),measurement.freeform_mode)]}
                   if measurement.tool_type == "freeform" else {}),
                labelLines=list(measurement.label_lines),
                scope=getattr(measurement, "scope", "image"),
                sliceIndex=getattr(getattr(measurement, "slice_context", None), "slice_index", None),
            )
            for measurement in measurements
        ]

    def _build_visible_presentation_measurements(
        self,
        series: SeriesRecord,
        instance: InstanceRecord,
    ) -> tuple[PresentationMeasurementRecord, ...]:
        if not instance.sop_instance_uid:
            return ()
        sop_uid = str(instance.sop_instance_uid)
        if sop_uid in getattr(series, "ambiguous_sop_instance_uids", ()):
            return ()

        presentation_states = current_presentation_states(series, sop_uid)
        return tuple(
            measurement
            for presentation_state in presentation_states
            for measurement in presentation_state.measurements
        )

    def _build_visible_presentation_annotations(
        self,
        series: SeriesRecord,
        instance: InstanceRecord,
    ) -> tuple[PresentationAnnotationRecord, ...]:
        if not instance.sop_instance_uid:
            return ()
        sop_uid = str(instance.sop_instance_uid)
        if sop_uid in getattr(series, "ambiguous_sop_instance_uids", ()):
            return ()

        presentation_states = current_presentation_states(series, sop_uid)
        return tuple(
            annotation
            for presentation_state in presentation_states
            for annotation in presentation_state.annotations
        )

    @staticmethod
    def _serialize_annotations(
        annotations: tuple[Any, ...],
        *,
        image_transform: Any,
        canvas_width: int,
        canvas_height: int,
    ) -> list[AnnotationOverlayPayload]:
        if canvas_width <= 0 or canvas_height <= 0:
            return []

        matrix = image_transform.matrix
        width = max(float(canvas_width), 1.0)
        height = max(float(canvas_height), 1.0)

        def serialize_point(point: MeasurementPoint) -> dict[str, float]:
            projected = matrix @ np.asarray([point.x, point.y, 1.0], dtype=np.float64)
            return {
                "x": float(projected[0]) / width,
                "y": float(projected[1]) / height,
            }

        return [
            AnnotationOverlayPayload(
                annotationId=annotation.annotation_id,
                toolType=annotation.tool_type,
                points=[serialize_point(point) for point in annotation.points],
                text=annotation.text,
                color=annotation.color,
                size=annotation.size,
                scope=getattr(annotation, "scope", "image"),
                sliceIndex=getattr(getattr(annotation, "slice_context", None), "slice_index", None),
            )
            for annotation in annotations
        ]

    def _resolve_current_measurement_slice_index(self, view: ViewRecord) -> int:
        if self._is_fusion_view_type(view.view_type):
            return self._require_fusion_drawing_frame(view).context.slice_index
        if not self._is_mpr_view_type(view.view_type):
            return int(view.current_index)
        target_viewport = self._resolve_mpr_viewport(view)
        if target_viewport == MPR_VIEWPORT_CORONAL:
            return int(view.mpr_coronal_index)
        if target_viewport == MPR_VIEWPORT_SAGITTAL:
            return int(view.mpr_sagittal_index)
        return int(view.mpr_axial_index)

    def _resolve_measurement_viewport_key(self, view: ViewRecord) -> str:
        if not self._is_mpr_view_type(view.view_type):
            return "single"
        return self._resolve_mpr_viewport(view)

    @staticmethod
    def _get_stack_spacing_xy(dataset: Dataset | None) -> tuple[float, float] | None:
        pixel_spacing = getattr(dataset, "PixelSpacing", None) if dataset is not None else None
        try:
            row, col = pixel_spacing
            row_spacing, col_spacing = float(row), float(col)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(value) and value > 0.0 for value in (row_spacing, col_spacing)):
            return None
        return (col_spacing, row_spacing)

    @staticmethod
    def _is_alignment_measurement(tool_type: str) -> bool:
        return tool_type in ALIGNMENT_MEASUREMENT_TOOL_TYPES

    def _has_alignment_physical_context(
        self,
        view: ViewRecord,
        spacing_xy: tuple[float, float] | None,
    ) -> bool:
        """Return whether a supported 2D CT view has authoritative pixel spacing."""

        return self._is_supported_alignment_view(view) and has_valid_physical_spacing(spacing_xy)

    @staticmethod
    def _is_supported_alignment_view(view: ViewRecord) -> bool:
        if view.view_type != "Stack":
            return False
        try:
            series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        except Exception:
            return False
        return str(series.modality or "").strip().upper() == "CT"

    @staticmethod
    def _build_alignment_spacing_unavailable_metrics() -> tuple[MeasurementMetrics, tuple[str, ...]]:
        """Keep the user-drawn reference line but never emit a numeric pseudo-result."""

        return (
            MeasurementMetrics(unit="px", area_unit="px2"),
            (ALIGNMENT_SPACING_UNAVAILABLE_LABEL,),
        )

    def _get_mpr_spacing_xy(
        self,
        series: SeriesRecord,
        viewport_key: str,
        plane_state: MprObliquePlaneState | None = None,
    ) -> tuple[float, float] | None:
        if plane_state is not None:
            transform = self._get_series_patient_transform(series)
            if transform is not None:
                return (
                    transform.spacing_for_direction(plane_state.col),
                    transform.spacing_for_direction(plane_state.row),
                )
        spacing_x, spacing_y, spacing_z = self._get_3d_spacing_xyz(series)
        if viewport_key == MPR_VIEWPORT_CORONAL:
            return (spacing_x, spacing_z)
        if viewport_key == MPR_VIEWPORT_SAGITTAL:
            return (spacing_y, spacing_z)
        return (spacing_x, spacing_y)

    def _get_mpr_display_aspect_xy(
        self,
        series: SeriesRecord,
        viewport_key: str,
        plane_state: MprObliquePlaneState | None = None,
    ) -> tuple[float, float]:
        spacing_xy = self._get_mpr_spacing_xy(series, viewport_key, plane_state)
        if spacing_xy is None:
            return (1.0, 1.0)
        return (
            max(abs(float(spacing_xy[0])), 1e-6),
            max(abs(float(spacing_xy[1])), 1e-6),
        )

    @staticmethod
    def _get_mpr_spacing_xy_from_pose(plane_pose: PlanePose) -> tuple[float, float]:
        return (
            max(abs(float(plane_pose.pixel_spacing_col_mm)), 1e-6),
            max(abs(float(plane_pose.pixel_spacing_row_mm)), 1e-6),
        )

    @staticmethod
    def _get_mpr_display_aspect_xy_from_pose(plane_pose: PlanePose) -> tuple[float, float]:
        return compat.ViewerService._get_mpr_spacing_xy_from_pose(plane_pose)

    @staticmethod
    def _get_display_aspect_xy_from_spacing(spacing_xy: tuple[float, float] | None) -> tuple[float, float]:
        if spacing_xy is None:
            return (1.0, 1.0)
        try:
            spacing_x = abs(float(spacing_xy[0]))
            spacing_y = abs(float(spacing_xy[1]))
        except (TypeError, ValueError, IndexError):
            return (1.0, 1.0)
        if not np.isfinite(spacing_x) or spacing_x <= 0.0:
            spacing_x = 1.0
        if not np.isfinite(spacing_y) or spacing_y <= 0.0:
            spacing_y = 1.0
        return (max(spacing_x, 1e-6), max(spacing_y, 1e-6))
