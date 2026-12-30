from __future__ import annotations

"""Volume caching and interactive operation handlers."""

from threading import RLock
from dataclasses import dataclass
from weakref import ref

from app.models.viewer import NumericMprCrosshairDragRecord
from app.services.viewer.shared import *  # noqa: F403
from app.services.displayed_frame import DisplayedFrameChanged
from app.services.dicom_compatibility import MISSING_SOP_VOLUME_REASON, get_series_volume_block_reason
from app.services.series_references import fusion_source_fingerprint, ordered_data_version
from app.services.view_reanchor import copy_region_definitions
from app.services.mpr_intensity import SegmentationIntensityMismatch
from app.services.pet_quantification import PET_UNIT_ORDER
from app.services.window_target import WindowSourceChanged, commit_window
from app.services.volume_calibration import SurfaceThresholdOutOfRange, calibrated_hu_ct, require_bed_removal
from isotome_core.pet_grid import plan_pet_grid
from app.services.mpr.planes import plane_image_point_to_world
from app.services.fusion_patient_interaction import (
    ManualRegistrationRejected,
    apply_patient_fusion_registration,
    expired_canvas_drag,
    registration_drag_key,
    rotate_around_registration_pivot,
    sampling_angle_sign,
)


@dataclass
class _NumericMprModelRotationDrag:
    view_ref: ref
    series_ref: ref
    owner_ref: ref
    source_identity: tuple
    interaction_id: str
    start_sampling_revision: int
    sampling_revision: int
    anchor: np.ndarray
    center: np.ndarray
    col: np.ndarray
    row: np.ndarray
    plane: PlanePose
    angle: float | None = None


class ViewerOperationsMixin:
    _series_content_key_lock = RLock()

    @staticmethod
    def _normalize_render_3d_mode(value: object) -> str:
        return "surface" if str(value or "").strip().lower() == "surface" else "volume"

    def _is_pet_view_series(self, view: ViewRecord) -> bool:
        try:
            series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        except Exception:
            return self._is_pet_view_type(view.view_type)
        return self._is_pet_series(series)

    def _resolve_representative_stack_index(self, series: SeriesRecord) -> int:
        instance_count = len(series.instances)
        if instance_count <= 1:
            return 0
        if str(getattr(series, "modality", None) or "").upper() == "MR":
            middle = instance_count // 2
            if series.instances[middle].sop_instance_uid:
                return middle
            candidates = (i for i, item in enumerate(series.instances) if item.sop_instance_uid)
            return min(candidates, key=lambda i: abs(i - middle), default=middle)

        cached_entry = self._series_representative_slice_cache.get(series.series_id)
        if cached_entry is not None and cached_entry[0] == instance_count:
            return max(0, min(int(cached_entry[1]), instance_count - 1))

        sample_indexes = build_representative_sample_indexes(instance_count)
        midpoint = (instance_count - 1) / 2.0
        best_index = int(round(midpoint))
        best_score = -1.0
        readable_indexes: list[int] = []

        for index in sample_indexes:
            instance = series.instances[index]
            if not instance.sop_instance_uid:
                continue
            readable_indexes.append(index)
            try:
                cached = compat.dicom_cache.get_registered(instance)
            except HTTPException as exc:
                if exc.status_code == 409:
                    raise
                readable_indexes.pop()
                continue

            score = score_representative_pixels(cached.source_pixels)
            if score > best_score or (abs(score - best_score) <= 1e-6 and abs(index - midpoint) < abs(best_index - midpoint)):
                best_score = score
                best_index = index

        if best_score <= 1e-6 and readable_indexes:
            best_index = min(readable_indexes, key=lambda index: abs(index - midpoint))

        best_index = max(0, min(best_index, instance_count - 1))
        self._series_representative_slice_cache[series.series_id] = (instance_count, best_index)
        logger.info(
            "representative stack slice resolved series_id=%s index=%s total=%s score=%.4f",
            series.series_id,
            best_index,
            instance_count,
            max(best_score, 0.0),
        )
        return best_index

    def _get_3d_spacing_xyz(self, series: SeriesRecord) -> tuple[float, float, float]:
        transform = self._get_series_patient_transform(series)
        if transform is not None:
            return transform.spacing_xyz()

        reference_instance, reference_cached = self._get_reference_instance_and_cache(series)
        dataset = reference_cached.dataset if reference_cached is not None else None
        pixel_spacing = getattr(dataset, "PixelSpacing", None) if dataset is not None else None
        slice_spacing = self._estimate_slice_spacing([], np.array([1.0, 0.0, 0.0], dtype=np.float64), dataset)
        if pixel_spacing is not None and len(pixel_spacing) >= 2:
            try:
                row_spacing = max(abs(float(pixel_spacing[0])), 1e-3)
                col_spacing = max(abs(float(pixel_spacing[1])), 1e-3)
                return (col_spacing, row_spacing, max(slice_spacing, 1e-3))
            except (TypeError, ValueError):
                pass
        return (1.0, 1.0, 1.0)

    @staticmethod
    def _require_current_volume(series: SeriesRecord) -> None:
        # A newly registered neighbour can disqualify an otherwise byte-identical
        # volume. Validate once per publication, separately from the pixel cache.
        registry = compat.series_registry
        revision = registry.registration_version(series.workspace_id)
        if revision is not None and series.volume_validation_revision is revision:
            return
        if series.instances and series.instances[0].registered_stamp is not None:
            current = registry.get(series.series_id, workspace_id=series.workspace_id)
            # Timeline and thumbnail requests rematerialize virtual phase records
            # from the same instances. A real rescan publishes new instances.
            if current is not series and not (
                series.is_virtual and current.is_virtual
                and current.source_series_id == series.source_series_id
                and current.four_d_phase_sort_value == series.four_d_phase_sort_value
                and len(current.instances) == len(series.instances)
                and all(a is b for a, b in zip(current.instances, series.instances))
            ):
                raise HTTPException(409, "Volume source was replaced; reopen the current series.")
        blocked_reason = get_series_volume_block_reason(series)
        if blocked_reason is not None:
            raise HTTPException(status_code=422, detail=blocked_reason)
        if revision is not registry.registration_version(series.workspace_id):
            raise HTTPException(409, "Volume registration changed; retry with the current series.")
        series.volume_validation_revision = revision

    def _get_series_volume(
        self,
        series: SeriesRecord,
        *,
        progress_callback: ViewRenderProgressCallback | None = None,
    ) -> np.ndarray:
        volume = self._load_series_volume(series, progress_callback=progress_callback)
        # Includes cache hits, waiting on other builders and scans during a build.
        self._require_current_volume(series)
        return volume

    def _load_series_volume(
        self,
        series: SeriesRecord,
        *,
        progress_callback: ViewRenderProgressCallback | None = None,
    ) -> np.ndarray:
        volume_cache_key = self._build_series_volume_cache_key(series)
        self._remember_series_volume_cache_key(series.series_id, volume_cache_key)
        cached_volume = self._get_cached_series_volume(volume_cache_key)
        if cached_volume is not None:
            self._emit_render_progress(
                progress_callback,
                "volume",
                progress_percent=70,
                loaded_count=len(series.instances),
                total_count=len(series.instances),
            )
            return cached_volume

        build_lock = self._get_series_volume_build_lock(volume_cache_key)
        if build_lock.locked():
            self._emit_render_progress(progress_callback, "waiting", progress_percent=8)

        with build_lock:
            cached_volume = self._get_cached_series_volume(volume_cache_key)
            if cached_volume is not None:
                self._emit_render_progress(
                    progress_callback,
                    "volume",
                    progress_percent=70,
                    loaded_count=len(series.instances),
                    total_count=len(series.instances),
                )
                return cached_volume

            started_at = perf_counter()
            volume = self._build_series_volume(series, progress_callback=progress_callback)
            stored_volume = self._store_series_volume(volume_cache_key, volume)
            self._emit_render_progress(
                progress_callback,
                "volume",
                progress_percent=70,
                loaded_count=len(series.instances),
                total_count=len(series.instances),
            )
            logger.info(
                "series volume built series_id=%s shape=%s bytes=%s elapsed_ms=%.1f",
                series.series_id,
                stored_volume.shape,
                int(stored_volume.nbytes),
                (perf_counter() - started_at) * 1000.0,
            )
            return stored_volume

    def _get_series_native_slice_volume(
        self,
        series: SeriesRecord,
        *,
        progress_callback: ViewRenderProgressCallback | None = None,
    ) -> np.ndarray:
        """Return the physically ordered native slice stack without 3D normalization."""

        content_key = self._build_series_volume_cache_key(series)
        native_cache_key = f"native-stack::{content_key}"
        self._remember_series_volume_cache_key(series.series_id, native_cache_key)
        cached_volume = self._get_cached_series_volume(native_cache_key)
        if cached_volume is not None:
            return cached_volume

        build_lock = self._get_series_volume_build_lock(native_cache_key)
        with build_lock:
            cached_volume = self._get_cached_series_volume(native_cache_key)
            if cached_volume is not None:
                return cached_volume

            slices: list[np.ndarray] = []
            if any(not instance.sop_instance_uid for instance in series.instances):
                raise HTTPException(status_code=422, detail=MISSING_SOP_VOLUME_REASON)
            readable_total = len(series.instances)
            for loaded_count, instance in enumerate(series.instances, start=1):
                cached = compat.dicom_cache.get_registered(instance)
                pixels = np.asarray(cached.source_pixels)
                if pixels.ndim != 2:
                    raise HTTPException(status_code=422, detail="Native PET stack requires single-frame scalar slices")
                if slices and pixels.shape != slices[0].shape:
                    raise HTTPException(status_code=422, detail="Native PET stack requires consistent slice dimensions")
                slices.append(cached.numeric_pixels() if cached.padding_mask is not None else pixels)
                self._emit_render_progress(
                    progress_callback,
                    "volume",
                    progress_percent=10 + int((loaded_count / max(readable_total, 1)) * 55),
                    loaded_count=loaded_count,
                    total_count=readable_total,
                )

            if not slices:
                raise HTTPException(status_code=400, detail="Series does not contain readable pixel data")
            return self._store_series_volume(native_cache_key, np.stack(slices, axis=0))

    @staticmethod
    def _build_series_volume_cache_key(series: SeriesRecord) -> str:
        with ViewerOperationsMixin._series_content_key_lock:
            cached_key = getattr(series, "volume_cache_key", None)
            if cached_key:
                return str(cached_key)

            content_keys: list[str] = []
            for instance in series.instances:
                try:
                    content_key = compat.dicom_cache.build_registered_content_key(instance)
                    if not instance.sop_instance_uid and instance.content_digest is not None:
                        # Preserve the gap and its bytes in the revision without creating
                        # a synthetic SOP reference or tying the revision to a path.
                        content_key = f"missing-sop::{instance.content_digest.hex()}"
                except OSError:
                    # Registry entries can outlive a moved file long enough for a
                    # deterministic cache lookup; the actual decoder still reports
                    # the missing file when rendering is attempted.
                    content_key = f"{instance.sop_instance_uid}::{instance.path.resolve()}"
                content_keys.append(content_key)
            volume_cache_key = ordered_data_version(content_keys)
            try:
                series.volume_cache_key = volume_cache_key
            except Exception:
                pass
            return volume_cache_key

    def _build_series_volume(
        self,
        series: SeriesRecord,
        *,
        progress_callback: ViewRenderProgressCallback | None = None,
    ) -> np.ndarray:
        self._require_current_volume(series)
        slice_entries: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = []
        pet = self._is_pet_series(series)
        readable_total = len(series.instances)
        loaded_count = 0
        last_progress_percent = -1

        for instance in series.instances:
            cached = compat.dicom_cache.get_registered(instance)
            dataset = cached.dataset
            orientation = self._get_dataset_orientation(dataset)
            position = self._get_dataset_position(dataset)
            pixels = cached.source_pixels
            if hasattr(dataset, "PixelPaddingValue"):
                pixels = cached.numeric_pixels()
            slice_entries.append((pixels, orientation, position))
            loaded_count += 1

            if readable_total:
                progress_percent = 10 + int((loaded_count / readable_total) * 55)
                if progress_percent != last_progress_percent:
                    self._emit_render_progress(
                        progress_callback,
                        "volume",
                        progress_percent=progress_percent,
                        loaded_count=loaded_count,
                        total_count=readable_total,
                    )
                    last_progress_percent = progress_percent

        if not slice_entries:
            raise HTTPException(status_code=400, detail="Series does not contain readable pixel data")

        first_shape = slice_entries[0][0].shape
        if any(item[0].shape != first_shape for item in slice_entries):
            raise HTTPException(status_code=400, detail="MPR requires a series with consistent slice dimensions")

        self._emit_render_progress(
            progress_callback,
            "normalize",
            progress_percent=66,
            loaded_count=loaded_count,
            total_count=readable_total,
        )
        if pet:
            try:
                plan = plan_pet_grid(slice_entries[0][1], [entry[2] for entry in slice_entries])
            except ValueError as exc:
                raise HTTPException(422, "PET source geometry changed or cannot be resampled.") from exc
            return build_standardized_volume(slice_entries, logger=self._logger, pet_grid=plan)
        return self._build_standardized_volume(slice_entries)

    def _get_series_volume_build_lock(self, series_id: str) -> Any:
        return self._series_volume_cache.get_build_lock(series_id)

    def _get_cached_series_volume(self, series_id: str) -> np.ndarray | None:
        return self._series_volume_cache.get(series_id)

    def _store_series_volume(self, series_id: str, volume: np.ndarray) -> np.ndarray:
        return self._series_volume_cache.store(series_id, volume)

    def _remember_series_volume_cache_key(self, series_id: str, volume_cache_key: str) -> None:
        with self._cache_index_lock:
            self._volume_cache_keys_by_series_id.setdefault(series_id, set()).add(volume_cache_key)
            self._series_ids_by_volume_cache_key.setdefault(volume_cache_key, set()).add(series_id)

    def _handle_series_volume_cache_evict(self, volume_cache_key: str, volume: np.ndarray) -> None:
        with self._cache_index_lock:
            series_ids = self._series_ids_by_volume_cache_key.pop(volume_cache_key, set())
            for series_id in series_ids:
                series_keys = self._volume_cache_keys_by_series_id.get(series_id)
                if series_keys is not None:
                    series_keys.discard(volume_cache_key)
                    if not series_keys:
                        self._volume_cache_keys_by_series_id.pop(series_id, None)
            content_key = (
                volume_cache_key.removeprefix("native-stack::")
                if volume_cache_key.startswith("native-stack::")
                else volume_cache_key
            )
            self._pet_quantification_context_cache.pop(content_key, None)
            for key in tuple(self._pet_auto_windows):
                if key[0] == content_key:
                    self._pet_auto_windows.pop(key)
            stale_pet_keys = [
                cache_key
                for cache_key in self._pet_display_volume_cache
                if cache_key and cache_key[0] == content_key
            ]
            for cache_key in stale_pet_keys:
                evicted_pet_volume = self._pet_display_volume_cache.pop(cache_key)
                self._pet_display_volume_cache_bytes = max(
                    0,
                    self._pet_display_volume_cache_bytes - int(evicted_pet_volume.volume.nbytes),
                )
        self._series_volume_geometry_cache.pop(content_key, None)
        self._series_patient_transform_cache.pop(content_key, None)
        for series_id in series_ids:
            self._series_representative_slice_cache.pop(series_id, None)
        self._volume_render_preprocess_cache.clear()
        logger.debug(
            "volume cache evict series_count=%s bytes=%s",
            len(series_ids),
            int(volume.nbytes),
        )

    def get_volume_cache_stats(self) -> dict[str, int]:
        return self._series_volume_cache.stats()

    @staticmethod
    def _get_dataset_orientation(dataset) -> np.ndarray | None:
        return get_dataset_orientation(dataset)

    @staticmethod
    def _get_dataset_position(dataset) -> np.ndarray | None:
        return get_dataset_position(dataset)

    @staticmethod
    def _normalize_vector(vector: np.ndarray) -> np.ndarray | None:
        return normalize_vector(vector)

    def _build_standardized_volume(
        self,
        slice_entries: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]],
    ) -> np.ndarray:
        return build_standardized_volume(slice_entries, logger=self._logger)

    @staticmethod
    def _is_authoritative_drag_end(payload: ViewOperationRequest) -> bool:
        return (
            payload.action_type == DRAG_ACTION_END
            and payload.interaction_id is not None
            and payload.canvas_width is not None
            and payload.canvas_height is not None
        )

    def _handle_drag_pan(self, view: ViewRecord, payload: ViewOperationRequest) -> None:
        if payload.action_type == DRAG_ACTION_START:
            view.drag_origin_offset_x = view.offset_x
            view.drag_origin_offset_y = view.offset_y
            return

        should_apply_delta = payload.action_type == DRAG_ACTION_MOVE or self._is_authoritative_drag_end(payload)
        if should_apply_delta:
            base_offset_x = view.drag_origin_offset_x if view.drag_origin_offset_x is not None else view.offset_x
            base_offset_y = view.drag_origin_offset_y if view.drag_origin_offset_y is not None else view.offset_y
            delta_x = float(payload.x or 0.0)
            delta_y = float(payload.y or 0.0)
            if payload.canvas_width is not None and float(payload.canvas_width) > 0 and view.width:
                delta_x *= float(view.width) / float(payload.canvas_width)
            if payload.canvas_height is not None and float(payload.canvas_height) > 0 and view.height:
                delta_y *= float(view.height) / float(payload.canvas_height)
            view.offset_x = float(base_offset_x) + delta_x
            view.offset_y = float(base_offset_y) + delta_y
            view.is_initialized = True
            if payload.action_type == DRAG_ACTION_MOVE:
                return

        if payload.action_type == DRAG_ACTION_END:
            view.drag_origin_offset_x = None
            view.drag_origin_offset_y = None

    def _handle_mpr_model_rotate_3d(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        if not self._is_mpr_view_type(view.view_type) or view.view_group is None:
            return False
        if payload.action_type not in {DRAG_ACTION_START, DRAG_ACTION_MOVE, DRAG_ACTION_END}:
            return False
        if payload.coordinate_space == "patient-lps" or (
            getattr(view.view_group, "_numeric_model_rotation_drag", None) is not None
            and payload.action_type != DRAG_ACTION_START
        ):
            return self._handle_numeric_mpr_model_rotation(view, payload)
        # A new legacy gesture replaces any numeric gesture, but its coordinate
        # interpretation (also used by volume rotation) remains unchanged.
        if payload.action_type == DRAG_ACTION_START:
            view.view_group._numeric_model_rotation_drag = None
        if payload.x is None or payload.y is None or not view.width or not view.height:
            if payload.action_type == DRAG_ACTION_END:
                was_dragging = view.drag_origin_arcball_x is not None
                view.drag_origin_arcball_x = None
                view.drag_origin_arcball_y = None
                return was_dragging
            return False

        group = view.view_group
        series = compat.series_registry.get(view.series_id)
        volume_shape = self._get_series_volume(series).shape
        pose_context = self._build_mpr_pose_context(view, volume_shape, series=series)
        active_viewport = self._resolve_mpr_viewport(view)
        active_plane = pose_context.poses[active_viewport]
        plane_shape = active_plane.output_shape
        pixel_aspect_x, pixel_aspect_y = self._get_mpr_display_aspect_xy_from_pose(active_plane)
        image_transform = compat.viewport_transformer.build_image_to_canvas_transform(
            image_width=int(plane_shape[1]),
            image_height=int(plane_shape[0]),
            canvas_width=int(view.width or 0),
            canvas_height=int(view.height or 0),
            view=view,
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
        )
        pointer_angle_rad = self._resolve_mpr_rotation_pointer_angle(
            view,
            active_plane,
            image_transform,
            float(payload.x),
            float(payload.y),
        )
        group.active_viewport = active_viewport

        if payload.action_type == DRAG_ACTION_START:
            view.drag_origin_arcball_x = pointer_angle_rad
            view.drag_origin_arcball_y = None
            if group.mpr_model_rotation_pivot_world is None:
                self._set_mpr_model_rotation_pivot_world(group, active_plane.cursor_center_world)
            return False

        previous_angle_rad = view.drag_origin_arcball_x
        if payload.action_type == DRAG_ACTION_END:
            view.drag_origin_arcball_x = None
            view.drag_origin_arcball_y = None
        elif pointer_angle_rad is not None:
            view.drag_origin_arcball_x = pointer_angle_rad

        if previous_angle_rad is None:
            if pointer_angle_rad is not None and payload.action_type != DRAG_ACTION_END:
                view.drag_origin_arcball_x = pointer_angle_rad
            return False
        if pointer_angle_rad is None:
            return payload.action_type == DRAG_ACTION_END

        delta_angle_rad = self._normalize_screen_full_turn_delta(
            float(pointer_angle_rad) - float(previous_angle_rad)
        )
        if abs(delta_angle_rad) < 1e-6:
            return payload.action_type == DRAG_ACTION_END

        self._apply_mpr_model_rotation_delta(
            view.view_group,
            active_plane,
            screen_angle_delta_rad=delta_angle_rad,
        )
        view.is_initialized = True
        return True

    def _handle_numeric_mpr_model_rotation(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        group = view.view_group
        drag = getattr(group, "_numeric_model_rotation_drag", None)
        owns_drag = (drag is not None and drag.view_ref() is view
                     and drag.interaction_id == payload.interaction_id)
        try:
            if payload.action_type != DRAG_ACTION_START and not owns_drag:
                raise HTTPException(409, "Rotation belongs to another interaction")
            series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
            owner = compat.series_registry.get(series.source_series_id, workspace_id=view.workspace_id) if series.is_virtual else series
            identity = (view.workspace_id, series.series_id, series.source_series_id,
                        series.four_d_phase_sort_value, self._build_series_volume_cache_key(series))
            sampling_revision = group.mpr_sampling_revision
            if payload.action_type == DRAG_ACTION_START:
                valid = payload.expected_mpr_sampling_revision == sampling_revision
            else:
                valid = (payload.expected_mpr_sampling_revision == drag.start_sampling_revision
                         and sampling_revision == drag.sampling_revision
                         and view.drag_origin_arcball_y is not None
                         and drag.series_ref() is series and drag.owner_ref() is owner
                         and drag.source_identity == identity)
            if not valid:
                raise HTTPException(409, "Rotation uses stale sampling geometry")
            if (payload.coordinate_space != "patient-lps" or not payload.interaction_id
                    or payload.patient_anchor is None or payload.patient_point is None
                    or not np.all(np.isfinite([payload.patient_anchor, payload.patient_point]))):
                raise HTTPException(422, "Finite patient rotation points and an interaction id are required")
            anchor = np.asarray(payload.patient_anchor, dtype=np.float64)
            if payload.action_type == DRAG_ACTION_START:
                shape = self._get_series_volume(series).shape
                context = self._build_mpr_pose_context(view, shape, series=series)
                plane = context.poses[self._resolve_mpr_viewport(view)]
                rotation, pivot = self._resolve_mpr_measurement_model_transform(view, fallback_pivot_world=plane.cursor_center_world)
                center_world = context.cursor.center_world
                # Numeric frames undo model rotation. Freeze that same inverse
                # for the physical center and basis, not the backend canvas.
                drag = _NumericMprModelRotationDrag(
                    ref(view), ref(series), ref(owner), identity, payload.interaction_id,
                    sampling_revision, sampling_revision, anchor,
                    pivot + rotation.T @ (center_world - pivot),
                    rotation.T @ plane.col_world, rotation.T @ plane.row_world, plane,
                )
                group._numeric_model_rotation_drag = drag
                view.drag_origin_arcball_y = 0.0  # Cleared by existing reset paths.
            elif not np.array_equal(anchor, drag.anchor):
                raise HTTPException(409, "Rotation anchor changed during the interaction")

            def pointer_angle(point):
                delta = np.asarray(point, dtype=np.float64) - drag.center
                x, y = float(np.dot(delta, drag.col)), float(np.dot(delta, drag.row))
                return None if np.hypot(x, y) <= 1e-6 else float(np.arctan2(y, x))

            angle = pointer_angle(payload.patient_point)
            if payload.action_type == DRAG_ACTION_START:
                drag.angle = pointer_angle(anchor)
                view.drag_origin_arcball_x = drag.angle
                return False
            previous = drag.angle
            if angle is not None:
                drag.angle = angle
                view.drag_origin_arcball_x = angle
            delta = self._normalize_screen_full_turn_delta(angle - previous) if angle is not None and previous is not None else 0.0
            changed = abs(delta) >= 1e-6
            if changed:
                self._apply_mpr_model_rotation_delta(group, drag.plane, screen_angle_delta_rad=delta)
                view.is_initialized = True
            renders = changed or payload.action_type == DRAG_ACTION_END
            if renders:
                # Dispatch advances sampling once for each rendered rotation.
                # No-op moves do not advance it; unrelated sampling edits cannot
                # borrow this gesture's allowance.
                drag.sampling_revision = sampling_revision + 1
            return renders
        finally:
            if owns_drag and payload.action_type == DRAG_ACTION_END:
                group._numeric_model_rotation_drag = None
                view.drag_origin_arcball_x = None
                view.drag_origin_arcball_y = None

    def _apply_mpr_model_rotation_delta(
        self,
        group: ViewGroupRecord,
        active_plane: PlanePose,
        *,
        screen_angle_delta_rad: float,
    ) -> None:
        rotation_axis_world = mpr_geometry.normalize_oblique_vector(
            np.asarray(active_plane.normal_world, dtype=np.float64),
            fallback=(1.0, 0.0, 0.0),
        )
        delta_rotation = axis_angle_rotation_matrix(rotation_axis_world, float(screen_angle_delta_rad))
        self._set_mpr_model_rotation_matrix(
            group,
            delta_rotation @ self._get_mpr_model_rotation_matrix(group),
            pivot_world=active_plane.cursor_center_world,
        )

    @staticmethod
    def _resolve_rotate_3d_canvas_point(
        view: ViewRecord,
        payload: ViewOperationRequest,
    ) -> tuple[float, float, float, float] | None:
        canvas_values = (
            payload.canvas_x,
            payload.canvas_y,
            payload.canvas_width,
            payload.canvas_height,
        )
        if all(value is not None and np.isfinite(float(value)) for value in canvas_values):
            canvas_x = float(payload.canvas_x)
            canvas_y = float(payload.canvas_y)
            canvas_width = float(payload.canvas_width)
            canvas_height = float(payload.canvas_height)
            if canvas_width > 0.0 and canvas_height > 0.0:
                return canvas_x, canvas_y, canvas_width, canvas_height

        if payload.x is None or payload.y is None or not view.width or not view.height:
            return None
        if not np.isfinite(float(payload.x)) or not np.isfinite(float(payload.y)):
            return None

        canvas_width = float(view.width)
        canvas_height = float(view.height)
        return (
            float(payload.x) * canvas_width,
            float(payload.y) * canvas_height,
            canvas_width,
            canvas_height,
        )

    def _handle_drag_rotate_3d(self, view: ViewRecord, payload: ViewOperationRequest) -> None:
        if payload.action_type not in {DRAG_ACTION_START, DRAG_ACTION_MOVE, DRAG_ACTION_END}:
            return

        if payload.action_type == DRAG_ACTION_START:
            point = self._resolve_rotate_3d_canvas_point(view, payload)
            if point is None:
                return
            canvas_x, canvas_y, canvas_width, canvas_height = point
            control_point = resolve_direct_model_trackball_control_point(
                canvas_x=canvas_x,
                canvas_y=canvas_y,
                canvas_width=canvas_width,
                canvas_height=canvas_height,
            )
            view.drag_origin_arcball_x = control_point[0]
            view.drag_origin_arcball_y = control_point[1]
            view.drag_origin_arcball_z = control_point[2]
            view.drag_origin_rotation_quaternion = tuple(float(value) for value in view.rotation_quaternion)
            return

        point = self._resolve_rotate_3d_canvas_point(view, payload)
        if point is None:
            if payload.action_type == DRAG_ACTION_END:
                view.drag_origin_arcball_x = None
                view.drag_origin_arcball_y = None
                view.drag_origin_arcball_z = None
                view.drag_origin_rotation_quaternion = None
            return

        current_x, current_y, canvas_width, canvas_height = point
        current_control_point = resolve_direct_model_trackball_control_point(
            canvas_x=current_x,
            canvas_y=current_y,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
        )
        origin_x = view.drag_origin_arcball_x
        origin_y = view.drag_origin_arcball_y
        origin_z = view.drag_origin_arcball_z
        origin_quaternion = view.drag_origin_rotation_quaternion
        if origin_x is None or origin_y is None or origin_z is None or origin_quaternion is None:
            if payload.action_type == DRAG_ACTION_MOVE:
                view.drag_origin_arcball_x = current_control_point[0]
                view.drag_origin_arcball_y = current_control_point[1]
                view.drag_origin_arcball_z = current_control_point[2]
                view.drag_origin_rotation_quaternion = tuple(float(value) for value in view.rotation_quaternion)
            return

        origin_control_point = (float(origin_x), float(origin_y), float(origin_z))
        control_delta = np.asarray(current_control_point, dtype=np.float64) - np.asarray(origin_control_point, dtype=np.float64)
        if float(np.linalg.norm(control_delta)) >= 1e-6:
            view.rotation_quaternion = compat.apply_direct_model_trackball_control_points_to_quaternion(
                tuple(float(value) for value in origin_quaternion),
                origin_control_point=origin_control_point,
                current_control_point=current_control_point,
            )
            view.is_initialized = True
        else:
            # Each point is absolute relative to the press pose. Returning to
            # it must undo any intervening move, even if only the end arrived.
            view.rotation_quaternion = origin_quaternion

        if payload.action_type == DRAG_ACTION_END:
            view.drag_origin_arcball_x = None
            view.drag_origin_arcball_y = None
            view.drag_origin_arcball_z = None
            view.drag_origin_rotation_quaternion = None
            return

    def _handle_anatomical_orientation(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        if not self._is_3d_view_type(view.view_type):
            return False
        sub_op_type = str(payload.sub_op_type or "").strip()
        if not sub_op_type.lower().startswith("orientation:"):
            return False
        quaternion = anatomical_orientation_quaternion(sub_op_type.split(":", 1)[1])
        if quaternion is None:
            return False
        view.rotation_quaternion = quaternion
        self._reset_drag_state(view)
        view.is_initialized = True
        return True

    def _handle_volume_config(self, view: ViewRecord, payload: ViewOperationRequest) -> None:
        if not self._is_3d_view_type(view.view_type):
            return
        view.volume_render_config = normalize_volume_render_config(payload.volume_config, view.volume_preset)
        view.volume_preset = str(view.volume_render_config.get("preset", view.volume_preset or "bone"))
        view.volume_render_config_source = "manual"
        view.volume_render_config_token = None
        view.is_initialized = True

    def _handle_volume_preset(self, view: ViewRecord, payload: ViewOperationRequest) -> None:
        if not self._is_3d_view_type(view.view_type):
            return
        if self._is_pet_view_series(view):
            return

        view.volume_preset = normalize_volume_preset_name(payload.sub_op_type or "bone")
        view.volume_render_config = create_default_volume_render_config(view.volume_preset)
        view.volume_render_config_source = "preset"
        view.volume_render_config_token = None
        view.is_initialized = True

    def _handle_render_3d_mode(self, view: ViewRecord, payload: ViewOperationRequest) -> None:
        if not self._is_3d_view_type(view.view_type):
            return
        requested_mode = self._normalize_render_3d_mode(payload.render_3d_mode or payload.sub_op_type)
        view.render_3d_mode = "volume" if self._is_pet_view_series(view) else requested_mode
        if view.surface_render_config is None:
            view.surface_render_config = create_default_surface_render_config("bone")
            view.surface_render_config_source = "preset"
            view.surface_render_config_token = None
        view.is_initialized = True

    def check_surface_threshold(self, view: ViewRecord, payload: ViewOperationRequest) -> None:
        config = payload.surface_config
        if (
            config is None or "iso_value" not in config.model_fields_set
            or (payload.sub_op_type or "").strip().startswith("surfacePreset")
        ):
            return
        series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        threshold = config.iso_value
        if self._is_pet_series(series) or (calibrated_hu_ct(series) and -2000.0 <= threshold <= 4000.0):
            return
        token = self._build_series_volume_cache_key(series)
        bounds = view.surface_source_range
        if bounds is None or bounds[0] != token:
            volume = self._get_series_volume(series)
            bounds = token, float(np.nanmin(volume)), float(np.nanmax(volume))
            view.surface_source_range = bounds
        if not (np.isfinite(bounds[1]) and np.isfinite(bounds[2]) and bounds[1] <= threshold <= bounds[2]):
            raise SurfaceThresholdOutOfRange()

    def _handle_surface_config(self, view: ViewRecord, payload: ViewOperationRequest) -> None:
        if not self._is_3d_view_type(view.view_type):
            return
        if self._is_pet_view_series(view):
            view.render_3d_mode = "volume"
            view.surface_render_config = None
            view.is_initialized = True
            return
        sub_op_type = str(payload.sub_op_type or "").strip()
        is_preset_operation = sub_op_type.startswith("surfacePreset")
        if is_preset_operation:
            preset_value = sub_op_type
            if ":" not in preset_value and payload.surface_config is not None:
                preset_value = str(payload.surface_config.preset or preset_value)
            preset = normalize_surface_preset_name(preset_value)
            view.surface_render_config = create_default_surface_render_config(preset)
            view.surface_render_config_source = "preset"
            view.surface_render_config_token = None
        else:
            self.check_surface_threshold(view, payload)
            changes = (
                payload.surface_config.model_dump(by_alias=True, exclude_unset=True)
                if payload.surface_config is not None else {}
            )
            base = view.surface_render_config or {}
            if "isoValue" not in changes and (not base or view.surface_render_config_source == "preset"):
                # Presets are normally resolved on a private rendering snapshot.
                # Preserve its source threshold on colour or smoothing edits.
                series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
                base = self._resolve_surface_render_config_for_render(
                    view, series=series, volume=self._get_series_volume(series),
                    volume_token=self._build_series_volume_cache_key(series),
                )
            view.surface_render_config = normalize_surface_render_config(
                {**base, **changes}, "bone", source_units=True,
            )
            view.surface_render_config_source = "manual"
            view.surface_render_config_token = None
        view.render_3d_mode = "surface"
        view.is_initialized = True

    @staticmethod
    def checked_bed_removal(view: ViewRecord, payload: ViewOperationRequest) -> bool | None:
        next_remove_bed: bool | None = payload.remove_bed
        if payload.volume_render_options is not None:
            next_remove_bed = bool(payload.volume_render_options.remove_bed)
        if next_remove_bed:
            require_bed_removal(compat.series_registry.get(view.series_id, workspace_id=view.workspace_id))
        return next_remove_bed

    def _handle_volume_render_options(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        if not self._is_3d_view_type(view.view_type):
            return False
        next_remove_bed = self.checked_bed_removal(view, payload)
        if next_remove_bed is None:
            return False
        view.volume_remove_bed = next_remove_bed
        view.is_initialized = True
        return True

    def checked_volume_camera(self, view: ViewRecord, payload: ViewOperationRequest) -> tuple[float, ...]:
        camera = view.volume_camera
        if camera is None:
            raise DisplayedFrameChanged()
        if payload.volume_clip_token is not None and (
            self._volume_clip_token(view, *camera) != payload.volume_clip_token
            or compat.view_registry.get(view.view_id, workspace_id=view.workspace_id) is not view
        ):
            raise DisplayedFrameChanged()
        series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        if self._build_remote_frame_identity(view, series)[0] != camera[0]:
            raise DisplayedFrameChanged()
        return camera[1]

    def _handle_volume_clip(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        if not self._is_3d_view_type(view.view_type):
            return False
        sub_op = str(payload.sub_op_type or "").strip().lower()
        if sub_op == "reset":
            view.clear_volume_clip()
            view.is_initialized = True
            return True
        if sub_op not in {"inside", "outside"}:
            return False
        points = tuple(
            (max(0.0, min(1.0, float(point.x))), max(0.0, min(1.0, float(point.y))))
            for point in (payload.points or [])
        )
        if len(points) < 3:
            return False
        # A stale or unfinished render does not locate this stroke. Keep the
        # previous selection intact until a full frame is ready for this view.
        with compat.series_registry.publication_guard(), compat.view_registry.publication_guard():
            projection = self.checked_volume_camera(view, payload)
            view.volume_clip_mode = sub_op
            view.volume_clip_points = points
            view.volume_clip_rotation_quaternion = tuple(float(value) for value in view.rotation_quaternion)
            view.transform.volume_clip_projection = projection
            view.is_initialized = True
        return True

    @staticmethod
    def _build_volume_render_options_response(view: ViewRecord, *, supports_remove_bed: bool) -> dict[str, object]:
        clip: dict[str, object] | None = None
        if view.volume_clip_mode in {"inside", "outside"} and len(view.volume_clip_points) >= 3:
            clip = {
                "mode": view.volume_clip_mode,
                "points": [
                    {"x": float(point[0]), "y": float(point[1])}
                    for point in view.volume_clip_points
                ],
            }
        return {
            "removeBed": bool(view.volume_remove_bed),
            "supportsRemoveBed": supports_remove_bed,
            "clip": clip,
        }

    def _handle_drag_zoom(self, view: ViewRecord, payload: ViewOperationRequest) -> None:
        if payload.action_type == DRAG_ACTION_START:
            view.drag_origin_zoom = view.zoom
            view.drag_origin_offset_x = view.offset_x
            view.drag_origin_offset_y = view.offset_y
            return

        should_apply_delta = payload.action_type == DRAG_ACTION_MOVE or self._is_authoritative_drag_end(payload)
        if should_apply_delta:
            base_zoom = view.drag_origin_zoom if view.drag_origin_zoom is not None else view.zoom
            delta_y = float(payload.y or 0.0)
            if payload.canvas_height is not None and float(payload.canvas_height) > 0:
                normalized_delta_y = delta_y / float(payload.canvas_height)
                zoom_factor = float(np.exp(-normalized_delta_y * ZOOM_DRAG_LOG_SENSITIVITY))
            else:
                zoom_sensitivity = ZOOM_DRAG_SENSITIVITY_3D if self._is_3d_view_type(view.view_type) else ZOOM_DRAG_SENSITIVITY
                zoom_factor = max(ZOOM_DRAG_FACTOR_MIN, 1.0 - delta_y * zoom_sensitivity)
            next_zoom = compat.viewport_transformer.clamp_zoom(float(base_zoom) * zoom_factor)
            if self._is_3d_view_type(view.view_type):
                next_zoom = self._clamp_3d_zoom(next_zoom)
            view.zoom = next_zoom
            self._apply_zoom_anchor_offset(view, payload, float(base_zoom), float(next_zoom))
            view.is_initialized = True
            if payload.action_type == DRAG_ACTION_MOVE:
                return

        if payload.action_type == DRAG_ACTION_END:
            view.drag_origin_zoom = None
            view.drag_origin_offset_x = None
            view.drag_origin_offset_y = None

    @staticmethod
    def _apply_zoom_anchor_offset(
        view: ViewRecord,
        payload: ViewOperationRequest,
        base_zoom: float,
        next_zoom: float,
    ) -> None:
        if (
            payload.anchor_x is None
            or payload.anchor_y is None
            or payload.canvas_width is None
            or payload.canvas_height is None
            or float(payload.canvas_width) <= 0
            or float(payload.canvas_height) <= 0
            or not view.width
            or not view.height
            or abs(float(base_zoom)) <= 1e-9
        ):
            return

        anchor_canvas_x = float(payload.anchor_x) * float(view.width) / float(payload.canvas_width)
        anchor_canvas_y = float(payload.anchor_y) * float(view.height) / float(payload.canvas_height)
        # Bitmap anchors use sample-center coordinates. The 3D camera
        # continues to use the outer edges of its logical viewport.
        bias = 0.0 if compat.ViewerService._is_3d_view_type(view.view_type) else 0.5
        anchor_from_center_x = anchor_canvas_x + bias - view.width * 0.5
        anchor_from_center_y = anchor_canvas_y + bias - view.height * 0.5
        base_offset_x = view.drag_origin_offset_x if view.drag_origin_offset_x is not None else view.offset_x
        base_offset_y = view.drag_origin_offset_y if view.drag_origin_offset_y is not None else view.offset_y
        zoom_ratio = float(next_zoom) / float(base_zoom)
        view.offset_x = zoom_ratio * float(base_offset_x) + (1.0 - zoom_ratio) * anchor_from_center_x
        view.offset_y = zoom_ratio * float(base_offset_y) + (1.0 - zoom_ratio) * anchor_from_center_y

    def _handle_drag_window(
        self, view: ViewRecord, payload: ViewOperationRequest, *, modality: str | None = None
    ) -> None:
        if payload.action_type == DRAG_ACTION_START:
            view.drag_origin_window_width = view.window_width
            view.drag_origin_window_center = view.window_center
            view.drag.drag_origin_prefer_voi_lut = view.prefer_voi_lut
            view.drag_origin_volume_render_config = None
            return

        should_apply_delta = payload.action_type == DRAG_ACTION_MOVE or self._is_authoritative_drag_end(payload)
        if should_apply_delta:
            base_ww = view.drag_origin_window_width if view.drag_origin_window_width is not None else view.window_width
            base_wl = view.drag_origin_window_center if view.drag_origin_window_center is not None else view.window_center
            base_ww = float(base_ww or 0.0)
            base_wl = float(base_wl or 0.0)
            delta_x = float(payload.x or 0.0)
            delta_y = float(payload.y or 0.0)
            is_mr = str(modality or "").upper() == "MR"
            minimum = 0.001 if is_mr else float(WINDOW_WIDTH_MIN)
            if 0 < base_ww < minimum:
                sensitivity = base_ww / WINDOW_DRAG_REFERENCE_WIDTH
            elif is_mr:
                sensitivity = max(0.0000025, min(2.0, base_ww / 400.0))
            else:
                sensitivity = self._resolve_window_drag_sensitivity(base_ww)

            window = view.scalar_window
            source_width = window.source_window[0] if window.source_window else None
            for width in (source_width, window.explicit_width, base_ww):
                if width is not None and 0 < width < minimum:
                    minimum = width
            view.window_width = max(minimum, base_ww + delta_x * sensitivity)
            view.window_center = base_wl - delta_y * sensitivity
            # A release may carry the whole gesture, including a return to the
            # origin. Restore its actual LUT choice, never infer it from WW/WL.
            if view.window_width != base_ww or view.window_center != base_wl:
                view.prefer_voi_lut = False
            elif view.drag.drag_origin_prefer_voi_lut is not None:
                view.prefer_voi_lut = view.drag.drag_origin_prefer_voi_lut
            view.is_initialized = True
            if payload.action_type == DRAG_ACTION_MOVE:
                return

        if payload.action_type == DRAG_ACTION_END:
            view.drag_origin_window_width = None
            view.drag_origin_window_center = None
            view.drag_origin_volume_render_config = None

    @staticmethod
    def _handle_pseudocolor(view: ViewRecord, payload: ViewOperationRequest) -> bool:
        next_preset = normalize_pseudocolor_preset(payload.pseudocolor_preset)
        if view.pseudocolor_preset == next_preset:
            return False
        view.pseudocolor_preset = next_preset
        return True

    def _get_mpr_group_views(self, view: ViewRecord) -> list[ViewRecord]:
        if view.view_group is None:
            return [view]
        group_views = compat.view_registry.list_view_group(view.view_group.group_id)
        return group_views or [view]

    @staticmethod
    def _resolve_window_drag_sensitivity(window_width: float | None) -> float:
        width = abs(float(window_width or 0.0))
        if not np.isfinite(width) or width <= 0:
            return 1.0
        scaled = width / max(float(WINDOW_DRAG_REFERENCE_WIDTH), 1.0)
        return max(float(WINDOW_DRAG_MIN_SENSITIVITY), min(float(WINDOW_DRAG_SENSITIVITY), scaled))

    def _get_group_views(self, view: ViewRecord) -> list[ViewRecord]:
        if view.view_group is None:
            return [view]
        group_views = compat.view_registry.list_view_group(view.view_group.group_id, workspace_id=view.workspace_id)
        return group_views or [view]

    def _get_fusion_geometry_views(self, view: ViewRecord) -> list[ViewRecord]:
        """Keep axial CT/PET/fusion geometry linked while leaving the coronal MIP independent."""

        if self._resolve_fusion_pane_role(view) == FUSION_PANE_PET_CORONAL_MIP:
            return [view]
        return [
            group_view
            for group_view in self._get_group_views(view)
            if self._resolve_fusion_pane_role(group_view) != FUSION_PANE_PET_CORONAL_MIP
        ] or [view]

    @staticmethod
    def _resolve_fusion_pane_role(view: ViewRecord) -> str:
        return view.fusion_pane_role or FUSION_VIEW_TYPE_TO_PANE_ROLE.get(view.view_type, FUSION_PANE_OVERLAY_AXIAL)

    @staticmethod
    def _build_fusion_viewport_label(role: str) -> str:
        if role == FUSION_PANE_CT_AXIAL:
            return "CT Axial"
        if role == FUSION_PANE_PET_AXIAL:
            return "PET Axial"
        if role == FUSION_PANE_PET_CORONAL_MIP:
            return "PET Coronal MIP"
        return "PET/CT"

    @staticmethod
    def _build_fusion_corner_viewport_label(role: str) -> str:
        if role == FUSION_PANE_PET_CORONAL_MIP:
            return "MIP"
        return "Axial"

    @staticmethod
    def _is_fusion_pet_display_role(role: str) -> bool:
        return role in {FUSION_PANE_PET_AXIAL, FUSION_PANE_PET_CORONAL_MIP}

    @staticmethod
    def _pet_window_values(low: float, high: float, *, checked: bool) -> tuple[float, float]:
        # Rendering and quantitative sampling use float32. Keep the small PET
        # interval supported by both paths and reject unrepresentable inputs.
        if (not np.isfinite(low) or not np.isfinite(high) or high <= low
                or (checked and high < low + 1e-6)
                or max(abs(low), abs(high), high - low) > float(np.finfo(np.float32).max)):
            raise HTTPException(status_code=400, detail="Invalid PET window interval")
        # Older clients only set an upper limit. Expanding the width around
        # the original midpoint would introduce a negative floor. A verified
        # automatic interval takes its separate path in _handle_pet_config.
        if not checked and low == 0.0:
            high = max(1e-6, high)
        return max(1e-6, high - low), (low + high) / 2.0

    def _set_fusion_pet_window_range(
        self,
        group: ViewGroupRecord,
        *,
        min_value: float = 0.0,
        max_value: float,
    ) -> bool:
        next_low = float(min_value) if np.isfinite(float(min_value)) else 0.0
        next_high = float(max_value) if np.isfinite(float(max_value)) else next_low + 1.0
        if next_high <= next_low:
            next_high = next_low + 1e-6
        next_width = max(1e-6, next_high - next_low)
        next_center = (next_low + next_high) / 2.0
        # Even a sub-micro change can be a large fraction of a small PET window.
        if (group.fusion_pet_window.window_width, group.fusion_pet_window.window_center) == (next_width, next_center):
            return False
        group.fusion_pet_window.window_width = next_width
        group.fusion_pet_window.window_center = next_center
        return True

    @staticmethod
    def _resolve_fusion_pet_window_drag_sensitivity(window_high: float | None) -> float:
        high = float(window_high) if window_high is not None and np.isfinite(float(window_high)) else 0.0
        return max(0.001, abs(high) * 0.01)

    def _handle_pet_window(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        current_high = self._resolve_window_max(view.window_width, view.window_center)
        current_low = self._resolve_window_min(view.window_width, view.window_center)
        group = view.view_group if self._is_mpr_view_type(view.view_type) else None
        control_high = group.pet_control_window_max if group is not None else view.pet_control_window_max
        low = float(current_low or 0.0) if view.view_type != "Stack" else 0.0
        high = float(current_high if current_high is not None else FUSION_DEFAULT_SUV_WINDOW_MAX)
        checked = payload.expected_pet_unit is not None
        if payload.action_type is None and (payload.ww is not None or payload.wl is not None):
            if payload.ww is not None and payload.wl is not None:
                high = float(payload.wl) + float(payload.ww) / 2.0
                if checked:
                    low = float(payload.wl) - float(payload.ww) / 2.0
            elif payload.ww is not None:
                high = float(payload.ww)
            else:
                high = float(payload.wl or 0.0) * 2.0
            if not checked:
                low = 0.0  # Legacy explicit WW commands use a zero-based upper limit.
            elif control_high is not None and high > control_high:
                raise HTTPException(status_code=400, detail="PET window exceeds the control range")
        elif payload.action_type == DRAG_ACTION_START:
            view.drag_origin_window_width = high
            view.drag_origin_window_center = low
            return True
        elif payload.action_type == DRAG_ACTION_MOVE or self._is_authoritative_drag_end(payload):
            if view.drag_origin_window_width is not None:
                high = float(view.drag_origin_window_width)
            if view.drag_origin_window_center is not None:
                low = float(view.drag_origin_window_center)
            delta = float(payload.x or 0.0) - float(payload.y or 0.0)
            high += delta * self._resolve_fusion_pet_window_drag_sensitivity(high)
        elif payload.action_type == DRAG_ACTION_END:
            view.drag_origin_window_width = None
            view.drag_origin_window_center = None
            return True
        else:
            return False

        high = max(low + 1e-6, high) if not checked or payload.action_type else high
        if control_high is not None:
            high = min(high, control_high)
        window = self._pet_window_values(low, high, checked=checked)
        changed = (view.window_width, view.window_center) != window
        if changed:
            view.window_width, view.window_center = window
            view.is_initialized = True
        if payload.action_type == DRAG_ACTION_END:
            view.drag_origin_window_width = None
            view.drag_origin_window_center = None
            return True
        return changed

    def _handle_pet_config(
        self, view: ViewRecord, payload: ViewOperationRequest, *, series: SeriesRecord | None = None,
    ) -> bool:
        checked = payload.expected_pet_unit is not None
        if series is None and (checked or not self._is_pet_view_type(view.view_type)):
            series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        if not self._is_pet_view_type(view.view_type) and not self._is_pet_series(series):
            return False
        if checked and payload.pet_unit is not None and payload.pet_unit not in PET_UNIT_ORDER:
            raise HTTPException(status_code=400, detail="Unknown PET unit")

        group = view.view_group if self._is_mpr_view_type(view.view_type) else None
        owner = group if group is not None else view
        revision = view.source_revision
        current_unit = owner.pet_unit
        next_unit = self._normalize_fusion_pet_unit(payload.pet_unit) if payload.pet_unit is not None else current_unit
        pet_display = None
        previous = group.mpr_segmentation if group is not None else None
        # A small-activity native PET can suggest less than the manual minimum.
        # Only an exact replay of the automatic endpoints may use that interval.
        tiny_reset = (checked and payload.pet_window_min is not None and payload.pet_window_max is not None
                      and payload.pet_window_min < payload.pet_window_max < payload.pet_window_min + 1e-6)
        if current_unit != next_unit or tiny_reset:
            if series is None:
                series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
            is_native_stack = group is None and self._is_pet_view_type(view.view_type)
            pet_volume = (
                self._get_series_native_slice_volume(series)
                if is_native_stack
                else self._get_series_volume(series)
            )
            display_kwargs = {"source_kind": "native"} if is_native_stack else {}
            if group is not None and current_unit != next_unit:
                previous_display = self._build_fusion_pet_display_volume(series, pet_volume, current_unit)
            display = self._build_fusion_pet_display_volume(series, pet_volume, next_unit, **display_kwargs)
            if tiny_reset and (payload.pet_window_min, payload.pet_window_max) != display.auto_range:
                raise HTTPException(status_code=400, detail="Invalid PET window interval")
            default_window = self._derive_default_pet_window_for_display_volume(display)
            if is_native_stack and display.auto_range[1] - display.auto_range[0] < 1e-6:
                low, high = display.auto_range
                default_window = high - low, (low + high) / 2.
            if current_unit != next_unit:
                pet_display = display
            if group is not None and pet_display is not None:
                # Keep the original measurement set visible during the conversion.
                segmentation = copy_region_definitions(previous, same_grid=True)
                previous_scale = float(previous_display.scale)
                if previous_scale == 0 or not np.isfinite(previous_scale):
                    raise SegmentationIntensityMismatch()
                scale_ratio = float(pet_display.scale) / previous_scale
                offset_delta = float(pet_display.offset) - float(previous_display.offset) * scale_ratio
                if not np.isfinite(scale_ratio) or not np.isfinite(offset_delta):
                    raise SegmentationIntensityMismatch()
                segmentation.lower_value = segmentation.lower_value * scale_ratio + offset_delta
                segmentation.upper_value = segmentation.upper_value * scale_ratio + offset_delta
                for region in segmentation.threshold_regions:
                    if self._normalize_mpr_threshold_mode(region.threshold_mode) == "absolute":
                        region.threshold_value = region.threshold_value * scale_ratio + offset_delta
                self._refresh_mpr_segmentation_stats_for_view(
                    view, segmentation, series=series, pet_display=pet_display,
                )

        # Keep slow mapping and statistics outside the publication guards. Check
        # every endpoint against the target unit and NEW control before writing
        # the unit, measurements, LUT or interval to the live view.
        guard = commit_window(view, series, payload) if checked else compat.view_registry.publication_guard()
        with guard:
            if view.source_revision != revision or current_unit != owner.pet_unit:
                if checked:
                    raise WindowSourceChanged()
                raise SegmentationIntensityMismatch()
            if pet_display is not None and group is not None and group.mpr_segmentation is not previous:
                raise SegmentationIntensityMismatch()
            window = view.window_width, view.window_center
            control = owner.pet_control_window_max
            if pet_display is not None:
                window = default_window
                control = derive_pet_control_range_max(pet_display.auto_range[1], pet_display.unit)
            if payload.pet_control_window_max is not None:
                control = float(payload.pet_control_window_max)
                if not 0 < control <= float(np.finfo(np.float32).max):
                    raise HTTPException(status_code=400, detail="Invalid PET control range")
                control = max(control, 1e-6)  # Matches the published control minimum.
            low, high = self._resolve_window_min(*window), self._resolve_window_max(*window)
            explicit_range = payload.pet_window_min is not None or payload.pet_window_max is not None
            if explicit_range:
                low = payload.pet_window_min if payload.pet_window_min is not None else float(low or 0.)
                if payload.pet_window_max is not None:
                    high = payload.pet_window_max
                elif high is None:
                    high = FUSION_DEFAULT_SUV_WINDOW_MAX
            if ((explicit_range or payload.pet_control_window_max is not None)
                    and high is not None and control is not None and high > control):
                if checked and payload.pet_window_max is not None:
                    raise HTTPException(status_code=400, detail="PET window exceeds the control range")
                high = control
                explicit_range = True
            if explicit_range:
                window = default_window if tiny_reset else self._pet_window_values(low, high, checked=checked)
            fresh = group is None and self._is_pet_view_type(view.view_type) and not view.is_initialized
            changed = (window != (view.window_width, view.window_center)
                       or control != owner.pet_control_window_max or pet_display is not None)
            if changed:
                view.window_width, view.window_center = window
                owner.pet_control_window_max = control
                view.drag_origin_window_width = view.drag_origin_window_center = None
            if pet_display is not None:
                if group is not None:
                    group.mpr_segmentation = segmentation
                    group.pet_unit = pet_display.unit
                    group.pet_unit_label = pet_display.unit_label
                    self._bump_mpr_revision(group)
                view.pet_unit = pet_display.unit
                view.pet_unit_label = pet_display.unit_label
            if fresh and payload.pet_unit is not None:
                view.pending_pet_unit = next_unit
                view.pending_pet_window_min = payload.pet_window_min
                view.pending_pet_window_max = payload.pet_window_max
                view.pending_pet_control_window_max = payload.pet_control_window_max
            if payload.pseudocolor_preset is not None:
                preset = normalize_pseudocolor_preset(payload.pseudocolor_preset)
                if fresh and view.pending_pet_pseudocolor_preset != preset:
                    view.pending_pet_pseudocolor_preset = preset
                    changed = True
                if (group.pet_pseudocolor_preset if group else view.pseudocolor_preset) != preset:
                    if group is not None:
                        group.pet_pseudocolor_preset = preset
                    view.pseudocolor_preset = preset
                    changed = True
            # A config can precede the first physical fit. Geometry initialization
            # remains the renderer's responsibility.
            if changed and self._is_3d_view_type(view.view_type):
                view.volume_render_config_token = None
                view.surface_render_config_token = None
            if changed and group is not None:
                for group_view in self._get_mpr_group_views(view):
                    group_view.pet_unit = group.pet_unit
                    group_view.pet_unit_label = group.pet_unit_label
                    group_view.pseudocolor_preset = group.pet_pseudocolor_preset
            return changed

    def _bump_fusion_revision(self, group: ViewGroupRecord | None) -> int | None:
        if group is None or str(group.group_type).lower() != "fusion":
            return None
        group.fusion_revision += 1
        return int(group.fusion_revision)

    def _get_fusion_revision(self, group: ViewGroupRecord | None) -> int | None:
        if group is None or str(group.group_type).lower() != "fusion":
            return None
        return int(group.fusion_revision)

    def _map_fusion_registration_canvas_delta_to_plane_mm(
        self,
        view: ViewRecord,
        *,
        delta_x: float,
        delta_y: float,
        origin_registration: FusionRegistrationState | None = None,
    ) -> tuple[float, float]:
        """Map a screen-space registration drag into the CT axial plane axes."""
        cached_mapping = self._resolve_fusion_registration_cached_canvas_mapping(view, origin_registration)
        if cached_mapping is not None:
            row_mm, col_mm = self._map_fusion_registration_canvas_delta_with_mapping(
                cached_mapping,
                delta_x=delta_x,
                delta_y=delta_y,
            )
            if np.isfinite(row_mm) and np.isfinite(col_mm):
                return row_mm, col_mm
        try:
            group, ct_series, _ = self._resolve_fusion_group_series(view)
            ct_volume = self._get_series_volume(ct_series)
            ct_geometry = self._get_series_volume_geometry(ct_series, ct_volume.shape)
            axial_index = group.fusion_axial_index if group is not None else int(ct_volume.shape[0]) // 2
            plane = build_ct_axial_plane(ct_geometry, tuple(int(value) for value in ct_volume.shape), axial_index)
            pixel_aspect_x, pixel_aspect_y = self._get_display_aspect_xy_from_spacing(
                (float(plane.pixel_spacing_col_mm), float(plane.pixel_spacing_row_mm))
            )
            image_transform = compat.viewport_transformer.build_image_to_canvas_transform(
                image_width=int(plane.output_shape[1]),
                image_height=int(plane.output_shape[0]),
                canvas_width=view.width or int(plane.output_shape[1]),
                canvas_height=view.height or int(plane.output_shape[0]),
                view=view,
                pixel_aspect_x=pixel_aspect_x,
                pixel_aspect_y=pixel_aspect_y,
            )
            inverse_linear, _ = image_transform.inverse_components()
            source_delta = inverse_linear @ np.asarray([float(delta_x), float(delta_y)], dtype=np.float64)
            col_mm = float(source_delta[0]) * float(plane.pixel_spacing_col_mm)
            row_mm = float(source_delta[1]) * float(plane.pixel_spacing_row_mm)
            if np.isfinite(col_mm) and np.isfinite(row_mm):
                return row_mm, col_mm
        except Exception as exc:
            logger.debug("failed to map fusion registration canvas delta; falling back to zoom error_type=%s", type(exc).__name__)

        pixels_per_mm = max(float(view.zoom or 1.0), 1e-6)
        return float(delta_y) / pixels_per_mm, float(delta_x) / pixels_per_mm

    def _map_fusion_registration_canvas_point_to_plane_mm(
        self,
        view: ViewRecord,
        *,
        canvas_x: float | None,
        canvas_y: float | None,
        origin_registration: FusionRegistrationState | None = None,
    ) -> tuple[float, float]:
        """Map a rendered overlay canvas point to row/col mm from the CT axial center."""
        if canvas_x is None or canvas_y is None:
            return 0.0, 0.0
        cached_mapping = self._resolve_fusion_registration_cached_canvas_mapping(view, origin_registration)
        if cached_mapping is not None:
            row_mm, col_mm = self._map_fusion_registration_canvas_point_with_mapping(
                cached_mapping,
                canvas_x=float(canvas_x),
                canvas_y=float(canvas_y),
            )
            if np.isfinite(row_mm) and np.isfinite(col_mm):
                return row_mm, col_mm
        try:
            group, ct_series, _ = self._resolve_fusion_group_series(view)
            ct_volume = self._get_series_volume(ct_series)
            ct_geometry = self._get_series_volume_geometry(ct_series, ct_volume.shape)
            axial_index = group.fusion_axial_index if group is not None else int(ct_volume.shape[0]) // 2
            plane = build_ct_axial_plane(ct_geometry, tuple(int(value) for value in ct_volume.shape), axial_index)
            pixel_aspect_x, pixel_aspect_y = self._get_display_aspect_xy_from_spacing(
                (float(plane.pixel_spacing_col_mm), float(plane.pixel_spacing_row_mm))
            )
            image_transform = compat.viewport_transformer.build_image_to_canvas_transform(
                image_width=int(plane.output_shape[1]),
                image_height=int(plane.output_shape[0]),
                canvas_width=view.width or int(plane.output_shape[1]),
                canvas_height=view.height or int(plane.output_shape[0]),
                view=view,
                pixel_aspect_x=pixel_aspect_x,
                pixel_aspect_y=pixel_aspect_y,
            )
            inverse_linear, inverse_offset = image_transform.inverse_components()
            # Registration pivots are measured from the outer bitmap edge.
            pivot = np.asarray([canvas_x, canvas_y], dtype=np.float64) - 0.5
            source_point = inverse_linear @ pivot + inverse_offset
            col_mm = (float(source_point[0]) - (plane.output_shape[1] - 1) / 2.0) * float(plane.pixel_spacing_col_mm)
            row_mm = (float(source_point[1]) - (plane.output_shape[0] - 1) / 2.0) * float(plane.pixel_spacing_row_mm)
            if np.isfinite(row_mm) and np.isfinite(col_mm):
                return row_mm, col_mm
        except Exception as exc:
            logger.debug("failed to map fusion registration canvas pivot; falling back to viewport center error_type=%s", type(exc).__name__)

        pixels_per_mm = max(float(view.zoom or 1.0), 1e-6)
        center_x = float(view.width or 0.0) / 2.0 + float(view.offset_x or 0.0)
        center_y = float(view.height or 0.0) / 2.0 + float(view.offset_y or 0.0)
        return (float(canvas_y) - center_y) / pixels_per_mm, (float(canvas_x) - center_x) / pixels_per_mm

    @staticmethod
    def _normalize_fusion_registration_rotation_delta(delta_degrees: float) -> float:
        return (float(delta_degrees) + 180.0) % 360.0 - 180.0

    def _resolve_fusion_registration_cached_canvas_mapping(
        self,
        view: ViewRecord,
        origin_registration: FusionRegistrationState | None,
    ) -> FusionRegistrationCanvasMapping | None:
        if origin_registration is None:
            return None
        try:
            group, ct_series, pet_series = self._resolve_fusion_group_series(view)
            cache_key = self._build_fusion_registration_pet_layer_cache_key(
                view,
                group,
                ct_series,
                pet_series,
                origin_registration,
            )
            cached = self._get_fusion_registration_pet_layer_cache(cache_key)
            if cached is not None and cached.canvas_mapping is not None:
                return cached.canvas_mapping
            locked_frame = self._get_locked_fusion_registration_overlay_frame(view, group)
            return locked_frame.canvas_mapping if locked_frame is not None else None
        except Exception as exc:
            logger.debug("failed to resolve fusion registration cached canvas mapping error_type=%s", type(exc).__name__)
            return None

    def _resolve_fusion_registration_overlay_render_frame(
        self,
        view: ViewRecord,
        group: ViewGroupRecord,
        ct_series: SeriesRecord,
        pet_series: SeriesRecord,
        origin_registration: FusionRegistrationState | None,
    ) -> FusionRegistrationOverlayRenderFrame | None:
        locked_frame = self._get_locked_fusion_registration_overlay_frame(view, group)
        if locked_frame is not None:
            return locked_frame
        if origin_registration is None:
            return None
        try:
            cache_key = self._build_fusion_registration_pet_layer_cache_key(
                view,
                group,
                ct_series,
                pet_series,
                origin_registration,
            )
            cached = self._get_fusion_registration_pet_layer_cache(cache_key)
            if cached is None or cached.overlay_frame is None:
                return None
            self._lock_fusion_registration_overlay_frame(view, group, cached.overlay_frame)
            return cached.overlay_frame
        except Exception as exc:
            logger.debug("failed to resolve fusion registration overlay render frame error_type=%s", type(exc).__name__)
            return None

    def _resolve_fusion_registration_pet_center_canvas(
        self,
        view: ViewRecord,
        group: ViewGroupRecord,
        origin_registration: FusionRegistrationState | None,
    ) -> tuple[float, float] | None:
        locked_frame = self._get_locked_fusion_registration_overlay_frame(view, group)
        if locked_frame is not None and locked_frame.pet_center_canvas is not None:
            return locked_frame.pet_center_canvas
        if origin_registration is None:
            return None
        try:
            _, ct_series, pet_series = self._resolve_fusion_group_series(view)
            cache_key = self._build_fusion_registration_pet_layer_cache_key(
                view,
                group,
                ct_series,
                pet_series,
                origin_registration,
            )
            cached = self._get_fusion_registration_pet_layer_cache(cache_key)
            if cached is None:
                return None
            self._lock_fusion_registration_overlay_frame(view, group, cached.overlay_frame)
            return cached.pet_center_canvas
        except Exception as exc:
            logger.debug("failed to resolve fusion registration PET center error_type=%s", type(exc).__name__)
            return None

    def _resolve_fusion_registration_pointer_angle_rad(
        self,
        view: ViewRecord,
        payload: ViewOperationRequest,
    ) -> float | None:
        current_x = payload.current_x
        current_y = payload.current_y
        if (
            current_x is None
            or current_y is None
            or not view.width
            or not view.height
            or not np.isfinite(float(current_x))
            or not np.isfinite(float(current_y))
        ):
            return None

        pivot_x = payload.pivot_x
        pivot_y = payload.pivot_y
        if (
            pivot_x is None
            or pivot_y is None
            or not np.isfinite(float(pivot_x))
            or not np.isfinite(float(pivot_y))
        ):
            pivot_x = float(view.width) / 2.0
            pivot_y = float(view.height) / 2.0
        vector_x = float(current_x) - float(pivot_x)
        vector_y = float(current_y) - float(pivot_y)
        if float(np.hypot(vector_x, vector_y)) < 4.0:
            return None
        return float(np.arctan2(vector_y, vector_x))

    def _resolve_fusion_registration_pointer_rotation_delta_degrees(
        self,
        view: ViewRecord,
        payload: ViewOperationRequest,
        *,
        pivot_x: float | None = None,
        pivot_y: float | None = None,
    ) -> float | None:
        anchor_x = payload.anchor_x
        anchor_y = payload.anchor_y
        current_x = payload.current_x
        current_y = payload.current_y
        if all(
            value is not None and np.isfinite(float(value))
            for value in (anchor_x, anchor_y, current_x, current_y)
        ):
            pivot_x = payload.pivot_x if pivot_x is None else pivot_x
            pivot_y = payload.pivot_y if pivot_y is None else pivot_y
            if (
                pivot_x is None
                or pivot_y is None
                or not np.isfinite(float(pivot_x))
                or not np.isfinite(float(pivot_y))
            ):
                pivot_x = float(view.width or 0.0) / 2.0
                pivot_y = float(view.height or 0.0) / 2.0
            start = np.asarray([float(anchor_x) - float(pivot_x), float(anchor_y) - float(pivot_y)], dtype=np.float64)
            current = np.asarray([float(current_x) - float(pivot_x), float(current_y) - float(pivot_y)], dtype=np.float64)
            if float(np.linalg.norm(start)) >= 4.0 and float(np.linalg.norm(current)) >= 4.0:
                start_angle = float(np.degrees(np.arctan2(start[1], start[0])))
                current_angle = float(np.degrees(np.arctan2(current[1], current[0])))
                return self._normalize_fusion_registration_rotation_delta(current_angle - start_angle)

        return None

    def _resolve_fusion_registration_rotation_delta_degrees(
        self,
        view: ViewRecord,
        payload: ViewOperationRequest,
        *,
        pivot_x: float | None = None,
        pivot_y: float | None = None,
    ) -> float:
        if payload.rotation_delta_degrees is not None and np.isfinite(float(payload.rotation_delta_degrees)):
            return float(payload.rotation_delta_degrees)
        pointer_delta = self._resolve_fusion_registration_pointer_rotation_delta_degrees(
            view,
            payload,
            pivot_x=pivot_x,
            pivot_y=pivot_y,
        )
        if pointer_delta is not None:
            return pointer_delta
        return float(payload.x or 0.0) * 0.35

    def _fusion_sampling_angle_sign(self, view: ViewRecord, group: ViewGroupRecord) -> int:
        frame = self._get_locked_fusion_registration_overlay_frame(view, group)
        if frame is not None:
            return sampling_angle_sign(frame.plane)

        # A view can lose its preview layer on resize, or a gesture can arrive
        # from a linked pane without a cached overlay. Use the render geometry.
        if group.fusion_pet_series_id or view.secondary_series_id:
            _, series, _ = self._resolve_fusion_group_series(view)
            if self._get_series_patient_transform(series) is not None:
                shape = self._get_series_volume(series).shape
                geometry = self._get_series_volume_geometry(series, shape)
                return sampling_angle_sign(build_ct_axial_plane(geometry, shape, group.fusion_axial_index))
        # Unreferenced local grids use the identity (slice, row, column) basis.
        return 1

    def _apply_fusion_registration_rotation_drag(
        self,
        view: ViewRecord,
        payload: ViewOperationRequest,
        registration: FusionRegistrationState,
        *,
        origin_registration: FusionRegistrationState,
        sampling_sign: int,
        screen_sign: int,
    ) -> bool:
        pivot_x, pivot_y = payload.pivot_x, payload.pivot_y

        def apply_delta(delta_degrees: float, *, incremental: bool = False) -> None:
            pivot_row, pivot_col = self._map_fusion_registration_canvas_point_to_plane_mm(
                view,
                canvas_x=pivot_x,
                canvas_y=pivot_y,
                origin_registration=origin_registration,
            )
            base = registration if incremental else origin_registration
            row, col, rotation = rotate_around_registration_pivot(
                (base.translate_row_mm, base.translate_col_mm, base.rotation_degrees),
                pivot_row, pivot_col, screen_sign * delta_degrees, sampling_sign,
            )
            registration.translate_row_mm = row
            registration.translate_col_mm = col
            registration.rotation_degrees = rotation

        absolute_delta = self._resolve_fusion_registration_rotation_delta_degrees(
            view,
            payload,
            pivot_x=pivot_x,
            pivot_y=pivot_y,
        )
        if (
            payload.rotation_delta_degrees is not None
            or self._resolve_fusion_registration_pointer_rotation_delta_degrees(
                view,
                payload,
                pivot_x=pivot_x,
                pivot_y=pivot_y,
            ) is not None
        ):
            apply_delta(float(absolute_delta))
            if payload.action_type == DRAG_ACTION_END:
                view.drag_origin_arcball_x = None
                view.drag_origin_arcball_y = None
            return True

        pointer_angle_rad = self._resolve_fusion_registration_pointer_angle_rad(view, payload)
        previous_angle_rad = view.drag_origin_arcball_x
        if payload.action_type == DRAG_ACTION_END:
            view.drag_origin_arcball_x = None
            view.drag_origin_arcball_y = None
        elif pointer_angle_rad is not None:
            view.drag_origin_arcball_x = pointer_angle_rad
            view.drag_origin_arcball_y = None

        if previous_angle_rad is not None and pointer_angle_rad is not None:
            delta_angle_rad = self._normalize_screen_full_turn_delta(
                float(pointer_angle_rad) - float(previous_angle_rad)
            )
            if abs(delta_angle_rad) < 1e-8:
                return payload.action_type == DRAG_ACTION_END
            apply_delta(float(np.degrees(delta_angle_rad)), incremental=True)
            return True

        if pointer_angle_rad is not None and payload.action_type != DRAG_ACTION_END:
            view.drag_origin_arcball_x = pointer_angle_rad
            view.drag_origin_arcball_y = None
            return False

        apply_delta(absolute_delta)
        return True

    def _handle_fusion_scroll(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        if payload.delta is None:
            return False
        group, ct_series, _ = self._resolve_fusion_group_series(view)
        ct_shape = self._get_series_volume(ct_series).shape
        group.fusion_axial_index = max(0, min(int(group.fusion_axial_index) + int(payload.delta), ct_shape[0] - 1))
        self._clear_fusion_registration_overlay_frame_locks(group)
        group.fusion_revision += 1
        for group_view in self._get_group_views(view):
            self._sync_fusion_view_state_from_group(group_view)
            group_view.is_initialized = True
        return True

    def _handle_fusion_drag_pan(self, view: ViewRecord, payload: ViewOperationRequest) -> None:
        group = view.view_group
        group_views = self._get_fusion_geometry_views(view)
        if payload.action_type == DRAG_ACTION_START:
            for group_view in group_views:
                group_view.drag_origin_offset_x = group_view.offset_x
                group_view.drag_origin_offset_y = group_view.offset_y
            return
        # The queue may coalesce every move into a tagged release. Its
        # displacement is measured from pointer down, never the last preview.
        if payload.action_type == DRAG_ACTION_MOVE or self._is_authoritative_drag_end(payload):
            for group_view in group_views:
                base_x = group_view.drag_origin_offset_x if group_view.drag_origin_offset_x is not None else group_view.offset_x
                base_y = group_view.drag_origin_offset_y if group_view.drag_origin_offset_y is not None else group_view.offset_y
                group_view.offset_x = float(base_x) + float(payload.x or 0.0)
                group_view.offset_y = float(base_y) + float(payload.y or 0.0)
                group_view.is_initialized = True
            if group is not None:
                self._clear_fusion_registration_overlay_frame_locks(group)
                group.fusion_revision += 1
            if payload.action_type == DRAG_ACTION_MOVE:
                return
        if payload.action_type == DRAG_ACTION_END:
            for group_view in group_views:
                group_view.drag_origin_offset_x = None
                group_view.drag_origin_offset_y = None

    def _handle_fusion_drag_zoom(self, view: ViewRecord, payload: ViewOperationRequest) -> None:
        group = view.view_group
        group_views = self._get_fusion_geometry_views(view)
        if payload.action_type == DRAG_ACTION_START:
            for group_view in group_views:
                group_view.drag_origin_zoom = group_view.zoom
                group_view.drag_origin_offset_x = group_view.offset_x
                group_view.drag_origin_offset_y = group_view.offset_y
            return
        should_apply_delta = payload.action_type == DRAG_ACTION_MOVE or self._is_authoritative_drag_end(payload)
        if should_apply_delta:
            delta_y = float(payload.y or 0.0)
            for group_view in group_views:
                base_zoom = group_view.drag_origin_zoom if group_view.drag_origin_zoom is not None else group_view.zoom
                if payload.canvas_height is not None and float(payload.canvas_height) > 0:
                    normalized_delta_y = delta_y / float(payload.canvas_height)
                    zoom_factor = float(np.exp(-normalized_delta_y * ZOOM_DRAG_LOG_SENSITIVITY))
                else:
                    zoom_factor = max(ZOOM_DRAG_FACTOR_MIN, 1.0 - delta_y * ZOOM_DRAG_SENSITIVITY)
                next_zoom = compat.viewport_transformer.clamp_zoom(float(base_zoom) * zoom_factor)
                group_view.zoom = next_zoom
                self._apply_zoom_anchor_offset(group_view, payload, float(base_zoom), float(next_zoom))
                group_view.is_initialized = True
            if group is not None:
                self._clear_fusion_registration_overlay_frame_locks(group)
                group.fusion_revision += 1
            if payload.action_type == DRAG_ACTION_MOVE:
                return
        if payload.action_type == DRAG_ACTION_END:
            for group_view in group_views:
                group_view.drag_origin_zoom = None
                group_view.drag_origin_offset_x = None
                group_view.drag_origin_offset_y = None

    def _handle_fusion_window(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        group = view.view_group
        if group is None:
            return False
        role = self._resolve_fusion_pane_role(view)
        if self._is_fusion_pet_display_role(role) or (
            role == FUSION_PANE_OVERLAY_AXIAL and group.fusion_window_target == "pet"
        ):
            def clamp_pet_high(value: float) -> float:
                upper = (
                    float(group.fusion_pet_control_window_max)
                    if group.fusion_pet_control_window_max is not None
                    and np.isfinite(float(group.fusion_pet_control_window_max))
                    else None
                )
                return max(1e-6, min(float(value), upper)) if upper is not None else max(1e-6, float(value))

            current_high = self._resolve_window_max(
                group.fusion_pet_window.window_width,
                group.fusion_pet_window.window_center,
            )
            if payload.action_type is None and (payload.ww is not None or payload.wl is not None):
                if payload.ww is not None and payload.wl is not None:
                    next_high = float(payload.wl) + float(payload.ww) / 2.0
                elif payload.ww is not None:
                    next_high = float(payload.ww)
                else:
                    next_high = float(payload.wl or 0.0) * 2.0
                changed = self._set_fusion_pet_window_range(
                    group,
                    min_value=0.0,
                    max_value=clamp_pet_high(next_high),
                )
            elif payload.action_type == DRAG_ACTION_START:
                group.drag_origin_window_width = float(
                    current_high if current_high is not None else FUSION_DEFAULT_SUV_WINDOW_MAX
                )
                group.drag_origin_window_center = 0.0
                return True
            elif payload.action_type == DRAG_ACTION_MOVE or self._is_authoritative_drag_end(payload):
                base_high = float(
                    group.drag_origin_window_width
                    if group.drag_origin_window_width is not None
                    else current_high if current_high is not None else FUSION_DEFAULT_SUV_WINDOW_MAX
                )
                delta = float(payload.x or 0.0) - float(payload.y or 0.0)
                next_high = base_high + delta * self._resolve_fusion_pet_window_drag_sensitivity(base_high)
                changed = self._set_fusion_pet_window_range(
                    group,
                    min_value=0.0,
                    max_value=clamp_pet_high(next_high),
                )
                if payload.action_type == DRAG_ACTION_END:
                    group.drag_origin_window_width = None
                    group.drag_origin_window_center = None
            elif payload.action_type == DRAG_ACTION_END:
                group.drag_origin_window_width = None
                group.drag_origin_window_center = None
                return True
            else:
                return False

            if not changed:
                return False
            self._clear_fusion_registration_overlay_frame_locks(group)
            group.fusion_revision += 1
            for group_view in self._get_group_views(view):
                self._sync_fusion_view_state_from_group(group_view)
                group_view.is_initialized = True
            return True

        target_window = group.window

        if payload.action_type is None and (payload.ww is not None or payload.wl is not None):
            if payload.ww is not None:
                target_window.window_width = float(payload.ww)
            if payload.wl is not None:
                target_window.window_center = float(payload.wl)
        elif payload.action_type == DRAG_ACTION_START:
            group.drag_origin_window_width = target_window.window_width
            group.drag_origin_window_center = target_window.window_center
            return True
        elif payload.action_type == DRAG_ACTION_MOVE or self._is_authoritative_drag_end(payload):
            base_ww = float(group.drag_origin_window_width if group.drag_origin_window_width is not None else target_window.window_width or 0.0)
            base_wl = float(group.drag_origin_window_center if group.drag_origin_window_center is not None else target_window.window_center or 0.0)
            sensitivity = self._resolve_window_drag_sensitivity(base_ww)
            width = base_ww + float(payload.x or 0.0) * sensitivity
            target_window.window_width = width if width > 0 else float(WINDOW_WIDTH_MIN)
            target_window.window_center = base_wl - float(payload.y or 0.0) * sensitivity
            if payload.action_type == DRAG_ACTION_END:
                group.drag_origin_window_width = None
                group.drag_origin_window_center = None
        elif payload.action_type == DRAG_ACTION_END:
            group.drag_origin_window_width = None
            group.drag_origin_window_center = None
            return True
        else:
            return False

        group.fusion_revision += 1
        for group_view in self._get_group_views(view):
            self._sync_fusion_view_state_from_group(group_view)
            group_view.is_initialized = True
        return True

    def _handle_fusion_pseudocolor(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        group = view.view_group
        if group is None or payload.pseudocolor_preset is None:
            return False
        next_preset = normalize_pseudocolor_preset(payload.pseudocolor_preset)
        roles = payload.fusion_pseudocolor_targets or [self._resolve_fusion_pane_role(view)]
        changed = False
        for role in roles:
            if role == FUSION_PANE_CT_AXIAL and group.fusion_ct_pseudocolor_preset != next_preset:
                group.fusion_ct_pseudocolor_preset = next_preset
                changed = True
            elif role == FUSION_PANE_PET_AXIAL and group.fusion_pet_pane_pseudocolor_preset != next_preset:
                group.fusion_pet_pane_pseudocolor_preset = next_preset
                changed = True
            elif role == FUSION_PANE_PET_CORONAL_MIP and group.fusion_mip_pseudocolor_preset != next_preset:
                group.fusion_mip_pseudocolor_preset = next_preset
                changed = True
            elif role == FUSION_PANE_OVERLAY_AXIAL and group.fusion_pet_pseudocolor_preset != next_preset:
                group.fusion_pet_pseudocolor_preset = next_preset
                changed = True
        if not changed:
            return False
        self._clear_fusion_registration_overlay_frame_locks(group)
        group.fusion_revision += 1
        for group_view in self._get_group_views(view):
            self._sync_fusion_view_state_from_group(group_view)
            group_view.is_initialized = True
        return True

    def _handle_fusion_config(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        group = view.view_group
        if group is None:
            return False
        # Validate before changing the palette, unit or any other linked state.
        control = payload.fusion_pet_control_window_max
        if control is not None:
            if not np.isfinite(control) or control <= 0:
                raise HTTPException(status_code=400, detail="Fusion PET control window max must be positive and finite")
            control = max(control, 1e-6)
        should_finalize_drag = payload.action_type == DRAG_ACTION_END
        changed = False
        if payload.fusion_alpha is not None:
            next_alpha = max(0.0, min(float(payload.fusion_alpha), 1.0))
            if abs(group.fusion_alpha - next_alpha) > 1e-6:
                group.fusion_alpha = next_alpha
                changed = True
        if payload.pseudocolor_preset is not None:
            next_preset = normalize_pseudocolor_preset(payload.pseudocolor_preset)
            if group.fusion_pet_pseudocolor_preset != next_preset:
                group.fusion_pet_pseudocolor_preset = next_preset
                changed = True
        if payload.fusion_pet_pane_pseudocolor_preset is not None:
            next_pane_preset = normalize_pseudocolor_preset(payload.fusion_pet_pane_pseudocolor_preset)
            if group.fusion_pet_pane_pseudocolor_preset != next_pane_preset:
                group.fusion_pet_pane_pseudocolor_preset = next_pane_preset
                changed = True
        if payload.fusion_window_target is not None:
            next_target = "pet" if payload.fusion_window_target == "pet" else "ct"
            if group.fusion_window_target != next_target:
                group.fusion_window_target = next_target
                changed = True
        verified_reset = False
        verified_low = 0.0
        if payload.fusion_pet_unit is not None:
            next_unit = self._normalize_fusion_pet_unit(payload.fusion_pet_unit)
            # Only an exact automatic range for this grid and unit may restore
            # a calibrated floor or replace a user's previous control ceiling.
            check_reset = payload.fusion_pet_window_min is not None and payload.fusion_pet_window_max is not None
            unit_changed = group.fusion_pet_unit != next_unit
            if unit_changed or check_reset:
                _, _, pet_series = self._resolve_fusion_group_series(view)
                pet_volume = self._get_series_volume(pet_series)
                pet_display = self._build_fusion_pet_display_volume(pet_series, pet_volume, next_unit)
                if check_reset and pet_display.auto_range == (
                    payload.fusion_pet_window_min, payload.fusion_pet_window_max,
                ):
                    verified_reset = True
                    verified_low = pet_display.auto_range[0]
                    if control is None:
                        control = derive_pet_control_range_max(pet_display.auto_range[1], pet_display.unit)
            if unit_changed:
                group.fusion_pet_unit = pet_display.unit
                pet_ww, pet_wl = self._derive_default_pet_window_for_display_volume(pet_display)
                group.fusion_pet_window.window_width = pet_ww
                group.fusion_pet_window.window_center = pet_wl
                _auto_low, auto_high = pet_display.auto_range
                group.fusion_pet_control_window_max = derive_pet_control_range_max(
                    auto_high,
                    pet_display.unit,
                )
                changed = True
        # Apply the new ceiling before interpreting endpoints from the same command.
        if control is not None and group.fusion_pet_control_window_max != control:
            group.fusion_pet_control_window_max = control
            changed = True
        if payload.fusion_pet_window_min is not None or payload.fusion_pet_window_max is not None:
            current_high = self._resolve_window_max(group.fusion_pet_window.window_width, group.fusion_pet_window.window_center)
            next_high = (
                float(payload.fusion_pet_window_max)
                if payload.fusion_pet_window_max is not None
                else float(current_high or FUSION_DEFAULT_SUV_WINDOW_MAX)
            )
            if not np.isfinite(next_high):
                next_high = FUSION_DEFAULT_SUV_WINDOW_MAX
            if (
                group.fusion_pet_control_window_max is not None
                and np.isfinite(float(group.fusion_pet_control_window_max))
            ):
                next_high = min(next_high, float(group.fusion_pet_control_window_max))
            # Legacy upper-only inputs below the minimum still start at zero.
            if not verified_reset:
                next_high = max(1e-6, next_high)
            if self._set_fusion_pet_window_range(group, min_value=verified_low, max_value=next_high):
                changed = True
        elif control is not None:
            current_high = self._resolve_window_max(
                group.fusion_pet_window.window_width,
                group.fusion_pet_window.window_center,
            )
            if current_high is not None and float(current_high) > control:
                if self._set_fusion_pet_window_range(
                    group,
                    min_value=0.0,
                    max_value=control,
                ):
                    changed = True
        if changed:
            self._clear_fusion_registration_overlay_frame_locks(group)
            group.fusion_revision += 1
            for group_view in self._get_group_views(view):
                self._sync_fusion_view_state_from_group(group_view)
                group_view.is_initialized = True
        # Changing tools does not change geometry or invalidate a numeric slice.
        # Freeze the last displayed pose, but release both kinds of drag origin.
        cancelled = False
        if payload.fusion_manual_registration is not None:
            group.fusion_manual_registration = payload.fusion_manual_registration
            if not group.fusion_manual_registration:
                group.fusion_manual_drag = None
                cancelled = group.crosshair_drag_origin_center is not None or group.group_id in self._fusion_patient_drags
                group.crosshair_drag_origin_center = None
                self._fusion_patient_drags.pop(group.group_id, None)
                self._fusion_registration_preview_drags.pop(group.group_id, None)
                self._clear_fusion_registration_overlay_frame_locks(group)
                for sibling in self._get_group_views(view):
                    sibling.drag_origin_arcball_x = sibling.drag_origin_arcball_y = None
        return changed or should_finalize_drag or cancelled

    @staticmethod
    def _finite_or_default(value: float | int | None, default: float) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return float(default)
        return number if np.isfinite(number) else float(default)

    def _set_fusion_registration_preview_drag(
        self,
        view: ViewRecord,
        group: ViewGroupRecord,
        payload: ViewOperationRequest,
        *,
        sub_op_type: str,
        origin_registration: FusionRegistrationState,
        rotation_delta_degrees: float | None = None,
    ) -> None:
        self._fusion_registration_preview_drags[group.group_id] = FusionRegistrationPreviewDrag(
            group_id=str(group.group_id),
            origin_registration=self._copy_fusion_registration_state(origin_registration),
            sub_op_type=sub_op_type,
            delta_x=self._finite_or_default(payload.x, 0.0),
            delta_y=self._finite_or_default(payload.y, 0.0),
            pivot_x=self._finite_or_default(payload.pivot_x, float(view.width or 0) / 2.0),
            pivot_y=self._finite_or_default(payload.pivot_y, float(view.height or 0) / 2.0),
            rotation_delta_degrees=self._finite_or_default(
                rotation_delta_degrees if rotation_delta_degrees is not None else payload.rotation_delta_degrees,
                0.0,
            ),
        )

    def _prime_fusion_registration_preview_cache(
        self,
        view: ViewRecord,
        group: ViewGroupRecord,
    ) -> None:
        for group_view in self._get_group_views(view):
            if not group_view.width or not group_view.height:
                continue
            if self._resolve_fusion_pane_role(group_view) not in {
                FUSION_PANE_OVERLAY_AXIAL,
                FUSION_PANE_PET_AXIAL,
            }:
                continue
            try:
                self._render_fusion_view(group_view, image_format="png", fast_preview=False)
            except Exception as exc:
                logger.warning(
                    "failed to prime fusion registration preview cache view_id=%s group_id=%s error_type=%s",
                    group_view.view_id,
                    group.group_id,
                    type(exc).__name__,
                )

    def _handle_fusion_registration(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        group = view.view_group
        if group is None:
            if payload.expected_registration is not None:
                raise HTTPException(409, "Fusion registration is unavailable.")
            return False
        sub_op = str(payload.sub_op_type or "translate").strip().lower()
        compat.view_group_registry.require_live_fusion(group)
        if sub_op == "load":
            changed = self._load_fusion_registration_sidecar(view, payload.fusion_registration_file)
            group.fusion_manual_drag = None
            return changed
        if sub_op == "save" and payload.expected_registration is not None:
            # Check on dequeue, after preceding gestures in the shared group have
            # actually completed. A refused command must preserve a newer gesture.
            group, ct, pet = self._resolve_fusion_group_series(view)
            snapshot = self._registration_snapshot(group)
            self._require_registration_pose(snapshot, payload.expected_registration)
            with self._commit_fusion_registration(view, snapshot, ct, pet) as live:
                if live.fusion_manual_drag is not None or live.group_id in self._fusion_patient_drags:
                    raise HTTPException(409, "Finish the current registration gesture first.")
                compat.view_group_registry.save_fusion_registration(live, captured=snapshot.fusion_registration)
                self._fusion_registration_preview_drags.pop(live.group_id, None)
                live.fusion_revision += 1
            return True
        if sub_op not in {"save", "reset"}:
            disabled = group.fusion_manual_registration is False
            if disabled or expired_canvas_drag(group, payload):
                raise ManualRegistrationRejected(disabled=disabled)
            if payload.coordinate_space == "patient-lps" and sub_op in {"translate", "rotate"}:
                changed = apply_patient_fusion_registration(self, view, payload)
                group.fusion_manual_drag = None
                return changed
        if sub_op in {"save", "reset"} or payload.action_type == DRAG_ACTION_END:
            group.fusion_manual_drag = None
        self._fusion_patient_drags.pop(group.group_id, None)
        registration = group.fusion_registration
        if sub_op == "reset":
            self._fusion_registration_preview_drags.pop(group.group_id, None)
            self._clear_fusion_registration_overlay_frame_locks(group)
            group.fusion_registration = FusionRegistrationState()
        elif sub_op == "save":
            self._fusion_registration_preview_drags.pop(group.group_id, None)
            with compat.series_registry.publication_guard():
                compat.view_group_registry.save_fusion_registration(group)
        elif payload.action_type == DRAG_ACTION_START:
            group.rotation_drag = None
            group.fusion_manual_drag = registration_drag_key(payload)
            origin_registration = self._copy_fusion_registration_state(registration)
            group.crosshair_drag_origin_center = (
                registration.translate_row_mm,
                registration.translate_col_mm,
                registration.rotation_degrees,
            )
            self._prime_fusion_registration_preview_cache(view, group)
            self._set_fusion_registration_preview_drag(
                view,
                group,
                payload,
                sub_op_type=sub_op,
                origin_registration=origin_registration,
            )
            view.drag_origin_arcball_x = (
                self._resolve_fusion_registration_pointer_angle_rad(view, payload)
                if sub_op == "rotate"
                else None
            )
            view.drag_origin_arcball_y = None
            return True
        elif payload.action_type in {DRAG_ACTION_MOVE, DRAG_ACTION_END}:
            origin = group.crosshair_drag_origin_center or (
                registration.translate_row_mm,
                registration.translate_col_mm,
                registration.rotation_degrees,
            )
            origin_row, origin_col, origin_rotation = (float(origin[0]), float(origin[1]), float(origin[2]))
            origin_registration = FusionRegistrationState(
                translate_row_mm=origin_row,
                translate_col_mm=origin_col,
                rotation_degrees=origin_rotation,
                saved=bool(registration.saved),
            )
            if sub_op == "rotate":
                sampling_sign = self._fusion_sampling_angle_sign(view, group)
                # The sign of a turn changes only under an odd number of mirrors.
                screen_sign = -1 if view.hor_flip != view.ver_flip else 1
                changed = self._apply_fusion_registration_rotation_drag(
                    view,
                    payload,
                    registration,
                    origin_registration=origin_registration,
                    sampling_sign=sampling_sign,
                    screen_sign=screen_sign,
                )
                if not changed:
                    if payload.action_type == DRAG_ACTION_END:
                        group.crosshair_drag_origin_center = None
                        view.drag_origin_arcball_x = None
                        view.drag_origin_arcball_y = None
                    return payload.action_type == DRAG_ACTION_END
            else:
                delta_row_mm, delta_col_mm = self._map_fusion_registration_canvas_delta_to_plane_mm(
                    view,
                    delta_x=float(payload.x or 0.0),
                    delta_y=float(payload.y or 0.0),
                    origin_registration=origin_registration,
                )
                registration.translate_col_mm = origin_col + delta_col_mm
                registration.translate_row_mm = origin_row + delta_row_mm
            registration.saved = False
            if payload.action_type in {DRAG_ACTION_MOVE, DRAG_ACTION_END}:
                effective_rotation_delta = (
                    (float(registration.rotation_degrees) - origin_rotation) * sampling_sign * screen_sign
                    if sub_op == "rotate"
                    else None
                )
                self._set_fusion_registration_preview_drag(
                    view,
                    group,
                    payload,
                    sub_op_type=sub_op,
                    origin_registration=origin_registration,
                    rotation_delta_degrees=effective_rotation_delta,
                )
            if payload.action_type == DRAG_ACTION_END:
                group.crosshair_drag_origin_center = None
                view.drag_origin_arcball_x = None
                view.drag_origin_arcball_y = None
        else:
            return False
        group.fusion_revision += 1
        for group_view in self._get_group_views(view):
            self._sync_fusion_view_state_from_group(group_view)
            group_view.is_initialized = True
        return True

    @staticmethod
    def _require_fusion_registration_mapping(value: object, name: str) -> dict[str, object]:
        if not isinstance(value, dict):
            raise HTTPException(status_code=400, detail=f"{name} must be an object")
        return value

    @staticmethod
    def _require_finite_fusion_registration_number(value: object, name: str) -> float:
        try:
            if isinstance(value, bool):
                raise ValueError
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HTTPException(status_code=400, detail=f"{name} must be a finite number") from exc
        if not np.isfinite(number):
            raise HTTPException(status_code=400, detail=f"{name} must be a finite number")
        return number

    @staticmethod
    def _fusion_registration_sidecar_matches_series(
        sidecar_series: dict[str, object], series: SeriesRecord, version: int
    ) -> bool:
        sidecar_series_id = str(sidecar_series.get("seriesId") or "").strip()
        sidecar_uid = str(sidecar_series.get("seriesInstanceUid") or "").strip()
        current_uid = str(series.series_instance_uid or "").strip()
        if sidecar_uid and sidecar_uid != current_uid:
            return False
        fingerprint = fusion_source_fingerprint(series)
        if version == 2:
            return sidecar_uid == current_uid and sidecar_series.get("sourceFingerprint") == fingerprint
        # Never reinterpret a partially stripped v2 file as an old UID-only registration.
        if "sourceFingerprint" in sidecar_series or series.fusion_source_replaced:
            return False
        if sidecar_series_id and sidecar_series_id == series.series_id:
            return True
        # v1 lacks an authority or content proof. Keep its moved-file fallback
        # only for a unique unqualified source with no contradictory registration.
        if not sidecar_uid or series.patient_id_scope != () or series.is_virtual:
            return False
        for other in compat.series_registry.list_all(workspace_id=series.workspace_id):
            if other.series_id == series.series_id:
                continue
            if other.is_virtual or other.series_instance_uid != current_uid:
                if other.series_id == sidecar_series_id:
                    return False
                continue
            if not series.matches_patient(other) or fusion_source_fingerprint(other) != fingerprint:
                return False
        return True

    def _load_fusion_registration_sidecar(
        self,
        view: ViewRecord,
        sidecar_payload: dict[str, Any] | None,
    ) -> bool:
        payload = self._require_fusion_registration_mapping(sidecar_payload, "fusionRegistrationFile")
        version = payload.get("version", 1)
        if (payload.get("format") != "DicomVisionFusionRegistration"
                or type(version) is not int or version not in (1, 2)):
            raise HTTPException(status_code=400, detail="Unsupported registration file format")

        group, ct_series, pet_series = self._resolve_fusion_group_series(view)
        snapshot = self._registration_snapshot(group)
        ct_payload = self._require_fusion_registration_mapping(payload.get("ct"), "ct")
        pet_payload = self._require_fusion_registration_mapping(payload.get("pet"), "pet")
        if not self._fusion_registration_sidecar_matches_series(ct_payload, ct_series, version):
            raise HTTPException(status_code=400, detail="Registration file CT series does not match the current fusion view")
        if not self._fusion_registration_sidecar_matches_series(pet_payload, pet_series, version):
            raise HTTPException(status_code=400, detail="Registration file PET series does not match the current fusion view")

        registration_payload = self._require_fusion_registration_mapping(payload.get("registration"), "registration")
        number = self._require_finite_fusion_registration_number
        registration = FusionRegistrationState(
            translate_row_mm=number(registration_payload.get("translateRowMm"), "registration.translateRowMm"),
            translate_col_mm=number(registration_payload.get("translateColMm"), "registration.translateColMm"),
            rotation_degrees=number(registration_payload.get("rotationDegrees"), "registration.rotationDegrees"),
        )
        pet_unit = pet_payload.get("unit")
        if pet_unit is not None:
            if not isinstance(pet_unit, str):
                raise HTTPException(400, "Registration PET unit must be text.")
            pet_unit = self._normalize_fusion_pet_unit(pet_unit)
        window = None
        window_payload = pet_payload.get("window")
        if window_payload is not None:
            window_payload = self._require_fusion_registration_mapping(window_payload, "pet.window")
            if window_payload.get("min") is not None or window_payload.get("max") is not None:
                low = number(window_payload.get("min", 0.0), "pet.window.min")
                high = number(window_payload.get("max"), "pet.window.max")
                if high <= low or not np.isfinite([high - low, high + low]).all():
                    raise HTTPException(400, "Invalid registration PET window range.")
                window = low, high

        # Keep transforms, display settings and any in-progress drag intact until validation succeeds.
        with self._commit_fusion_registration(view, snapshot, ct_series, pet_series):
            self._fusion_patient_drags.pop(group.group_id, None)
            self._fusion_registration_preview_drags.pop(group.group_id, None)
            self._clear_fusion_registration_overlay_frame_locks(group)
            group.fusion_registration = registration
            if pet_unit is not None:
                group.fusion_pet_unit = pet_unit
            if window is not None:
                self._set_fusion_pet_window_range(group, min_value=window[0], max_value=window[1])
            compat.view_group_registry.save_fusion_registration(group)
            group.fusion_revision += 1
            for group_view in self._get_group_views(view):
                self._sync_fusion_view_state_from_group(group_view)
                group_view.is_initialized = True
        return True

    def _get_fusion_reference_plane(self, view: ViewRecord) -> PlanePose:
        group, ct_series, _ = self._resolve_fusion_group_series(view)
        ct_volume = self._get_series_volume(ct_series)
        ct_geometry = self._get_series_volume_geometry(ct_series, ct_volume.shape)

        return build_ct_axial_plane(ct_geometry, ct_volume.shape, group.fusion_axial_index)

    def _handle_mpr_crosshair(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        group = view.view_group
        drag = group.numeric_crosshair_drag if group else None
        owns_drag = drag is not None and drag.view_id == view.view_id and drag.interaction_id == payload.interaction_id
        try:
            if drag is not None and payload.action_type in {DRAG_ACTION_MOVE, DRAG_ACTION_END}:
                if not owns_drag or payload.coordinate_space != "patient-lps":
                    raise HTTPException(409, "Crosshair edit belongs to another interaction")
            return self._apply_mpr_crosshair(view, payload)
        finally:
            # Pointer cancellation uses end too. Even a rejected owning end must
            # release its anchor, without cancelling a newer/foreign interaction.
            if owns_drag and payload.action_type == DRAG_ACTION_END and group.numeric_crosshair_drag is drag:
                group.numeric_crosshair_drag = None
                group.crosshair_drag_active = False
                group.crosshair_drag_origin_center = None
                group.crosshair_drag_origin_image = None

    def _apply_mpr_crosshair(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        if payload.sub_op_type != 'locatePatient' and payload.patient_point is None and (payload.x is None or payload.y is None):
            return False
        if not self._is_mpr_view_type(view.view_type):
            return False
        ensure_view_size(view)

        series = compat.series_registry.get(view.series_id, workspace_id=view.workspace_id)
        volume = self._get_series_volume(series)
        target_viewport = self._resolve_mpr_viewport(view)
        pose_context = self._build_mpr_pose_context(view, volume.shape, series=series)
        active_plane = pose_context.poses[target_viewport]
        numeric_drag = None
        if payload.sub_op_type == 'locatePatient':
            group = view.view_group
            if (group is None or group.crosshair_drag_active or group.numeric_crosshair_drag is not None
                    or getattr(group, '_numeric_model_rotation_drag', None) is not None
                    or payload.expected_mpr_sampling_revision != group.mpr_sampling_revision):
                raise HTTPException(409, 'Navigation uses an outdated or busy MPR plane')
            if (payload.coordinate_space != 'patient-lps' or payload.action_type is not None
                    or payload.patient_point is None or not np.isfinite(payload.patient_point).all()):
                raise HTTPException(422, 'An absolute patient position is required')
            point = np.asarray(payload.patient_point, dtype=np.float64)
            ijk = world_to_ijk_point(pose_context.geometry, point)
            if np.any(ijk < -.500001) or np.any(ijk > np.asarray(volume.shape) - .499999):
                raise HTTPException(422, 'Patient position is outside the source CT')
            rotation, pivot = self._resolve_mpr_measurement_model_transform(
                view, fallback_pivot_world=active_plane.cursor_center_world)
            display_world = pivot + rotation @ (point - pivot)
            if np.allclose(display_world, pose_context.cursor.center_world, atol=1e-8, rtol=0):
                return False
            self._sync_group_from_mpr_cursor(group, replace(pose_context.cursor, center_world=display_world),
                                             pose_context.geometry, volume.shape)
            group.mpr_use_display_basis_for_cursor_offsets = True
            view.current_index = group.axial_index
            view.is_initialized = True
            return True
        if payload.coordinate_space == "patient-lps":
            group = view.view_group
            revision = self._get_mpr_revision(group)
            expected = payload.expected_mpr_revision
            drag = group.numeric_crosshair_drag if group else None
            owner = compat.series_registry.get(series.source_series_id, workspace_id=view.workspace_id) if series.is_virtual else series
            identity = (view.workspace_id, series.series_id, series.source_series_id,
                        series.four_d_phase_sort_value, self._build_series_volume_cache_key(series))
            continuation = payload.action_type in {DRAG_ACTION_MOVE, DRAG_ACTION_END} and payload.interaction_id is not None
            if continuation:
                valid = (drag is not None and view.mpr_crosshair_drag_active
                         and drag.view_id == view.view_id and drag.interaction_id == payload.interaction_id
                         and drag.series_ref() is series and drag.owner_ref() is owner
                         and drag.source_identity == identity and drag.revision == revision
                         and expected is not None and drag.start_revision <= expected <= drag.revision)
            else:
                valid = expected == revision
            if not valid:
                raise HTTPException(409, "Crosshair edit uses stale sampling geometry")
            if payload.patient_point is None or not np.all(np.isfinite(payload.patient_point)):
                raise HTTPException(422, "A finite patient point is required")
            if payload.action_type == DRAG_ACTION_START and payload.interaction_id is not None:
                numeric_drag = NumericMprCrosshairDragRecord(view.view_id, payload.interaction_id,
                    revision, revision, identity, ref(series), ref(owner))
        plane_shape = active_plane.output_shape
        canvas_width = max(float(view.width or 0), 1.0)
        canvas_height = max(float(view.height or 0), 1.0)
        pixel_aspect_x, pixel_aspect_y = self._get_mpr_display_aspect_xy_from_pose(active_plane)
        image_transform = compat.viewport_transformer.build_image_to_canvas_transform(
            image_width=int(plane_shape[1]),
            image_height=int(plane_shape[0]),
            canvas_width=int(canvas_width),
            canvas_height=int(canvas_height),
            view=view,
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
        )

        def payload_to_normalized_canvas_point() -> tuple[float, float]:
            if (
                payload.canvas_x is not None
                and payload.canvas_y is not None
                and payload.canvas_width is not None
                and payload.canvas_height is not None
                and float(payload.canvas_width) > 0.0
                and float(payload.canvas_height) > 0.0
            ):
                return (
                    min(max(float(payload.canvas_x) / float(payload.canvas_width), 0.0), 1.0),
                    min(max(float(payload.canvas_y) / float(payload.canvas_height), 0.0), 1.0),
                )
            return (
                min(max(float(payload.x or 0.0), 0.0), 1.0),
                min(max(float(payload.y or 0.0), 0.0), 1.0),
            )

        def payload_to_plane_image_point() -> tuple[float, float]:
            if payload.coordinate_space == "patient-lps":
                rotation, pivot = self._resolve_mpr_measurement_model_transform(view, fallback_pivot_world=active_plane.cursor_center_world)
                world = pivot + rotation @ (np.asarray(payload.patient_point, dtype=np.float64) - pivot)
                return self._project_world_point_to_plane_image(active_plane, world)
            normalized_x, normalized_y = payload_to_normalized_canvas_point()
            canvas_x = normalized_x * canvas_width
            canvas_y = normalized_y * canvas_height
            return self._canvas_to_image_coordinates(image_transform, canvas_x, canvas_y)

        if payload.action_type == DRAG_ACTION_START:
            view.mpr_crosshair_drag_active = True
            if view.view_group is not None:
                view.view_group.numeric_crosshair_drag = numeric_drag
                origin_center_ijk = world_to_ijk_point(pose_context.geometry, pose_context.cursor.center_world)
                view.view_group.crosshair_drag_origin_center = tuple(float(value) for value in origin_center_ijk)
                if payload.patient_point is not None or (payload.x is not None and payload.y is not None):
                    view.view_group.crosshair_drag_origin_image = payload_to_plane_image_point()
                else:
                    view.view_group.crosshair_drag_origin_image = None
            return False

        is_drag_end = payload.action_type == DRAG_ACTION_END
        was_dragging = view.mpr_crosshair_drag_active
        if (payload.action_type != DRAG_ACTION_MOVE and not is_drag_end) or not was_dragging:
            return False

        image_x, image_y = payload_to_plane_image_point()
        depth, height, width = volume.shape
        if view.view_group is not None:
            previous_center = tuple(float(value) for value in world_to_ijk_point(pose_context.geometry, pose_context.cursor.center_world))
            next_center_world = self._resolve_mpr_center_from_image_point(
                view.view_group,
                pose_context.poses[target_viewport],
                pose_context.geometry,
                image_x,
                image_y,
            )
            next_center = world_to_ijk_point(pose_context.geometry, next_center_world)
        else:
            previous_center = (float(view.mpr_axial_index), float(view.mpr_coronal_index), float(view.mpr_sagittal_index))
            next_center = np.array(previous_center, dtype=np.float64)
            if target_viewport == MPR_VIEWPORT_CORONAL:
                next_center[2] = float(max(0.0, min(image_x, width - 1)))
                next_center[0] = float(max(0.0, min(depth - 1 - image_y, depth - 1)))
            elif target_viewport == MPR_VIEWPORT_SAGITTAL:
                next_center[1] = float(max(0.0, min(image_x, height - 1)))
                next_center[0] = float(max(0.0, min(depth - 1 - image_y, depth - 1)))
            else:
                next_center[2] = float(max(0.0, min(image_x, width - 1)))
                next_center[1] = float(max(0.0, min(image_y, height - 1)))

        center_changed = not np.allclose(next_center, np.asarray(previous_center, dtype=np.float64), atol=1e-6)

        if center_changed:
            if view.view_group is not None:
                next_cursor = replace(pose_context.cursor, center_world=np.asarray(next_center_world, dtype=np.float64))
                self._sync_group_from_mpr_cursor(view.view_group, next_cursor, pose_context.geometry, volume.shape)
                view.view_group.mpr_use_display_basis_for_cursor_offsets = True
            else:
                view.mpr_axial_index = int(np.round(next_center[0]))
                view.mpr_coronal_index = int(np.round(next_center[1]))
                view.mpr_sagittal_index = int(np.round(next_center[2]))
            view.current_index = view.mpr_axial_index
            view.is_initialized = True

        if is_drag_end:
            view.mpr_crosshair_drag_active = False
            if view.view_group is not None:
                view.view_group.crosshair_drag_origin_center = None
                view.view_group.crosshair_drag_origin_image = None
            return was_dragging or center_changed

        return center_changed

    def _resolve_mpr_center_from_image_point(
        self,
        group: ViewGroupRecord,
        plane_pose: PlanePose,
        geometry: VolumeGeometry,
        image_x: float,
        image_y: float,
    ) -> np.ndarray:
        origin_center = np.asarray(
            group.crosshair_drag_origin_center or world_to_ijk_point(geometry, plane_pose.cursor_center_world),
            dtype=np.float64,
        )
        origin_center_world = ijk_to_world_point(geometry, origin_center)
        origin_image_x, origin_image_y = group.crosshair_drag_origin_image or self._project_world_point_to_plane_image(
            plane_pose,
            origin_center_world,
        )
        row_offset_mm = (float(image_y) - float(origin_image_y)) * float(plane_pose.pixel_spacing_row_mm)
        col_offset_mm = (float(image_x) - float(origin_image_x)) * float(plane_pose.pixel_spacing_col_mm)
        next_center_world = (
            origin_center_world
            + np.asarray(plane_pose.row_world, dtype=np.float64) * row_offset_mm
            + np.asarray(plane_pose.col_world, dtype=np.float64) * col_offset_mm
        )
        next_center_ijk = world_to_ijk_point(geometry, next_center_world)
        clamped_center_ijk = np.array(
            [
                max(0.0, min(float(next_center_ijk[0]), geometry.shape_ijk[0] - 1)),
                max(0.0, min(float(next_center_ijk[1]), geometry.shape_ijk[1] - 1)),
                max(0.0, min(float(next_center_ijk[2]), geometry.shape_ijk[2] - 1)),
            ],
            dtype=np.float64,
        )
        return ijk_to_world_point(geometry, clamped_center_ijk)

    def _handle_mpr_oblique(self, view: ViewRecord, payload: ViewOperationRequest) -> bool:
        if not self._is_mpr_view_type(view.view_type) or view.view_group is None:
            return False
        if payload.line not in {"horizontal", "vertical"}:
            return False
        if payload.x is None or payload.y is None:
            if payload.action_type == DRAG_ACTION_END:
                was_dragging = view.view_group.rotation_drag is not None
                view.view_group.rotation_drag = None
                return was_dragging
            return False

        group = view.view_group
        series = compat.series_registry.get(view.series_id)
        volume_shape = self._get_series_volume(series).shape
        pose_context = self._build_mpr_pose_context(view, volume_shape, series=series)
        self._ensure_mpr_reference_center(group, volume_shape)
        active_viewport = self._resolve_mpr_viewport(view)
        group.active_viewport = active_viewport
        active_plane = pose_context.poses[active_viewport]
        plane_shape = active_plane.output_shape
        pixel_aspect_x, pixel_aspect_y = self._get_mpr_display_aspect_xy_from_pose(active_plane)
        image_transform = compat.viewport_transformer.build_image_to_canvas_transform(
            image_width=int(plane_shape[1]),
            image_height=int(plane_shape[0]),
            canvas_width=int(view.width or 0),
            canvas_height=int(view.height or 0),
            view=view,
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
        )
        normalized_x = float(payload.x)
        normalized_y = float(payload.y)
        if (
            payload.canvas_x is not None
            and payload.canvas_y is not None
            and payload.canvas_width is not None
            and payload.canvas_height is not None
            and float(payload.canvas_width) > 0.0
            and float(payload.canvas_height) > 0.0
        ):
            normalized_x = float(payload.canvas_x) / float(payload.canvas_width)
            normalized_y = float(payload.canvas_y) / float(payload.canvas_height)
        pointer_angle_rad = self._resolve_mpr_rotation_pointer_angle(
            view,
            active_plane,
            image_transform,
            normalized_x,
            normalized_y,
        )
        if pointer_angle_rad is None:
            if payload.action_type == DRAG_ACTION_END:
                was_dragging = group.rotation_drag is not None
                group.rotation_drag = None
                return was_dragging
            return False

        if payload.action_type == DRAG_ACTION_START:
            if self._get_mpr_crosshair_mode(group) == MPR_CROSSHAIR_MODE_DOUBLE_OBLIQUE:
                self._ensure_mpr_independent_plane_normals(group, pose_context.poses)
            self._ensure_mpr_crosshair_angle_cache(group, pose_context.poses)
            start_horizontal_angle, start_vertical_angle = self._get_mpr_visible_crosshair_line_angles(
                group,
                pose_context.poses,
                active_viewport,
            )
            group.rotation_drag = MprRotationDragRecord(
                viewport=active_viewport,
                line=payload.line,
                start_cursor=self._serialize_mpr_cursor_record(pose_context.cursor),
                start_pointer_angle_rad=pointer_angle_rad,
                start_line_angle_rad=start_horizontal_angle if payload.line == "horizontal" else start_vertical_angle,
                start_independent_plane_normals=deepcopy(group.mpr_independent_plane_normals),
            )
            return False

        if payload.action_type == DRAG_ACTION_END:
            was_dragging = group.rotation_drag is not None
            if was_dragging and group.rotation_drag is not None:
                self._apply_mpr_rotation_pointer_drag(
                    group,
                    group.rotation_drag,
                    pointer_angle_rad,
                    pose_context.geometry,
                    volume_shape,
                )
            group.rotation_drag = None
            return was_dragging

        if payload.action_type != DRAG_ACTION_MOVE or group.rotation_drag is None:
            return False

        self._apply_mpr_rotation_pointer_drag(
            group,
            group.rotation_drag,
            pointer_angle_rad,
            pose_context.geometry,
            volume_shape,
        )
        view.is_initialized = True
        return True

    def _resolve_mpr_rotation_pointer_angle(
        self,
        view: ViewRecord,
        active_plane: PlanePose,
        image_transform,
        normalized_x: float,
        normalized_y: float,
    ) -> float | None:
        canvas_width = float(view.width or 0)
        canvas_height = float(view.height or 0)
        if canvas_width <= 0.0 or canvas_height <= 0.0:
            return None
        canvas_x = min(max(float(normalized_x) * canvas_width, 0.0), max(canvas_width - 1e-6, 0.0))
        canvas_y = min(max(float(normalized_y) * canvas_height, 0.0), max(canvas_height - 1e-6, 0.0))
        center_image_x, center_image_y = self._project_world_point_to_plane_image(
            active_plane,
            active_plane.cursor_center_world,
        )
        center_canvas = image_transform.matrix @ np.array([center_image_x, center_image_y, 1.0], dtype=np.float64)
        delta_x = canvas_x - float(center_canvas[0])
        delta_y = canvas_y - float(center_canvas[1])
        if float(np.hypot(delta_x, delta_y)) <= 1e-6:
            return None
        return float(np.arctan2(delta_y, delta_x))

    def _apply_mpr_rotation_pointer_drag(
        self,
        group: ViewGroupRecord,
        drag: MprRotationDragRecord,
        pointer_angle_rad: float,
        geometry: VolumeGeometry,
        volume_shape: tuple[int, int, int],
    ) -> None:
        if self._get_mpr_crosshair_mode(group) == MPR_CROSSHAIR_MODE_DOUBLE_OBLIQUE:
            self._apply_mpr_double_oblique_rotation_pointer_drag(
                group,
                drag,
                pointer_angle_rad,
                geometry,
                volume_shape,
            )
            return

        start_cursor = self._deserialize_mpr_cursor_record(drag.start_cursor)
        start_poses = self._build_mpr_plane_poses(start_cursor, geometry, volume_shape)
        start_active_plane = start_poses[drag.viewport]
        active_normal = np.asarray(start_active_plane.normal_world, dtype=np.float64)
        active_row = np.asarray(start_active_plane.row_world, dtype=np.float64)
        active_col = np.asarray(start_active_plane.col_world, dtype=np.float64)
        target_line_angle_rad = float(drag.start_line_angle_rad) + self._normalize_screen_full_turn_delta(
            float(pointer_angle_rad) - float(drag.start_pointer_angle_rad)
        )
        self._set_mpr_visible_crosshair_line_angles(group, drag.viewport, drag.line, target_line_angle_rad)
        target_line_world = mpr_geometry.direction_from_screen_angle(
            active_row,
            active_col,
            target_line_angle_rad,
        )
        perpendicular_line_world = mpr_geometry.direction_from_screen_angle(
            active_row,
            active_col,
            target_line_angle_rad
            + (float(np.pi / 2.0) if drag.line == "horizontal" else -float(np.pi / 2.0)),
        )

        line_directions = {
            drag.line: target_line_world,
            self._resolve_perpendicular_crosshair_line(drag.line): perpendicular_line_world,
        }
        normal_updates: dict[str, np.ndarray] = {}
        for line, line_world in line_directions.items():
            target_viewport = self._resolve_mpr_oblique_target_viewport(drag.viewport, line)
            start_target_plane = start_poses[target_viewport]
            next_target_normal = mpr_geometry.normalize_oblique_vector(
                np.cross(line_world, active_normal),
                fallback=tuple(start_target_plane.normal_world),
            )
            if float(np.dot(next_target_normal, np.asarray(start_target_plane.normal_world, dtype=np.float64))) < 0.0:
                next_target_normal = -next_target_normal
            normal_updates[target_viewport] = next_target_normal

        next_cursor = self._replace_mpr_cursor_plane_normals(start_cursor, normal_updates)
        self._sync_group_from_mpr_cursor(group, next_cursor, geometry, volume_shape)

    def _apply_mpr_double_oblique_rotation_pointer_drag(
        self,
        group: ViewGroupRecord,
        drag: MprRotationDragRecord,
        pointer_angle_rad: float,
        geometry: VolumeGeometry,
        volume_shape: tuple[int, int, int],
    ) -> None:
        start_cursor = self._deserialize_mpr_cursor_record(drag.start_cursor)
        start_poses = self._build_mpr_plane_poses(
            start_cursor,
            geometry,
            volume_shape,
            normal_overrides=drag.start_independent_plane_normals,
        )
        start_active_plane = start_poses[drag.viewport]
        active_normal = np.asarray(start_active_plane.normal_world, dtype=np.float64)
        active_row = np.asarray(start_active_plane.row_world, dtype=np.float64)
        active_col = np.asarray(start_active_plane.col_world, dtype=np.float64)
        target_line_angle_rad = float(drag.start_line_angle_rad) + self._normalize_screen_full_turn_delta(
            float(pointer_angle_rad) - float(drag.start_pointer_angle_rad)
        )
        self._set_mpr_independent_visible_crosshair_line_angle(group, drag.viewport, drag.line, target_line_angle_rad)
        target_line_world = mpr_geometry.direction_from_screen_angle(
            active_row,
            active_col,
            target_line_angle_rad,
        )
        target_viewport = self._resolve_mpr_oblique_target_viewport(drag.viewport, drag.line)
        start_target_plane = start_poses[target_viewport]
        next_target_normal = mpr_geometry.normalize_oblique_vector(
            np.cross(target_line_world, active_normal),
            fallback=tuple(start_target_plane.normal_world),
        )
        if float(np.dot(next_target_normal, np.asarray(start_target_plane.normal_world, dtype=np.float64))) < 0.0:
            next_target_normal = -next_target_normal

        next_normals = self._normal_records_from_poses(start_poses)
        next_normals[target_viewport] = tuple(float(value) for value in next_target_normal)
        group.mpr_independent_plane_normals = next_normals

    @staticmethod
    def _replace_mpr_cursor_plane_normals(
        cursor: MprCursorState,
        normal_updates: dict[str, np.ndarray],
    ) -> MprCursorState:
        orientation = np.asarray(cursor.orientation_world, dtype=np.float64).copy()
        for viewport_key, normal_world in normal_updates.items():
            convention = DEFAULT_MPR_CONVENTION.get(viewport_key, DEFAULT_MPR_CONVENTION[MPR_VIEWPORT_AXIAL])
            normalized_normal = mpr_geometry.normalize_oblique_vector(
                normal_world,
                fallback=tuple(orientation[:, convention.normal_axis_index]),
            )
            orientation[:, convention.normal_axis_index] = normalized_normal / float(convention.normal_sign)
        return replace(cursor, orientation_world=orientation)

    @staticmethod
    def _resolve_perpendicular_crosshair_line(line: str) -> str:
        return "vertical" if line == "horizontal" else "horizontal"

    @staticmethod
    def _normalize_screen_half_turn_angle(angle_rad: float) -> float:
        return mpr_geometry.normalize_screen_half_turn_angle(angle_rad)

    def _ensure_mpr_crosshair_angle_cache(
        self,
        group: ViewGroupRecord,
        poses: dict[str, PlanePose],
    ) -> None:
        for viewport_key in (MPR_VIEWPORT_AXIAL, MPR_VIEWPORT_CORONAL, MPR_VIEWPORT_SAGITTAL):
            if viewport_key in group.mpr_crosshair_angles:
                continue
            group.mpr_crosshair_angles[viewport_key] = self._get_mpr_crosshair_line_angles_from_poses(
                poses,
                viewport_key,
            )

    def _get_mpr_visible_crosshair_line_angles(
        self,
        group: ViewGroupRecord | None,
        poses: dict[str, PlanePose],
        viewport_key: str,
    ) -> tuple[float, float]:
        cached_angles = group.mpr_crosshair_angles.get(viewport_key) if group is not None else None
        if cached_angles is not None:
            return (
                self._normalize_screen_half_turn_angle(float(cached_angles[0])),
                self._normalize_screen_half_turn_angle(float(cached_angles[1])),
            )
        return self._get_mpr_crosshair_line_angles_from_poses(poses, viewport_key)

    def _set_mpr_visible_crosshair_line_angles(
        self,
        group: ViewGroupRecord,
        viewport_key: str,
        line: str,
        line_angle_rad: float,
    ) -> None:
        if line == "horizontal":
            horizontal_angle = self._normalize_screen_half_turn_angle(line_angle_rad)
            vertical_angle = self._normalize_screen_half_turn_angle(line_angle_rad + float(np.pi / 2.0))
        else:
            vertical_angle = self._normalize_screen_half_turn_angle(line_angle_rad)
            horizontal_angle = self._normalize_screen_half_turn_angle(line_angle_rad - float(np.pi / 2.0))
        group.mpr_crosshair_angles[viewport_key] = (horizontal_angle, vertical_angle)

    def _set_mpr_independent_visible_crosshair_line_angle(
        self,
        group: ViewGroupRecord,
        viewport_key: str,
        line: str,
        line_angle_rad: float,
    ) -> None:
        cached_angles = group.mpr_crosshair_angles.get(viewport_key) or (0.0, float(np.pi / 2.0))
        if line == "horizontal":
            group.mpr_crosshair_angles[viewport_key] = (
                self._normalize_screen_half_turn_angle(line_angle_rad),
                self._normalize_screen_half_turn_angle(float(cached_angles[1])),
            )
            return

        group.mpr_crosshair_angles[viewport_key] = (
            self._normalize_screen_half_turn_angle(float(cached_angles[0])),
            self._normalize_screen_half_turn_angle(line_angle_rad),
        )

    @staticmethod
    def _normalize_screen_full_turn_delta(angle_rad: float) -> float:
        full_turn = float(np.pi * 2.0)
        delta = (float(angle_rad) + float(np.pi)) % full_turn - float(np.pi)
        if delta <= -float(np.pi):
            delta += full_turn
        return delta

    def _get_mpr_display_basis(
        self,
        viewport_key: str,
        normal_dir: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return mpr_geometry.get_mpr_display_basis(viewport_key, normal_dir)

    @staticmethod
    def _resolve_mpr_oblique_target_viewport(active_viewport: str, line: str) -> str:
        if active_viewport == MPR_VIEWPORT_CORONAL:
            return MPR_VIEWPORT_AXIAL if line == "horizontal" else MPR_VIEWPORT_SAGITTAL
        if active_viewport == MPR_VIEWPORT_SAGITTAL:
            return MPR_VIEWPORT_AXIAL if line == "horizontal" else MPR_VIEWPORT_CORONAL
        return MPR_VIEWPORT_CORONAL if line == "horizontal" else MPR_VIEWPORT_SAGITTAL

    @staticmethod
    def _default_mpr_oblique_plane(viewport_key: str) -> MprObliquePlaneState:
        return mpr_geometry.default_mpr_oblique_plane(viewport_key)

    @staticmethod
    def _build_scale_bar_info(
        render_view: ViewRecord,
        image_transform,
        spacing_xy: tuple[float, float] | None,
    ) -> ScaleBarInfo | None:
        if spacing_xy is None or not render_view.width or render_view.width <= 0:
            return None

        spacing_x = max(abs(float(spacing_xy[0])), 1e-6)
        spacing_y = max(abs(float(spacing_xy[1])), 1e-6)
        inverse = np.linalg.inv(image_transform.matrix)
        image_dx = float(inverse[0, 0])
        image_dy = float(inverse[1, 0])
        mm_per_canvas_pixel = float(np.hypot(image_dx * spacing_x, image_dy * spacing_y))
        if not np.isfinite(mm_per_canvas_pixel) or mm_per_canvas_pixel <= 0.0:
            return None

        max_length_px = max(8.0, float(render_view.width or 0) - 32.0)
        scale_candidates_mm = (100.0, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1)
        selected_length_mm: float | None = None
        selected_length_px: float | None = None
        for candidate in scale_candidates_mm:
            candidate_px = candidate / mm_per_canvas_pixel
            if 8.0 <= candidate_px <= max_length_px:
                selected_length_mm = candidate
                selected_length_px = candidate_px
                break
        if selected_length_mm is None or selected_length_px is None:
            return None

        return ScaleBarInfo(
            lengthNorm=float(selected_length_px) / float(render_view.width),
            label=compat.ViewerService._format_scale_bar_label(selected_length_mm),
        )

    @staticmethod
    def _format_scale_bar_label(length_mm: float) -> str:
        if length_mm >= 10.0 and abs(length_mm % 10.0) <= 1e-6:
            return f"{length_mm / 10.0:g} cm"
        if length_mm < 1.0:
            return f"{length_mm * 1000.0:g} μm"
        return f"{length_mm:g} mm"
