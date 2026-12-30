from threading import RLock
from weakref import ReferenceType

from app.core.config import get_settings

from app.services.viewer.shared import *  # noqa: F403
from app.services.viewer.export import ViewerExportMixin
from app.services.viewer.fusion import ViewerFusionMixin
from app.services.viewer.interaction import ViewerInteractionMixin
from app.services.viewer.mpr import ViewerMprMixin
from app.services.viewer.operations import ViewerOperationsMixin
from app.services.viewer.presentation import ViewerPresentationMixin
from app.services.viewer.stack import ViewerStackMixin
from app.services.viewer.state import ViewerStateMixin
from app.services.viewer.volume import ViewerVolumeMixin
from app.services.fusion_patient_interaction import PatientFusionDrag
from app.services.view_reanchor import copy_display_view, refresh_mpr_cursor, require_current_snapshot


class ViewerService(
    ViewerExportMixin,
    ViewerInteractionMixin,
    ViewerStateMixin,
    ViewerVolumeMixin,
    ViewerStackMixin,
    ViewerFusionMixin,
    ViewerMprMixin,
    ViewerOperationsMixin,
    ViewerPresentationMixin,
):
    def __init__(self) -> None:
        self._cache_index_lock = RLock()
        self._series_ids_by_volume_cache_key: dict[str, set[str]] = {}
        self._volume_cache_keys_by_series_id: dict[str, set[str]] = {}
        self._series_patient_transform_cache: dict[str, VolumePatientTransform | None] = {}
        self._series_volume_geometry_cache: dict[str, VolumeGeometry] = {}
        self._series_representative_slice_cache: dict[str, tuple[int, int]] = {}
        self._series_volume_cache = SeriesVolumeCache(
            max_bytes=VOLUME_CACHE_MAX_BYTES,
            on_evict=self._handle_series_volume_cache_evict,
        )
        self._pet_display_volume_cache: OrderedDict[tuple[object, ...], FusionPetDisplayVolume] = OrderedDict()
        self._pet_display_volume_cache_bytes = 0
        self._pet_quantification_context_cache: dict[str, PetQuantificationContext] = {}
        self._pet_auto_windows: dict[tuple[str, str], PetAutoWindows] = {}
        self._mpr_plane_cache: OrderedDict[
            tuple[object, ...], tuple[ReferenceType[np.ndarray], np.ndarray, int, int]
        ] = OrderedDict()
        self._fast_base_pixels_cache: OrderedDict[tuple[object, ...], np.ndarray] = OrderedDict()
        self._fusion_registration_pet_layer_cache: OrderedDict[
            tuple[object, ...],
            FusionRegistrationPetLayerCacheEntry,
        ] = OrderedDict()
        self._fusion_registration_preview_drags: dict[str, FusionRegistrationPreviewDrag] = {}
        self._fusion_patient_drags: dict[str, PatientFusionDrag] = {}
        self._fusion_registration_overlay_frame_locks: dict[
            tuple[str, str],
            FusionRegistrationOverlayRenderFrame,
        ] = {}
        self._mtf_analysis_service = MtfAnalysisService(self)
        self._water_phantom_qa_service = WaterPhantomQaService(self)
        self._volume_render_preprocess_cache: OrderedDict[tuple[object, ...], np.ndarray] = OrderedDict()
        self._logger = logger

    @staticmethod
    def _is_mpr_view_type(view_type: str) -> bool:
        return view_type in {"MPR", "AX", "COR", "SAG"}

    @staticmethod
    def _is_3d_view_type(view_type: str) -> bool:
        return view_type == "3D"

    @staticmethod
    def _is_pet_view_type(view_type: str) -> bool:
        return view_type == "PET"

    @staticmethod
    def _is_stack_view_type(view_type: str) -> bool:
        return view_type == "Stack"

    @staticmethod
    def _is_fusion_view_type(view_type: str) -> bool:
        return view_type in FUSION_VIEW_TYPES

    def set_view_size(
        self,
        payload: ViewSetSizeRequest,
        workspace_id: str | None = None,
    ) -> OperationAcceptedResponse:
        if payload.op_type != VIEW_OP_TYPE_SET_SIZE:
            raise HTTPException(status_code=400, detail="opType must be setSize")

        view = view_registry.get(payload.view_id, workspace_id=workspace_id)
        refresh_mpr_cursor(self, view)
        previous_width = view.width
        previous_height = view.height
        size_changed = previous_width != payload.size.width or previous_height != payload.size.height
        should_refit_fusion = (
            self._is_fusion_view_type(view.view_type)
            and view.is_initialized
            and size_changed
            and self._is_fusion_view_at_auto_fit_size(
                view,
                canvas_width=previous_width,
                canvas_height=previous_height,
            )
        )
        should_refit_pet = (
            self._is_pet_view_type(view.view_type)
            and view.is_initialized
            and size_changed
            and self._is_pet_view_at_auto_fit_size(
                view,
                canvas_width=previous_width,
                canvas_height=previous_height,
            )
        )
        should_refit_mpr = (
            self._is_mpr_view_type(view.view_type)
            and view.is_initialized
            and size_changed
            and self._is_mpr_view_at_auto_fit_size(
                view,
                canvas_width=previous_width,
                canvas_height=previous_height,
            )
        )
        resized_stack_zoom = None
        should_refit_stack = False
        if self._is_stack_view_type(view.view_type) and view.is_initialized and size_changed:
            if payload.preserve_relative_zoom:
                resized_stack_zoom = self._resized_stack_zoom(
                    view, width=payload.size.width, height=payload.size.height,
                )
            if resized_stack_zoom is None:
                should_refit_stack = self._is_stack_view_at_auto_fit_size(
                    view, canvas_width=previous_width, canvas_height=previous_height,
                )
        view.width = payload.size.width
        view.height = payload.size.height
        if (
            self._is_fusion_view_type(view.view_type)
            and size_changed
        ):
            self._clear_fusion_registration_overlay_frame_locks(view.view_group)
        logger.info(
            "set view size view_id=%s width=%s height=%s",
            view.view_id,
            view.width,
            view.height,
        )

        needs_initialization = not view.is_initialized or (
            self._is_pet_view_type(view.view_type)
            and (not previous_width or not previous_height)
        )
        if needs_initialization:
            if self._is_fusion_view_type(view.view_type):
                self._initialize_fusion_viewport(view)
            elif self._is_pet_view_type(view.view_type):
                self._initialize_pet_viewport(view)
                view.is_initialized = True
            elif not (self._is_mpr_view_type(view.view_type) or self._is_3d_view_type(view.view_type)):
                self._initialize_viewport(view)
                view.is_initialized = True
        elif should_refit_fusion:
            self._fit_initialized_fusion_view_to_source(view)
        elif should_refit_pet:
            self._fit_initialized_pet_view_to_source(view)
        elif should_refit_mpr:
            self._fit_initialized_mpr_view_to_source(view)
        elif resized_stack_zoom is not None:
            view.zoom = resized_stack_zoom
            self._reset_drag_state(view)
        elif should_refit_stack:
            self._fit_initialized_stack_view_to_source(view)

        return OperationAcceptedResponse(message="View size updated", viewId=view.view_id)

    def render_view_by_id(
        self,
        view_id: str,
        *,
        image_format: ImageFormat = "webp",
        fast_preview: bool = False,
        fast_preview_full_resolution: bool = False,
        metadata_mode: str = "full",
        progress_callback: ViewRenderProgressCallback | None = None,
        raw_3d_output: bool = False,
        workspace_id: str | None = None,
    ) -> RenderedImageResult:
        view = self.snapshot_view_by_id_for_render(view_id, workspace_id=workspace_id)
        return self.render_view_snapshot(
            view,
            image_format=image_format,
            fast_preview=fast_preview,
            fast_preview_full_resolution=fast_preview_full_resolution,
            metadata_mode=metadata_mode,
            progress_callback=progress_callback,
            raw_3d_output=raw_3d_output,
        )

    def snapshot_view_by_id_for_render(
        self,
        view_id: str,
        *,
        workspace_id: str | None = None,
    ) -> ViewRecord:
        view = view_registry.get(view_id, workspace_id=workspace_id)
        ensure_view_size(view)
        revision = view.source_revision
        refresh_mpr_cursor(self, view)
        if not view.is_initialized:
            if self._is_mpr_view_type(view.view_type):
                self._initialize_mpr_viewport(view)
            elif self._is_fusion_view_type(view.view_type):
                self._initialize_fusion_viewport(view)
            elif self._is_pet_view_type(view.view_type):
                self._initialize_pet_viewport(view)
            elif self._is_3d_view_type(view.view_type):
                self._initialize_3d_viewport(view)
            else:
                self._initialize_viewport(view)
            view.is_initialized = True
        snapshot = copy_display_view(view)
        if snapshot.source_revision != revision:
            raise HTTPException(409, "Image source changed during initialization. Retry the current view.")
        return snapshot

    def render_view_snapshot(
        self,
        view: ViewRecord,
        *,
        image_format: ImageFormat = "webp",
        fast_preview: bool = False,
        fast_preview_full_resolution: bool = False,
        metadata_mode: str = "full",
        progress_callback: ViewRenderProgressCallback | None = None,
        raw_3d_output: bool = False,
    ) -> RenderedImageResult:
        require_current_snapshot(view)
        result = self._render_by_view_type(
            view,
            image_format=image_format,
            fast_preview=fast_preview,
            fast_preview_full_resolution=fast_preview_full_resolution,
            metadata_mode=metadata_mode,
            progress_callback=progress_callback,
            raw_3d_output=raw_3d_output,
        )
        require_current_snapshot(view)
        return result

    def _snapshot_mpr_view_for_render(self, view: ViewRecord) -> ViewRecord:
        return self.snapshot_view_by_id_for_render(view.view_id, workspace_id=view.workspace_id)

    def close_view_by_id(self, view_id: str, workspace_id: str | None = None) -> OperationAcceptedResponse:
        view = view_registry.delete(view_id, workspace_id=workspace_id)
        if self._is_3d_view_type(view.view_type):
            try:
                settings = get_settings()
                if settings.defer_desktop_vtk and settings.vtk_render_process_enabled:
                    from app.services.volume_rendering.gpu_render_process import drop_gpu_session_if_running

                    drop_gpu_session_if_running(view.view_id)
                else:
                    _get_vtk_volume_renderer().drop_session(view.view_id)
                    _get_vtk_surface_renderer().drop_session(view.view_id)
            except Exception as exc:
                logger.warning("failed to release 3D render session error_type=%s", type(exc).__name__)
        group = view.view_group
        if group is not None:
            drag = self._fusion_patient_drags.get(group.group_id)
            if drag is not None and drag.view_id == view_id:
                self._fusion_patient_drags.pop(group.group_id, None)
        if group is not None and not view_registry.list_view_group(group.group_id, workspace_id=workspace_id):
            view_group_registry.delete(group.group_id)
        return OperationAcceptedResponse(message="View closed", viewId=view.view_id)


viewer_service = ViewerService()
