from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from isotome_core.pet_quantification import PetQuantificationContext
from isotome_core.pixel_calibration import FallbackCalibration
from weakref import ReferenceType


from app.core.workspace import DEFAULT_WORKSPACE_ID
from app.core.patient_identity import PatientScope, SourcePatientKey, dataset_patient_key, qualified_patient_key
from app.core.source_file import FileStamp
from app.core.upload_lease import UploadLease
from app.models.measurement import DrawingScope, FusionDrawingFrame, MeasurementPoint, MeasurementRecord, MeasurementSliceContext

if TYPE_CHECKING:
    from app.services.four_d_service import PhaseValue
    from app.services.volume_render_config import RegisteredVolumeStats


Quaternion = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


@dataclass(frozen=True, slots=True)
class GatedCTSource:
    acquisition_uid: str | None
    convolution_kernel: tuple[str, ...]
    reconstruction_algorithm: str | None


@dataclass
class InstanceRecord:
    path: Path
    sop_instance_uid: str | None
    instance_number: int
    rows: int | None
    columns: int | None
    transfer_syntax_uid: str | None = None
    transfer_syntax_name: str | None = None
    transfer_syntax_is_compressed: bool = False
    photometric_interpretation: str | None = None
    samples_per_pixel: int | None = None
    pixel_spacing: tuple[float, float] | None = None
    imager_pixel_spacing: tuple[float, float] | None = None
    image_orientation_patient: tuple[float, float, float, float, float, float] | None = None
    image_position_patient: tuple[float, float, float] | None = None
    has_image_orientation_patient: bool = False
    has_image_position_patient: bool = False
    has_rescale_slope: bool = False
    has_rescale_intercept: bool = False
    has_window_width: bool = False
    has_window_center: bool = False
    number_of_frames: int | None = None
    mr_volume_signature: tuple[str, ...] | None = None
    mr_image_error: str | None = None
    mr_localizer: bool = False
    pet_start_reference: str | None = None
    ct_hu_supported: bool | None = None
    source_lease: UploadLease | None = field(default=None, repr=False, compare=False)
    registered_stamp: FileStamp | None = field(default=None, repr=False, compare=False)
    frame_of_reference_uid: str | None = None
    gated_ct_source: GatedCTSource | None = None
    media_storage_sop_instance_uid: str | None = None
    instance_key: str = ""
    content_digest: bytes | None = field(default=None, repr=False, compare=False)
    enhanced_image: bool = False
    pet_quantification: PetQuantificationContext | None = field(default=None, repr=False, compare=False)
    has_pet_rwvm: bool = False
    sop_class_uid: str | None = None
    has_lossy_compression_history: bool = False
    has_unclassified_slice: bool = field(default=False, repr=False, compare=False)
    # Preserve evidence across incremental selections without changing the displayed first header.
    name_without_patient_id: str | None = field(default=None, repr=False, compare=False)
    scalar_calibration: FallbackCalibration | None = field(default=None, repr=False)
    ct_display_unit: str | None = field(default=None, repr=False)
    # Keep names with an ID separate from the existing no-ID source verification.
    name_with_patient_id: str | None = field(default=None, repr=False, compare=False)
    slice_thickness: float | None = field(default=None, repr=False, compare=False)
    # An absent phase is also a scan result. Manually composed records can
    # still request a header lookup until registration has checked it.
    dataset_phase: "PhaseValue | None" = field(default=None, repr=False, compare=False)
    phase_checked: bool = field(default=False, repr=False, compare=False)

    @property
    def window_unit(self) -> str | None:
        """Only calibrated CT sections can share absolute window values across series."""
        return "HU" if self.ct_hu_supported is True and self.ct_display_unit == "HU" else None

    @property
    def window_domain(self) -> tuple[str | None, FallbackCalibration | None]:
        return self.ct_display_unit, self.scalar_calibration

    @property
    def requires_frame_decoding(self) -> bool:
        return self.enhanced_image or (self.number_of_frames or 1) > 1


@dataclass(frozen=True)
class PresentationMeasurementRecord:
    measurement_id: str
    tool_type: str
    points: tuple[MeasurementPoint, ...]
    label_lines: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PresentationAnnotationRecord:
    annotation_id: str
    tool_type: str
    points: tuple[MeasurementPoint, ...]
    text: str = ""
    color: str = "#ffd166"
    size: str = "md"


@dataclass(frozen=True)
class AnnotationRecord:
    annotation_id: str
    tool_type: str
    points: tuple[MeasurementPoint, ...]
    slice_context: MeasurementSliceContext
    text: str = ""
    color: str = "#ffd166"
    size: str = "md"
    scope: DrawingScope = "image"


@dataclass(frozen=True)
class PresentationStateRecord:
    path: Path
    sop_instance_uid: str | None
    referenced_sop_instance_uid: str
    measurements: tuple[PresentationMeasurementRecord, ...] = field(default_factory=tuple)
    annotations: tuple[PresentationAnnotationRecord, ...] = field(default_factory=tuple)
    referenced_series_uids: frozenset[str] = frozenset()
    referenced_sop_class_uids: frozenset[str] = frozenset()
    registered_stamp: FileStamp | None = field(default=None, repr=False, compare=False)


@dataclass
class SeriesRecord:
    series_id: str
    folder_path: str
    series_instance_uid: str | None
    study_instance_uid: str | None
    patient_id: str | None
    patient_name: str | None
    study_date: str | None
    study_description: str | None
    accession_number: str | None
    modality: str | None
    series_description: str | None
    workspace_id: str = DEFAULT_WORKSPACE_ID
    is_image_series: bool = True
    standard_object_type: str | None = None
    preferred_view_type: str | None = None
    is_virtual: bool = False
    source_series_id: str | None = None
    four_d_phase_sort_value: float | None = None
    four_d_phase_label_value: str | None = None
    four_d_phase_source: str | None = None
    volume_cache_key: str | None = None
    volume_validation_revision: object | None = field(default=None, init=False, repr=False, compare=False)
    instances: list[InstanceRecord] = field(default_factory=list)
    presentation_states_by_sop_uid: dict[str, list[PresentationStateRecord]] = field(default_factory=dict)
    ambiguous_sop_instance_uids: set[str] = field(default_factory=set)
    source_lease: UploadLease | None = field(default=None, repr=False, compare=False)
    gsps_records_by_path: dict[Path, list[PresentationStateRecord]] = field(default_factory=dict, repr=False)
    gsps_fully_attached: bool = False
    patient_id_issuer: str | None = None
    patient_id_scope: PatientScope = field(default=(), repr=False)

    _window_domain_ids: dict[tuple[str | None, FallbackCalibration | None], str] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )
    # Frozen at registration after ordering, shared by the list and every montage tile.
    registered_version: str | None = field(default=None, init=False, repr=False, compare=False)
    volume_statistics: "RegisteredVolumeStats | None" = field(default=None, init=False, repr=False, compare=False)
    registered_names: frozenset[str] = field(default=frozenset(), init=False, repr=False, compare=False)
    # A legacy registration has no byte evidence to distinguish two versions of this ID.
    fusion_source_replaced: bool = field(default=False, init=False, repr=False, compare=False)
    invalid_phase_identity: bool = field(default=False, init=False, repr=False, compare=False)
    phase_source_conflict: bool = field(default=False, init=False, repr=False, compare=False)
    invalid_report_sources: bool = field(default=False, init=False, repr=False, compare=False)

    def window_domain_id(self, instance: InstanceRecord) -> str:
        """A series-local comparison key without emitting private unit strings."""
        domain = instance.window_domain
        if self.instances and self.instances[0].window_domain == domain:
            return "0"
        if domain not in self._window_domain_ids:
            # Mixed series only. Publish the complete map, independent of
            # request order, so simultaneous prefetches see the same labels.
            labels = {}
            for item in self.instances:
                labels.setdefault(item.window_domain, str(len(labels)))
            self._window_domain_ids = labels
        return self._window_domain_ids[domain]

    @property
    def qualified_patient_key(self) -> tuple | None:
        return qualified_patient_key(self.patient_id, self.patient_id_issuer, self.patient_id_scope)

    @property
    def source_patient_key(self) -> SourcePatientKey | None:
        if self.patient_id_scope is None:
            return None
        return SourcePatientKey(self.patient_id, self.patient_id_issuer, self.patient_id_scope, self.name_without_patient_id)

    def matches_source_patient(self, dataset) -> bool:
        key = self.source_patient_key
        return key is not None and dataset_patient_key(dataset) == key

    @property
    def name_without_patient_id(self) -> str | None:
        if self.patient_id:
            return None
        return self.patient_name or next((i.name_without_patient_id for i in self.instances if i.name_without_patient_id), None)

    def matches_patient(self, other: "SeriesRecord", *, legacy_document: bool = False) -> bool:
        if (self.patient_id_scope is None or self.patient_id_scope != other.patient_id_scope
                or self.patient_id != other.patient_id):
            return False
        # Old PR/SEG writers sometimes omitted the local issuer. This allowance
        # applies only when neither record carries additional ID qualifiers.
        if self.patient_id_issuer != other.patient_id_issuer and not (
                legacy_document and not self.patient_id_issuer and not self.patient_id_scope):
            return False
        left, right = self.name_without_patient_id, other.name_without_patient_id
        return not left or not right or left == right


@dataclass
class ViewTransformState:
    zoom: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    rotation_degrees: int = 0
    rotation_quaternion: Quaternion = (0.0, 0.0, 0.0, 1.0)
    hor_flip: bool = False
    ver_flip: bool = False
    volume_preset: str = "bone"
    volume_render_config: dict[str, object] | None = None
    volume_render_config_source: str = "preset"
    volume_render_config_token: str | None = None
    render_3d_mode: str = "volume"
    surface_render_config: dict[str, object] | None = None
    surface_render_config_source: str = "preset"
    surface_render_config_token: str | None = None
    volume_remove_bed: bool = False
    volume_clip_mode: str | None = None
    volume_clip_points: tuple[tuple[float, float], ...] = field(default_factory=tuple)
    volume_clip_rotation_quaternion: Quaternion = (0.0, 0.0, 0.0, 1.0)
    # Frozen when the stroke is accepted. Later camera moves must not move the cut.
    volume_clip_projection: tuple[float, ...] | None = None


@dataclass
class WindowState:
    window_width: float | None = None
    window_center: float | None = None
    # DICOM/automatic defaults follow the sampled plane, a manual width follows
    # the calibration domain. Neither should drift as successive drags widen it.
    source_window: tuple[float, float] | None = None
    explicit_width: float | None = None

    def reset_source(self, width: float, center: float) -> None:
        self.source_window = (width, center)
        self.window_width, self.window_center = self.source_window
        self.explicit_width = None


@dataclass
class DragState:
    drag_origin_zoom: float | None = None
    drag_origin_offset_x: float | None = None
    drag_origin_offset_y: float | None = None
    drag_origin_rotation_quaternion: Quaternion | None = None
    drag_origin_arcball_x: float | None = None
    drag_origin_arcball_y: float | None = None
    drag_origin_arcball_z: float | None = None
    drag_origin_window_width: float | None = None
    drag_origin_window_center: float | None = None
    drag_origin_volume_render_config: dict[str, object] | None = None
    drag_origin_prefer_voi_lut: bool | None = None


@dataclass
class MprMipViewportState:
    thickness: int = 10


@dataclass
class MprMipState:
    enabled: bool = False
    algorithm: str = "maximum"
    viewports: dict[str, MprMipViewportState] = field(
        default_factory=lambda: {
            "mpr-ax": MprMipViewportState(),
            "mpr-cor": MprMipViewportState(),
            "mpr-sag": MprMipViewportState(),
        }
    )


@dataclass
class MprSegmentationVoiBoxState:
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0
    z_min: float = 0.0
    z_max: float = 1.0


@dataclass
class MprIntensityContextState:
    modality: str = "CT"
    value_type: str = "HU"
    unit: str = "HU"
    label: str = "HU"
    quantitative: bool = True
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class MprThresholdRegionStatsState:
    status: str = "ready"
    message: str | None = None
    value_mean: float | None = None
    value_min: float | None = None
    value_max: float | None = None
    value_std_dev: float | None = None
    volume_cm3: float = 0.0
    sample_count: int = 0
    effective_threshold_value: float | None = None
    intensity_context: MprIntensityContextState = field(default_factory=MprIntensityContextState)
    uptake_peak: float | None = None
    uptake_peak_reason: str | None = None
    mtv_cm3: float | None = None
    tlg: float | None = None
    tlg_available: bool = False
    tlg_reason: str | None = None
    effective_upper_threshold: float | None = None

    @property
    def hu_mean(self) -> float | None:
        return self.value_mean

    @property
    def hu_min(self) -> float | None:
        return self.value_min

    @property
    def hu_max(self) -> float | None:
        return self.value_max

    @property
    def hu_std_dev(self) -> float | None:
        return self.value_std_dev

    @property
    def effective_threshold_hu(self) -> float | None:
        return self.effective_threshold_value


@dataclass
class MprVoiSphereStatsState:
    value_mean: float | None = None
    value_min: float | None = None
    value_max: float | None = None
    value_std_dev: float | None = None
    volume_cm3: float = 0.0
    sample_count: int = 0
    intensity_context: MprIntensityContextState = field(default_factory=MprIntensityContextState)

    @property
    def hu_mean(self) -> float | None:
        return self.value_mean

    @property
    def hu_min(self) -> float | None:
        return self.value_min

    @property
    def hu_max(self) -> float | None:
        return self.value_max

    @property
    def hu_std_dev(self) -> float | None:
        return self.value_std_dev


@dataclass
class MprThresholdRegionBoxState:
    center_world: Vec3 = (0.0, 0.0, 0.0)
    row_world: Vec3 = (0.0, 1.0, 0.0)
    col_world: Vec3 = (0.0, 0.0, 1.0)
    normal_world: Vec3 = (1.0, 0.0, 0.0)
    width_mm: float = 1.0
    height_mm: float = 1.0
    depth_mm: float = 1.0
    source_viewport: str = "mpr-ax"


@dataclass(init=False)
class MprThresholdRegionState:
    id: str
    enabled: bool = True
    label: str = ""
    threshold_value: float = 300.0
    upper_threshold: float | None = None
    threshold_mode: str = "absolute"
    threshold_percent_max: float = 40.0
    component_mode: str = "hotspotConnected"
    color: str = "#ff4df8"
    box: MprThresholdRegionBoxState = field(default_factory=MprThresholdRegionBoxState)
    stats: MprThresholdRegionStatsState | None = None
    authoritative_mask: object | None = None
    authoritative_mask_origin: object | None = None
    authoritative_geometry: object | None = None

    def __init__(
        self,
        id: str,
        *,
        enabled: bool = True,
        label: str = "",
        threshold_value: float | None = None,
        threshold_hu: float | None = None,
        upper_threshold: float | None = None,
        threshold_mode: str = "absolute",
        threshold_percent_max: float | None = None,
        threshold_percentile: float | None = None,
        component_mode: str = "hotspotConnected",
        color: str = "#ff4df8",
        box: MprThresholdRegionBoxState | None = None,
        stats: MprThresholdRegionStatsState | None = None,
    ) -> None:
        self.id = id
        self.enabled = enabled
        self.label = label
        self.threshold_value = float(
            threshold_value if threshold_value is not None else threshold_hu if threshold_hu is not None else 300.0
        )
        self.threshold_mode = threshold_mode
        self.upper_threshold = upper_threshold
        self.threshold_percent_max = float(
            threshold_percent_max
            if threshold_percent_max is not None
            else threshold_percentile if threshold_percentile is not None else 40.0
        )
        self.component_mode = str(component_mode or "hotspotConnected")
        self.color = color
        self.box = box if box is not None else MprThresholdRegionBoxState()
        self.stats = stats
        self.authoritative_mask = None
        self.authoritative_mask_origin = None
        self.authoritative_geometry = None

    @property
    def threshold_hu(self) -> float:
        return self.threshold_value

    @property
    def threshold_percentile(self) -> float:
        return self.threshold_percent_max


@dataclass
class MprVoiSphereState:
    id: str = ""
    label: str = ""
    enabled: bool = True
    center_world: Vec3 = (0.0, 0.0, 0.0)
    radius_mm: float = 10.0
    color: str = "#22d3ee"
    stats: MprVoiSphereStatsState | None = None


@dataclass(init=False)
class MprSegmentationState:
    enabled: bool = False
    client_revision: int = 0
    selected_region_id: str | None = None
    selected_voi: bool = False
    selected_voi_id: str | None = None
    threshold_regions: list[MprThresholdRegionState] = field(default_factory=list)
    voi_spheres: list[MprVoiSphereState] = field(default_factory=list)
    voi_sphere: MprVoiSphereState | None = None
    lower_value: float = 300.0
    upper_value: float = 3071.0
    intensity_context: MprIntensityContextState = field(default_factory=MprIntensityContextState)
    opacity: float = 0.45
    color: str = "#ff4df8"
    voi_box: MprSegmentationVoiBoxState | None = None
    legacy_enabled: bool = False
    # Server-only. Drags can echo the panel's previous statistics. Even
    # a PET unit refresh cannot commit a drag on the client's behalf.
    edit_in_progress: bool = field(default=False, init=False, repr=False, compare=False)
    statistics_confirmed: bool = field(default=False, init=False, repr=False, compare=False)

    def __init__(
        self,
        *,
        enabled: bool = False,
        client_revision: int = 0,
        selected_region_id: str | None = None,
        selected_voi: bool = False,
        selected_voi_id: str | None = None,
        threshold_regions: list[MprThresholdRegionState] | None = None,
        voi_spheres: list[MprVoiSphereState] | None = None,
        voi_sphere: MprVoiSphereState | None = None,
        lower_value: float | None = None,
        upper_value: float | None = None,
        lower_hu: float | None = None,
        upper_hu: float | None = None,
        intensity_context: MprIntensityContextState | None = None,
        opacity: float = 0.45,
        color: str = "#ff4df8",
        voi_box: MprSegmentationVoiBoxState | None = None,
        legacy_enabled: bool = False,
    ) -> None:
        self.enabled = enabled
        self.client_revision = client_revision
        self.selected_region_id = selected_region_id
        self.selected_voi = selected_voi
        self.selected_voi_id = selected_voi_id
        self.threshold_regions = list(threshold_regions or [])
        self.voi_spheres = list(voi_spheres or [])
        self.voi_sphere = voi_sphere
        self.lower_value = float(
            lower_value if lower_value is not None else lower_hu if lower_hu is not None else 300.0
        )
        self.upper_value = float(
            upper_value if upper_value is not None else upper_hu if upper_hu is not None else 3071.0
        )
        self.intensity_context = intensity_context or MprIntensityContextState()
        self.opacity = opacity
        self.color = color
        self.voi_box = voi_box
        self.legacy_enabled = legacy_enabled

    @property
    def lower_hu(self) -> float:
        return self.lower_value

    @property
    def upper_hu(self) -> float:
        return self.upper_value


@dataclass
class FusionRegistrationState:
    translate_row_mm: float = 0.0
    translate_col_mm: float = 0.0
    rotation_degrees: float = 0.0
    saved: bool = False


@dataclass
class MprObliquePlaneState:
    row: tuple[float, float, float]
    col: tuple[float, float, float]
    normal: tuple[float, float, float]
    is_oblique: bool = False


@dataclass
class MprFrameState:
    center: Vec3
    axis_slice: Vec3
    axis_row: Vec3
    axis_col: Vec3


@dataclass
class MprCursorRecord:
    center_world: Vec3
    reference_center_world: Vec3
    orientation_world: Mat3
    linked_to_volume_rotation: bool = False


@dataclass
class MprRotationDragRecord:
    viewport: str
    line: str
    start_cursor: MprCursorRecord
    start_pointer_angle_rad: float = 0.0
    start_line_angle_rad: float = 0.0
    start_independent_plane_normals: dict[str, Vec3] = field(default_factory=dict)


@dataclass
class NumericMprCrosshairDragRecord:
    view_id: str
    interaction_id: str
    start_revision: int
    revision: int
    source_identity: tuple
    series_ref: ReferenceType[SeriesRecord]
    owner_ref: ReferenceType[SeriesRecord]


def create_default_mpr_frame_state() -> MprFrameState:
    return MprFrameState(
        center=(0.0, 0.0, 0.0),
        axis_slice=(1.0, 0.0, 0.0),
        axis_row=(0.0, 1.0, 0.0),
        axis_col=(0.0, 0.0, 1.0),
    )


@dataclass
class ViewGroupRecord:
    group_id: str
    group_type: str
    series_id: str
    workspace_id: str = DEFAULT_WORKSPACE_ID
    secondary_series_id: str | None = None
    fusion_ct_series_id: str | None = None
    fusion_pet_series_id: str | None = None
    fusion_view_group_key: str | None = None
    fusion_initialized: bool = False
    fusion_axial_index: int = 0
    fusion_ct_pseudocolor_preset: str = "bw"
    fusion_pet_pseudocolor_preset: str = "hotiron"
    fusion_pet_pane_pseudocolor_preset: str = "bwinverse"
    fusion_mip_pseudocolor_preset: str = "bwinverse"
    fusion_pet_unit: str = "source"
    fusion_window_target: str = "ct"
    fusion_alpha: float = 0.52
    fusion_pet_window: WindowState = field(default_factory=WindowState)
    fusion_pet_control_window_max: float | None = None
    fusion_revision: int = 0
    fusion_registration: FusionRegistrationState = field(default_factory=FusionRegistrationState)
    fusion_frame_of_reference_matched: bool = True
    active_viewport: str = "mpr-ax"
    pet_unit: str = "source"
    pet_unit_label: str = "Source"
    pet_pseudocolor_preset: str = "hotiron"
    pet_control_window_max: float | None = None
    axial_index: int = 0
    coronal_index: int = 0
    sagittal_index: int = 0
    window: WindowState = field(default_factory=WindowState)
    drag_origin_window_width: float | None = None
    drag_origin_window_center: float | None = None
    drag_origin_volume_render_config: dict[str, object] | None = None
    crosshair_drag_active: bool = False
    crosshair_drag_origin_center: tuple[float, float, float] | None = None
    crosshair_drag_origin_image: tuple[float, float] | None = None
    numeric_crosshair_drag: NumericMprCrosshairDragRecord | None = None
    mpr_mip: MprMipState = field(default_factory=MprMipState)
    mpr_segmentation: MprSegmentationState = field(default_factory=MprSegmentationState)
    mpr_cursor: MprCursorRecord | None = None
    mpr_cursor_grid: tuple | None = None
    # Consumed once, after the replacement grid has actually passed validation.
    pending_mpr_reanchor: object | None = field(default=None, repr=False, compare=False)
    mpr_crosshair_angles: dict[str, tuple[float, float]] = field(default_factory=dict)
    mpr_crosshair_mode: str = "orthogonal"
    mpr_independent_plane_normals: dict[str, Vec3] = field(default_factory=dict)
    mpr_revision: int = 0
    mpr_sampling_revision: int = 0
    rotation_drag: MprRotationDragRecord | None = None
    mpr_reference_center: tuple[float, float, float] | None = None
    mpr_use_display_basis_for_cursor_offsets: bool = False
    mpr_model_rotation_world: Mat3 = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    mpr_model_rotation_pivot_world: Vec3 | None = None
    # Older viewers have no manual registration switch and send only drag events.
    fusion_manual_registration: bool | None = None
    fusion_sources_retired: bool = False
    fusion_manual_drag: tuple[str, str, str | None] | None = None


@dataclass
class ViewRecord:
    view_id: str
    series_id: str
    view_type: str
    workspace_id: str = DEFAULT_WORKSPACE_ID
    secondary_series_id: str | None = None
    fusion_pane_role: str | None = None
    pseudocolor_preset: str = "bw"
    pet_unit: str = "source"
    pet_unit_label: str = "Source"
    pet_control_window_max: float | None = None
    pending_pet_pseudocolor_preset: str | None = None
    pending_pet_unit: str | None = None
    pending_pet_window_min: float | None = None
    pending_pet_window_max: float | None = None
    pending_pet_control_window_max: float | None = None
    width: int | None = None
    height: int | None = None
    current_index: int = 0
    numeric_navigation_generation: int = 0
    # Live registrations and their queued copies share a number, not an image owner.
    source_revision: int | None = field(default=None, repr=False, compare=False)
    pin_source: bool = field(default=False, kw_only=True, repr=False, compare=False)
    uses_four_d_source: bool = field(default=False, kw_only=True, repr=False, compare=False)
    transform: ViewTransformState = field(default_factory=ViewTransformState)
    window: WindowState = field(default_factory=WindowState)
    drag: DragState = field(default_factory=DragState)
    view_group: ViewGroupRecord | None = None
    measurements: list[MeasurementRecord] = field(default_factory=list)
    fusion_drawing_frame: FusionDrawingFrame | None = field(default=None, repr=False, compare=False)
    annotations: list[AnnotationRecord] = field(default_factory=list)
    is_initialized: bool = False
    prefer_voi_lut: bool = True
    stack_window_domain: tuple[str | None, FallbackCalibration | None] | None = field(default=None, repr=False)
    relative_intensity_range: tuple[float, float] | None = None
    relative_intensity_source: str | None = None
    surface_source_range: tuple[str, float, float] | None = None
    # Private frame ID and 3x4 voxel-to-viewport matrix from the last full VTK draw.
    volume_camera: tuple[str, tuple[float, ...]] | None = field(default=None, repr=False, compare=False)

    def clear_volume_clip(self) -> None:
        self.volume_clip_mode = None
        self.volume_clip_points = ()
        self.volume_clip_rotation_quaternion = tuple(self.rotation_quaternion)
        self.transform.volume_clip_projection = None

    @property
    def zoom(self) -> float:
        return self.transform.zoom

    @zoom.setter
    def zoom(self, value: float) -> None:
        self.transform.zoom = value

    @property
    def offset_x(self) -> float:
        return self.transform.offset_x

    @offset_x.setter
    def offset_x(self, value: float) -> None:
        self.transform.offset_x = value

    @property
    def offset_y(self) -> float:
        return self.transform.offset_y

    @offset_y.setter
    def offset_y(self, value: float) -> None:
        self.transform.offset_y = value

    @property
    def rotation_quaternion(self) -> Quaternion:
        return self.transform.rotation_quaternion

    @rotation_quaternion.setter
    def rotation_quaternion(self, value: Quaternion) -> None:
        self.transform.rotation_quaternion = value

    @property
    def rotation_degrees(self) -> int:
        return self.transform.rotation_degrees

    @rotation_degrees.setter
    def rotation_degrees(self, value: int) -> None:
        self.transform.rotation_degrees = value

    @property
    def volume_preset(self) -> str:
        return self.transform.volume_preset

    @volume_preset.setter
    def volume_preset(self, value: str) -> None:
        self.transform.volume_preset = value

    @property
    def volume_render_config(self) -> dict[str, object] | None:
        return self.transform.volume_render_config

    @volume_render_config.setter
    def volume_render_config(self, value: dict[str, object] | None) -> None:
        self.transform.volume_render_config = value

    @property
    def volume_render_config_source(self) -> str:
        return self.transform.volume_render_config_source

    @volume_render_config_source.setter
    def volume_render_config_source(self, value: str) -> None:
        self.transform.volume_render_config_source = value

    @property
    def volume_render_config_token(self) -> str | None:
        return self.transform.volume_render_config_token

    @volume_render_config_token.setter
    def volume_render_config_token(self, value: str | None) -> None:
        self.transform.volume_render_config_token = value

    @property
    def render_3d_mode(self) -> str:
        return self.transform.render_3d_mode

    @render_3d_mode.setter
    def render_3d_mode(self, value: str) -> None:
        self.transform.render_3d_mode = value

    @property
    def surface_render_config(self) -> dict[str, object] | None:
        return self.transform.surface_render_config

    @surface_render_config.setter
    def surface_render_config(self, value: dict[str, object] | None) -> None:
        self.transform.surface_render_config = value

    @property
    def surface_render_config_source(self) -> str:
        return self.transform.surface_render_config_source

    @surface_render_config_source.setter
    def surface_render_config_source(self, value: str) -> None:
        self.transform.surface_render_config_source = value

    @property
    def surface_render_config_token(self) -> str | None:
        return self.transform.surface_render_config_token

    @surface_render_config_token.setter
    def surface_render_config_token(self, value: str | None) -> None:
        self.transform.surface_render_config_token = value

    @property
    def volume_remove_bed(self) -> bool:
        return self.transform.volume_remove_bed

    @volume_remove_bed.setter
    def volume_remove_bed(self, value: bool) -> None:
        self.transform.volume_remove_bed = value

    @property
    def volume_clip_mode(self) -> str | None:
        return self.transform.volume_clip_mode

    @volume_clip_mode.setter
    def volume_clip_mode(self, value: str | None) -> None:
        self.transform.volume_clip_mode = value

    @property
    def volume_clip_points(self) -> tuple[tuple[float, float], ...]:
        return self.transform.volume_clip_points

    @volume_clip_points.setter
    def volume_clip_points(self, value: tuple[tuple[float, float], ...]) -> None:
        self.transform.volume_clip_points = value

    @property
    def volume_clip_rotation_quaternion(self) -> Quaternion:
        return self.transform.volume_clip_rotation_quaternion

    @volume_clip_rotation_quaternion.setter
    def volume_clip_rotation_quaternion(self, value: Quaternion) -> None:
        self.transform.volume_clip_rotation_quaternion = value

    @property
    def hor_flip(self) -> bool:
        return self.transform.hor_flip

    @hor_flip.setter
    def hor_flip(self, value: bool) -> None:
        self.transform.hor_flip = value

    @property
    def ver_flip(self) -> bool:
        return self.transform.ver_flip

    @ver_flip.setter
    def ver_flip(self, value: bool) -> None:
        self.transform.ver_flip = value

    def _uses_fusion_pet_window(self) -> bool:
        return (
            self.view_group is not None
            and self.view_group.group_type == "fusion"
            and self.fusion_pane_role in {"fusion-pet-ax", "fusion-pet-cor-mip"}
        )

    @property
    def scalar_window(self) -> WindowState:
        return self.view_group.window if self.view_group is not None else self.window

    @property
    def window_width(self) -> float | None:
        if self._uses_fusion_pet_window():
            return self.view_group.fusion_pet_window.window_width
        if self.view_group is not None:
            return self.view_group.window.window_width
        return self.window.window_width

    @window_width.setter
    def window_width(self, value: float | None) -> None:
        if self._uses_fusion_pet_window():
            self.view_group.fusion_pet_window.window_width = value
            return
        if self.view_group is not None:
            self.view_group.window.window_width = value
            return
        self.window.window_width = value

    @property
    def window_center(self) -> float | None:
        if self._uses_fusion_pet_window():
            return self.view_group.fusion_pet_window.window_center
        if self.view_group is not None:
            return self.view_group.window.window_center
        return self.window.window_center

    @window_center.setter
    def window_center(self, value: float | None) -> None:
        if self._uses_fusion_pet_window():
            self.view_group.fusion_pet_window.window_center = value
            return
        if self.view_group is not None:
            self.view_group.window.window_center = value
            return
        self.window.window_center = value

    @property
    def drag_origin_zoom(self) -> float | None:
        return self.drag.drag_origin_zoom

    @drag_origin_zoom.setter
    def drag_origin_zoom(self, value: float | None) -> None:
        self.drag.drag_origin_zoom = value

    @property
    def drag_origin_offset_x(self) -> float | None:
        return self.drag.drag_origin_offset_x

    @drag_origin_offset_x.setter
    def drag_origin_offset_x(self, value: float | None) -> None:
        self.drag.drag_origin_offset_x = value

    @property
    def drag_origin_offset_y(self) -> float | None:
        return self.drag.drag_origin_offset_y

    @drag_origin_offset_y.setter
    def drag_origin_offset_y(self, value: float | None) -> None:
        self.drag.drag_origin_offset_y = value

    @property
    def drag_origin_rotation_quaternion(self) -> Quaternion | None:
        return self.drag.drag_origin_rotation_quaternion

    @drag_origin_rotation_quaternion.setter
    def drag_origin_rotation_quaternion(self, value: Quaternion | None) -> None:
        self.drag.drag_origin_rotation_quaternion = value

    @property
    def drag_origin_arcball_x(self) -> float | None:
        return self.drag.drag_origin_arcball_x

    @drag_origin_arcball_x.setter
    def drag_origin_arcball_x(self, value: float | None) -> None:
        self.drag.drag_origin_arcball_x = value

    @property
    def drag_origin_arcball_y(self) -> float | None:
        return self.drag.drag_origin_arcball_y

    @drag_origin_arcball_y.setter
    def drag_origin_arcball_y(self, value: float | None) -> None:
        self.drag.drag_origin_arcball_y = value

    @property
    def drag_origin_arcball_z(self) -> float | None:
        return self.drag.drag_origin_arcball_z

    @drag_origin_arcball_z.setter
    def drag_origin_arcball_z(self, value: float | None) -> None:
        self.drag.drag_origin_arcball_z = value

    @property
    def drag_origin_window_width(self) -> float | None:
        if self.view_group is not None:
            return self.view_group.drag_origin_window_width
        return self.drag.drag_origin_window_width

    @drag_origin_window_width.setter
    def drag_origin_window_width(self, value: float | None) -> None:
        if value is None:
            self.drag.drag_origin_prefer_voi_lut = None
        if self.view_group is not None:
            self.view_group.drag_origin_window_width = value
            return
        self.drag.drag_origin_window_width = value

    @property
    def drag_origin_window_center(self) -> float | None:
        if self.view_group is not None:
            return self.view_group.drag_origin_window_center
        return self.drag.drag_origin_window_center

    @drag_origin_window_center.setter
    def drag_origin_window_center(self, value: float | None) -> None:
        if self.view_group is not None:
            self.view_group.drag_origin_window_center = value
            return
        self.drag.drag_origin_window_center = value

    @property
    def drag_origin_volume_render_config(self) -> dict[str, object] | None:
        return self.drag.drag_origin_volume_render_config

    @drag_origin_volume_render_config.setter
    def drag_origin_volume_render_config(self, value: dict[str, object] | None) -> None:
        self.drag.drag_origin_volume_render_config = value

    @property
    def mpr_active_viewport(self) -> str:
        return self.view_group.active_viewport if self.view_group is not None else "mpr-ax"

    @mpr_active_viewport.setter
    def mpr_active_viewport(self, value: str) -> None:
        if self.view_group is not None:
            self.view_group.active_viewport = value

    @property
    def mpr_axial_index(self) -> int:
        return self.view_group.axial_index if self.view_group is not None else 0

    @mpr_axial_index.setter
    def mpr_axial_index(self, value: int) -> None:
        if self.view_group is not None:
            self.view_group.axial_index = value
            self.view_group.mpr_cursor = None

    @property
    def mpr_coronal_index(self) -> int:
        return self.view_group.coronal_index if self.view_group is not None else 0

    @mpr_coronal_index.setter
    def mpr_coronal_index(self, value: int) -> None:
        if self.view_group is not None:
            self.view_group.coronal_index = value
            self.view_group.mpr_cursor = None

    @property
    def mpr_sagittal_index(self) -> int:
        return self.view_group.sagittal_index if self.view_group is not None else 0

    @mpr_sagittal_index.setter
    def mpr_sagittal_index(self, value: int) -> None:
        if self.view_group is not None:
            self.view_group.sagittal_index = value
            self.view_group.mpr_cursor = None

    @property
    def mpr_crosshair_drag_active(self) -> bool:
        return self.view_group.crosshair_drag_active if self.view_group is not None else False

    @mpr_crosshair_drag_active.setter
    def mpr_crosshair_drag_active(self, value: bool) -> None:
        if self.view_group is not None:
            self.view_group.crosshair_drag_active = value

    @property
    def mpr_mip(self) -> MprMipState:
        if self.view_group is not None:
            return self.view_group.mpr_mip
        return MprMipState()

    @property
    def mpr_segmentation(self) -> MprSegmentationState:
        if self.view_group is not None:
            return self.view_group.mpr_segmentation
        return MprSegmentationState()
