from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, Field, FiniteFloat, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from app.schemas.dicom import CornerInfoPayload
from app.schemas.mtf_sensitivity import MtfSensitivityRow
from app.schemas.segmentation import MaskPlaneReference


ViewType = Literal[
    "Stack",
    "MPR",
    "3D",
    "PET",
    "AX",
    "COR",
    "SAG",
    "FusionCTAxial",
    "FusionPETAxial",
    "FusionOverlayAxial",
    "FusionPETCoronalMip",
]
ImageFormat = Literal["png", "jpeg", "webp"]
VIEW_IMAGE_FORMATS = {"png", "jpeg", "webp"}


def normalize_image_format(value: Any, default: ImageFormat = "webp") -> ImageFormat:
    text = str(value or default).strip().lower()
    if text == "jpg":
        text = "jpeg"
    if text in VIEW_IMAGE_FORMATS:
        return cast(ImageFormat, text)
    return default
ExportFormat = Literal["png", "dicom", "dicom-sr", "dicom-gsps"]
FusionRegistrationExportMode = Literal["newDicom", "br"]
ViewSetSizeOperationType = Literal["setSize"]
ViewOperationType = Literal["scroll", "crosshair", "pan", "zoom", "window", "pseudocolor", "transform2d", "rotate3d", "reset", "volumePreset", "volumeConfig", "render3dMode", "surfaceConfig", "volumeRenderOptions", "volumeClip", "mprMipConfig", "mprSegmentation", "mprOblique", "mprCrosshairMode", "mprStateSync", "measurement", "annotation", "fusionRegistration", "fusionConfig", "petConfig"]
ViewActionType = Literal["start", "move", "end", "delete"]
VolumeBlendMode = Literal["composite", "mip"]
VolumeInterpolationMode = Literal["nearest", "linear", "cubic"]
Render3DMode = Literal["volume", "surface"]
VolumeClipMode = Literal["inside", "outside"]
MprMipAlgorithm = Literal["maximum", "minimum", "average", "sum"]
MprCrosshairLine = Literal["horizontal", "vertical"]
MprCrosshairMode = Literal["orthogonal", "double-oblique"]


class ViewCreateRequest(BaseModel):
    series_id: str = Field(alias="seriesId", description="Registered series ID to view.")
    view_type: ViewType = Field(alias="viewType", description="Requested view type: Stack, MPR, 3D, or a concrete MPR viewport.")
    secondary_series_id: str | None = Field(
        default=None,
        alias="secondarySeriesId",
        description="Optional second series ID for paired views such as PET/CT fusion.",
    )
    fusion_pane_role: str | None = Field(
        default=None,
        alias="fusionPaneRole",
        description="Optional frontend pane role for PET/CT fusion routing.",
    )
    view_group_key: str | None = Field(
        default=None,
        alias="viewGroupKey",
        description="Optional key for sharing MPR or fusion state across related views.",
    )
    four_d_phase_index: int | None = Field(
        default=None,
        alias="fourDPhaseIndex",
        description="Optional 4D phase index represented by this view.",
    )
    four_d_source_series_id: str | None = Field(default=None, alias="fourDSourceSeriesId",
        description="Registered manifest root in this workspace for an MPR phase view.")
    expected_stable_phase_key: str | None = Field(default=None, alias="expectedStablePhaseKey",
        description="Manifest key hint; used only if independently verified for this member.")

    model_config = {"populate_by_name": True}


class ViewCreateResponse(BaseModel):
    view_id: str = Field(alias="viewId")

    model_config = {"populate_by_name": True}


class ViewCloseRequest(BaseModel):
    view_id: str = Field(alias="viewId")

    model_config = {"populate_by_name": True}


class OperationAcceptedResponse(BaseModel):
    success: bool = True
    message: str
    view_id: str = Field(alias="viewId")

    model_config = {"populate_by_name": True}


class ViewSize(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class ViewSetSizeRequest(BaseModel):
    op_type: ViewSetSizeOperationType = Field(alias="opType", description="Operation name, always setSize for this endpoint.")
    size: ViewSize = Field(description="Current frontend viewport size in CSS pixels.")
    view_id: str = Field(alias="viewId", description="Server-side view ID returned by /view/create.")
    image_format: ImageFormat = Field(default="webp", alias="imageFormat")

    @field_validator("image_format", mode="before")
    @classmethod
    def _normalize_image_format(cls, value: Any) -> ImageFormat:
        return normalize_image_format(value)

    model_config = {"populate_by_name": True}


class SliceInfo(BaseModel):
    current: int
    total: int


class WindowInfo(BaseModel):
    ww: float | None = None
    wl: float | None = None


class ViewColorInfo(BaseModel):
    pseudocolor_preset: str = Field(alias="pseudocolorPreset")

    model_config = {"populate_by_name": True}


class MprCrosshairInfo(BaseModel):
    center_x: float = Field(alias="centerX")
    center_y: float = Field(alias="centerY")
    hit_radius: float = Field(alias="hitRadius")
    horizontal_position: float | None = Field(default=None, alias="horizontalPosition")
    vertical_position: float | None = Field(default=None, alias="verticalPosition")
    horizontal_angle_rad: float | None = Field(default=None, alias="horizontalAngleRad")
    vertical_angle_rad: float | None = Field(default=None, alias="verticalAngleRad")
    horizontal_slab_offset_x: float | None = Field(default=None, alias="horizontalSlabOffsetX")
    horizontal_slab_offset_y: float | None = Field(default=None, alias="horizontalSlabOffsetY")
    vertical_slab_offset_x: float | None = Field(default=None, alias="verticalSlabOffsetX")
    vertical_slab_offset_y: float | None = Field(default=None, alias="verticalSlabOffsetY")

    model_config = {"populate_by_name": True}


class MprFrameInfo(BaseModel):
    center: tuple[float, float, float]
    axis_slice: tuple[float, float, float] = Field(alias="axisSlice")
    axis_row: tuple[float, float, float] = Field(alias="axisRow")
    axis_col: tuple[float, float, float] = Field(alias="axisCol")

    model_config = {"populate_by_name": True}


class MprCursorInfo(BaseModel):
    center_world: tuple[float, float, float] = Field(alias="centerWorld")
    reference_center_world: tuple[float, float, float] = Field(alias="referenceCenterWorld")
    orientation_world: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ] = Field(alias="orientationWorld")
    linked_to_volume_rotation: bool = Field(default=False, alias="linkedToVolumeRotation")

    model_config = {"populate_by_name": True}


class MprPlaneInfo(BaseModel):
    viewport: str
    center_world: tuple[float, float, float] = Field(alias="centerWorld")
    cursor_center_world: tuple[float, float, float] = Field(alias="cursorCenterWorld")
    row_world: tuple[float, float, float] = Field(alias="rowWorld")
    col_world: tuple[float, float, float] = Field(alias="colWorld")
    normal_world: tuple[float, float, float] = Field(alias="normalWorld")
    pixel_spacing_row_mm: float = Field(alias="pixelSpacingRowMm")
    pixel_spacing_col_mm: float = Field(alias="pixelSpacingColMm")
    pixel_spacing_normal_mm: float = Field(default=1.0, alias="pixelSpacingNormalMm")
    output_shape: tuple[int, int] = Field(alias="outputShape")
    row: tuple[float, float, float]
    col: tuple[float, float, float]
    normal: tuple[float, float, float]
    image_to_canvas_matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ] | None = Field(default=None, alias="imageToCanvasMatrix")
    is_oblique: bool = Field(alias="isOblique")

    model_config = {"populate_by_name": True}


class ViewExportPointPayload(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class ExportMeasurementQuantity(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    value: FiniteFloat
    unit: str = Field(max_length=64)


class ViewExportMeasurementOverlayPayload(BaseModel):
    measurement_id: str = Field(alias="measurementId")
    tool_type: str = Field(alias="toolType")
    points: list[ViewExportPointPayload]
    label_lines: list[str] = Field(alias="labelLines", default_factory=list)
    graphic_points: list[tuple[FiniteFloat, FiniteFloat]] | None = Field(default=None, alias="graphicPoints", max_length=10001)
    patient_points: list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]] | None = Field(default=None, alias="patientPoints", max_length=10001)
    frame_of_reference_uid: str | None = Field(default=None, alias="frameOfReferenceUid")
    quantities: list[ExportMeasurementQuantity] | None = Field(default=None, max_length=32)

    model_config = {"populate_by_name": True}


class ViewExportAnnotationOverlayPayload(BaseModel):
    annotation_id: str = Field(alias="annotationId")
    tool_type: str = Field(alias="toolType")
    points: list[ViewExportPointPayload]
    text: str = ""
    color: str = "#ffd166"
    size: str = "md"
    graphic_points: list[tuple[FiniteFloat, FiniteFloat]] | None = Field(default=None, alias="graphicPoints", max_length=10001)

    model_config = {"populate_by_name": True}


class ViewExportOverlaysPayload(BaseModel):
    annotations: list[ViewExportAnnotationOverlayPayload] = Field(default_factory=list)
    measurements: list[ViewExportMeasurementOverlayPayload] = Field(default_factory=list)
    corner_info: CornerInfoPayload | None = Field(default=None, alias="cornerInfo")
    corner_info_frame_token: str | None = Field(
        default=None, alias="cornerInfoFrameToken", min_length=1, max_length=128,
        description="Source token captured with the presented corner display strings, before export.",
    )

    model_config = {"populate_by_name": True}


class NumericExportMeasurement(BaseModel):
    measurement_id: str = Field(alias="measurementId", min_length=1, max_length=128)
    tool_type: str = Field(alias="toolType", max_length=64)
    layer: Literal["image", "ct", "pet"]
    pixel_points: list[tuple[FiniteFloat, FiniteFloat]] = Field(alias="pixelPoints", min_length=1, max_length=10001)
    label_lines: list[str] = Field(alias="labelLines", max_length=32)
    quantities: list[ExportMeasurementQuantity] = Field(default_factory=list, max_length=32)
    model_config = {"populate_by_name": True}


class NumericExportAnnotation(BaseModel):
    annotation_id: str = Field(alias="annotationId", min_length=1, max_length=128)
    tool_type: str = Field(alias="toolType", max_length=64)
    text: str = Field(default="", max_length=4096)
    color: str = Field(default="#ffd166", max_length=32)
    size: str = Field(default="md", max_length=16)
    pixel_points: list[tuple[FiniteFloat, FiniteFloat]] = Field(alias="pixelPoints", min_length=1, max_length=10001)
    model_config = {"populate_by_name": True}


class NumericExportLayerDisplay(BaseModel):
    window_function: Literal["LINEAR", "LINEAR_EXACT", "SIGMOID", "LUT"] = Field(default="LINEAR_EXACT", alias="windowFunction")
    width: FiniteFloat = Field(gt=0)
    center: FiniteFloat
    scale: FiniteFloat = Field(gt=0)
    offset: FiniteFloat
    preset: str
    invert: bool


class NumericExportTransform(BaseModel):
    zoom: FiniteFloat = Field(gt=0)
    pan: tuple[FiniteFloat, FiniteFloat]
    rotation: FiniteFloat
    flip_x: bool = Field(alias="flipX")
    flip_y: bool = Field(alias="flipY")


class NumericExportDisplay(BaseModel):
    layers: dict[str, NumericExportLayerDisplay]
    transform: NumericExportTransform


class NumericViewExportSnapshot(BaseModel):
    protocol: Literal["slice-v1"] = "slice-v1"
    frame_id: str = Field(alias="frameId", min_length=1, max_length=128)
    data_version: str = Field(alias="dataVersion", min_length=1, max_length=4096)
    slice_index: int | None = Field(default=None, alias="sliceIndex", ge=0)
    expected_mpr_revision: int | None = Field(default=None, alias="expectedMprRevision", ge=0)
    width: int = Field(ge=1, le=8192)
    height: int = Field(ge=1, le=8192)
    image_png: str | None = Field(default=None, alias="imagePng", min_length=1, max_length=24 * 1024 * 1024)
    measurements: list[NumericExportMeasurement] = Field(default_factory=list, max_length=1000)
    annotations: list[NumericExportAnnotation] = Field(default_factory=list, max_length=1000)
    display: NumericExportDisplay | None = None
    screen_to_pixel: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] | None = Field(default=None, alias="screenToPixel")

    model_config = {"populate_by_name": True}


GuideCoordinate = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0, le=1)]
GuideExtent = Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0, le=1)]


class PngGuidePoint(BaseModel):
    x: GuideCoordinate
    y: GuideCoordinate
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$", max_length=7)
    model_config = {"extra": "forbid"}


class PngGuideLabel(PngGuidePoint):
    """Center in bitmap coordinates; font size as a fraction of bitmap height."""
    text: str = Field(min_length=1, max_length=32)
    font_size: GuideExtent = Field(alias="fontSize")

    @field_validator("text")
    @classmethod
    def printable_single_line(cls, value: str) -> str:
        if not value.strip() or any(not c.isprintable() and c not in "\u00a0\u202f" for c in value):
            raise ValueError("Guide text must be a nonblank, printable single line")
        return value


class PngGuideRect(PngGuidePoint):
    """Normalized top-left corner and extent of one calibrated mark."""
    width: GuideExtent
    height: GuideExtent

    @model_validator(mode="after")
    def inside_bitmap(self):
        if self.x + self.width > 1 + 1e-9 or self.y + self.height > 1 + 1e-9:
            raise ValueError("Scale marks must fit within the captured bitmap")
        return self


class PngGuideScale(BaseModel):
    label: PngGuideLabel
    marks: list[PngGuideRect] = Field(min_length=1, max_length=12)
    model_config = {"extra": "forbid"}


class PngGuides(BaseModel):
    frame_token: str | None = Field(default=None, alias="frameToken", min_length=1, max_length=128)
    directions: list[PngGuideLabel] = Field(default_factory=list, max_length=4)
    scale: PngGuideScale | None = None
    model_config = {"extra": "forbid"}


class ViewExportRequest(BaseModel):
    png_guides: PngGuides | None = Field(
        default=None, alias="pngGuides", description="Captured PNG directions and scale; frozen stills require their matching frameToken.",
    )
    png_long_edge: Annotated[int, Field(strict=True, ge=512, le=8192)] | None = Field(
        default=None, alias="pngLongEdge",
        description="Final PNG long edge in pixels; omit or pass null for the native composed raster.",
    )
    export_frame_token: Annotated[str, Field(min_length=1, max_length=128)] | SkipJsonSchema[None] = Field(
        default=None, alias="exportFrameToken",
        description="Opaque token of a presented legacy lossless still. PNG only; omit for legacy live export.",
    )
    view_id: str = Field(alias="viewId", description="Server-side view ID to render for export.")
    export_format: ExportFormat = Field(alias="exportFormat", description="Export container format: png, dicom, dicom-sr, or dicom-gsps.")
    client_snapshot: NumericViewExportSnapshot | None = Field(default=None, alias="clientSnapshot")
    overlays: ViewExportOverlaysPayload = Field(
        default_factory=ViewExportOverlaysPayload,
        description="Frontend overlay geometry to burn into the exported image.",
    )
    overlay_mode: str | None = Field(default=None, alias="overlayMode", description="Reserved overlay rendering mode.")
    preserve_source_dicom: bool = Field(
        default=True,
        alias="preserveSourceDicom",
        description="When possible, copy patient/study metadata into Secondary Capture exports.",
    )

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def validate_frame_source(self):
        if self.png_guides is not None and (
            self.export_format != "png" or (self.client_snapshot is None and self.export_frame_token is None)
        ):
            raise ValueError("pngGuides requires a numeric snapshot or a frozen PNG still")
        if self.png_long_edge is not None and self.export_format != "png":
            raise ValueError("pngLongEdge is only valid for PNG export")
        if "export_frame_token" in self.model_fields_set and (
            not self.export_frame_token or self.export_format != "png" or self.client_snapshot is not None
        ):
            raise ValueError("exportFrameToken requires a token and a PNG export without clientSnapshot")
        if self.overlays.corner_info_frame_token is not None and (
            self.export_frame_token is None or self.overlays.corner_info is None
        ):
            raise ValueError("cornerInfoFrameToken requires exportFrameToken and cornerInfo")
        return self


class FusionRegistrationExportRequest(BaseModel):
    view_id: str = Field(alias="viewId", description="Overlay fusion view ID whose registration state should be exported.")
    mode: FusionRegistrationExportMode = Field(description="Registration export mode: new derived DICOM series or .br sidecar.")
    series_description: str | None = Field(default=None, alias="seriesDescription")
    output_directory: str = Field(alias="outputDirectory")

    model_config = {"populate_by_name": True}


class FusionRegistrationArtifactExportRequest(BaseModel):
    view_id: str = Field(alias="viewId", description="Overlay fusion view ID whose registration state should be exported.")
    mode: FusionRegistrationExportMode = Field(description="Registration export mode: new derived DICOM series zip or .br sidecar.")
    series_description: str | None = Field(default=None, alias="seriesDescription")

    model_config = {"populate_by_name": True}


class FusionRegistrationExportResponse(BaseModel):
    mode: FusionRegistrationExportMode
    directory_path: str = Field(alias="directoryPath")
    file_path: str | None = Field(default=None, alias="filePath")
    file_count: int = Field(alias="fileCount")
    series_description: str = Field(alias="seriesDescription")
    pet_unit: str = Field(alias="petUnit")
    pet_unit_label: str = Field(alias="petUnitLabel")

    model_config = {"populate_by_name": True}


class ScaleBarInfo(BaseModel):
    length_norm: float = Field(alias="lengthNorm")
    label: str

    model_config = {"populate_by_name": True}


class OrientationInfo(BaseModel):
    top: str | None = None
    right: str | None = None
    bottom: str | None = None
    left: str | None = None
    volume_quaternion: tuple[float, float, float, float] | None = Field(default=None, alias="volumeQuaternion")

    model_config = {"populate_by_name": True}


class VolumeLayerConfig(BaseModel):
    key: str
    label: str
    enabled: bool = True
    ww: float
    wl: float
    opacity: float = Field(ge=0.0, le=1.0)
    color_start: str = Field(alias="colorStart")
    color_end: str = Field(alias="colorEnd")

    model_config = {"populate_by_name": True}


class VolumeLightingConfig(BaseModel):
    shading: bool = True
    interpolation: VolumeInterpolationMode = "linear"
    ambient: float = Field(default=0.18, ge=0.0, le=1.0)
    diffuse: float = Field(default=0.82, ge=0.0, le=1.0)
    specular: float = Field(default=0.12, ge=0.0, le=1.0)
    roughness: float = Field(default=0.85, ge=0.0, le=1.0)

    model_config = {"populate_by_name": True}


class VolumeRenderConfig(BaseModel):
    preset: str
    blend_mode: VolumeBlendMode = Field(alias="blendMode")
    layers: list[VolumeLayerConfig]
    lighting: VolumeLightingConfig = Field(default_factory=VolumeLightingConfig)

    model_config = {"populate_by_name": True}


class SurfaceRenderConfig(BaseModel):
    preset: str = "bone"
    iso_value: float = Field(default=240.0, ge=-2000.0, le=4000.0, alias="isoValue")
    smoothing: float = Field(default=0.28, ge=0.0, le=1.0)
    decimation: float = Field(default=0.18, ge=0.0, le=0.9)
    color: str = "#f3eadb"
    ambient: float = Field(default=0.2, ge=0.0, le=1.0)
    diffuse: float = Field(default=0.76, ge=0.0, le=1.0)
    specular: float = Field(default=0.36, ge=0.0, le=1.0)
    roughness: float = Field(default=0.34, ge=0.0, le=1.0)

    model_config = {"populate_by_name": True}


class VolumeClipPointPayload(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class VolumeClipState(BaseModel):
    mode: VolumeClipMode
    points: list[VolumeClipPointPayload] = Field(default_factory=list)

    model_config = {"populate_by_name": True}


class VolumeRenderOptions(BaseModel):
    remove_bed: bool = Field(default=False, alias="removeBed")
    clip: VolumeClipState | None = None

    model_config = {"populate_by_name": True}


class ViewTransformPayload(BaseModel):
    rotation_degrees: int = Field(default=0, alias="rotationDegrees")
    hor_flip: bool = Field(default=False, alias="horFlip")
    ver_flip: bool = Field(default=False, alias="verFlip")
    zoom: float = 1.0
    offset_x: float = Field(default=0.0, alias="offsetX")
    offset_y: float = Field(default=0.0, alias="offsetY")

    model_config = {"populate_by_name": True}


class MprMipViewportConfig(BaseModel):
    thickness: int = Field(default=10, ge=0, le=100)


class MprMipConfig(BaseModel):
    enabled: bool = False
    algorithm: MprMipAlgorithm = "maximum"
    viewports: dict[str, MprMipViewportConfig] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class MprSegmentationVoiBox(BaseModel):
    x_min: float = Field(default=0.0, ge=0.0, le=1.0, alias="xMin")
    x_max: float = Field(default=1.0, ge=0.0, le=1.0, alias="xMax")
    y_min: float = Field(default=0.0, ge=0.0, le=1.0, alias="yMin")
    y_max: float = Field(default=1.0, ge=0.0, le=1.0, alias="yMax")
    z_min: float = Field(default=0.0, ge=0.0, le=1.0, alias="zMin")
    z_max: float = Field(default=1.0, ge=0.0, le=1.0, alias="zMax")

    model_config = {"populate_by_name": True}


class MprIntensityContext(BaseModel):
    modality: str = "CT"
    value_type: str = Field(default="HU", alias="valueType")
    unit: str = "HU"
    label: str = "HU"
    quantitative: bool = True
    warnings: list[str] = Field(default_factory=list)

    model_config = {"populate_by_name": True}


class MprThresholdRegionStats(BaseModel):
    status: Literal["ready", "empty", "error"] = "ready"
    message: str | None = None
    value_mean: float | None = Field(default=None, alias="valueMean")
    value_min: float | None = Field(default=None, alias="valueMin")
    value_max: float | None = Field(default=None, alias="valueMax")
    value_std_dev: float | None = Field(default=None, alias="valueStdDev")
    hu_mean: float | None = Field(default=None, alias="huMean")
    hu_min: float | None = Field(default=None, alias="huMin")
    hu_max: float | None = Field(default=None, alias="huMax")
    hu_std_dev: float | None = Field(default=None, alias="huStdDev")
    volume_cm3: float = Field(default=0.0, ge=0.0, alias="volumeCm3")
    sample_count: int = Field(default=0, ge=0, alias="sampleCount")
    effective_threshold_hu: float | None = Field(default=None, alias="effectiveThresholdHu")
    effective_threshold_value: float | None = Field(default=None, alias="effectiveThresholdValue")
    intensity_context: MprIntensityContext = Field(
        default_factory=MprIntensityContext,
        alias="intensityContext",
    )
    uptake_peak: float | None = Field(default=None, alias="uptakePeak")
    uptake_peak_reason: str | None = Field(default=None, alias="uptakePeakReason")
    mtv_cm3: float | None = Field(default=None, ge=0.0, alias="mtvCm3")
    tlg: float | None = None
    tlg_available: bool = Field(default=False, alias="tlgAvailable")
    tlg_reason: str | None = Field(default=None, alias="tlgReason")

    model_config = {"populate_by_name": True}


class MprThresholdRegionBox(BaseModel):
    center_world: tuple[float, float, float] = Field(alias="centerWorld")
    row_world: tuple[float, float, float] = Field(alias="rowWorld")
    col_world: tuple[float, float, float] = Field(alias="colWorld")
    normal_world: tuple[float, float, float] = Field(alias="normalWorld")
    width_mm: float = Field(default=1.0, gt=0.0, alias="widthMm")
    height_mm: float = Field(default=1.0, gt=0.0, alias="heightMm")
    depth_mm: float = Field(default=1.0, gt=0.0, alias="depthMm")
    source_viewport: str = Field(default="mpr-ax", alias="sourceViewport")

    model_config = {"populate_by_name": True}


class MprThresholdRegion(BaseModel):
    id: str
    enabled: bool = True
    label: str = ""
    threshold_value: float | None = Field(default=None, alias="thresholdValue")
    threshold_hu: float | None = Field(default=300.0, alias="thresholdHu")
    threshold_mode: str = Field(default="absolute", alias="thresholdMode")
    threshold_percent_max: float | None = Field(default=None, ge=0.0, le=100.0, alias="thresholdPercentMax")
    threshold_percentile: float = Field(default=80.0, ge=0.0, le=100.0, alias="thresholdPercentile")
    component_mode: Literal["all", "hotspotConnected"] = Field(
        default="hotspotConnected",
        alias="componentMode",
    )
    color: str = "#ff4df8"
    box: MprThresholdRegionBox
    stats: MprThresholdRegionStats | None = None

    model_config = {"populate_by_name": True}


class MprVoiSphereStats(BaseModel):
    value_mean: float | None = Field(default=None, alias="valueMean")
    value_min: float | None = Field(default=None, alias="valueMin")
    value_max: float | None = Field(default=None, alias="valueMax")
    value_std_dev: float | None = Field(default=None, alias="valueStdDev")
    hu_mean: float | None = Field(default=None, alias="huMean")
    hu_min: float | None = Field(default=None, alias="huMin")
    hu_max: float | None = Field(default=None, alias="huMax")
    hu_std_dev: float | None = Field(default=None, alias="huStdDev")
    volume_cm3: float = Field(default=0.0, ge=0.0, alias="volumeCm3")
    sample_count: int = Field(default=0, ge=0, alias="sampleCount")
    intensity_context: MprIntensityContext = Field(
        default_factory=MprIntensityContext,
        alias="intensityContext",
    )

    model_config = {"populate_by_name": True}


class MprVoiSphere(BaseModel):
    id: str | None = None
    label: str = ""
    enabled: bool = True
    center_world: tuple[float, float, float] = Field(alias="centerWorld")
    radius_mm: float = Field(default=10.0, gt=0.0, alias="radiusMm")
    color: str = "#22d3ee"
    stats: MprVoiSphereStats | None = None

    model_config = {"populate_by_name": True}


class MprSegmentationConfig(BaseModel):
    enabled: bool = False
    client_revision: int = Field(default=0, ge=0, alias="clientRevision")
    selected_region_id: str | None = Field(default=None, alias="selectedRegionId")
    selected_voi: bool = Field(default=False, alias="selectedVoi")
    selected_voi_id: str | None = Field(default=None, alias="selectedVoiId")
    threshold_regions: list[MprThresholdRegion] = Field(default_factory=list, alias="thresholdRegions")
    voi_spheres: list[MprVoiSphere] = Field(default_factory=list, alias="voiSpheres")
    voi_sphere: MprVoiSphere | None = Field(default=None, alias="voiSphere")
    lower_value: float | None = Field(default=None, alias="lowerValue")
    upper_value: float | None = Field(default=None, alias="upperValue")
    lower_hu: float | None = Field(default=None, alias="lowerHu")
    upper_hu: float | None = Field(default=None, alias="upperHu")
    intensity_context: MprIntensityContext = Field(
        default_factory=MprIntensityContext,
        alias="intensityContext",
    )
    opacity: float = Field(default=0.45, ge=0.0, le=1.0)
    color: str = "#ff4df8"
    voi_box: MprSegmentationVoiBox | None = Field(default=None, alias="voiBox")

    model_config = {"populate_by_name": True}


class MprSegmentationOverlayRect(BaseModel):
    x_min: float = Field(default=0.0, ge=0.0, le=1.0, alias="xMin")
    y_min: float = Field(default=0.0, ge=0.0, le=1.0, alias="yMin")
    x_max: float = Field(default=1.0, ge=0.0, le=1.0, alias="xMax")
    y_max: float = Field(default=1.0, ge=0.0, le=1.0, alias="yMax")

    model_config = {"populate_by_name": True}


class MprSegmentationOverlaySamples(BaseModel):
    points: list[float] = Field(default_factory=list)
    total_count: int = Field(default=0, ge=0, alias="totalCount")
    sampled_count: int = Field(default=0, ge=0, alias="sampledCount")

    model_config = {"populate_by_name": True}


class MprSegmentationOverlayPoint(BaseModel):
    x: float
    y: float


class MprSegmentationOverlayWorldPoint(BaseModel):
    x: float
    y: float
    z: float


class MprSegmentationOverlayRegion(BaseModel):
    region_id: str = Field(alias="regionId")
    visible: bool = False
    rect: MprSegmentationOverlayRect | None = None
    display_box: MprThresholdRegionBox | None = Field(default=None, alias="displayBox")
    guide_points: list[MprSegmentationOverlayPoint] = Field(default_factory=list, alias="guidePoints")
    guide_world_points: list[MprSegmentationOverlayWorldPoint] = Field(default_factory=list, alias="guideWorldPoints")
    contour_world_points: list[list[MprSegmentationOverlayWorldPoint]] = Field(
        default_factory=list,
        alias="contourWorldPoints",
    )
    guide_authoritative: bool = Field(default=False, alias="guideAuthoritative")
    guide_intersects_plane: bool = Field(default=True, alias="guideIntersectsPlane")
    sample_revision: int = Field(default=0, ge=0, alias="sampleRevision")
    samples: MprSegmentationOverlaySamples | None = None

    model_config = {"populate_by_name": True}


class MprSegmentationOverlay(BaseModel):
    regions: list[MprSegmentationOverlayRegion] = Field(default_factory=list)

    model_config = {"populate_by_name": True}


class FusionRegistrationInfo(BaseModel):
    translate_row_mm: float = Field(default=0.0, alias="translateRowMm")
    translate_col_mm: float = Field(default=0.0, alias="translateColMm")
    rotation_degrees: float = Field(default=0.0, alias="rotationDegrees")
    saved: bool = False

    model_config = {"populate_by_name": True}


class FusionInfo(BaseModel):
    pane_role: str = Field(alias="paneRole")
    ct_series_id: str = Field(alias="ctSeriesId")
    pet_series_id: str = Field(alias="petSeriesId")
    pet_pseudocolor_preset: str = Field(alias="petPseudocolorPreset")
    ct_pseudocolor_preset: str = Field(default="bw", alias="ctPseudocolorPreset")
    pet_pane_pseudocolor_preset: str = Field(default="bwinverse", alias="petPanePseudocolorPreset")
    mip_pseudocolor_preset: str = Field(default="bwinverse", alias="mipPseudocolorPreset")
    pet_unit: str = Field(default="source", alias="petUnit")
    pet_unit_label: str = Field(default="Source", alias="petUnitLabel")
    pet_window_min: float | None = Field(default=None, alias="petWindowMin")
    pet_window_max: float | None = Field(default=None, alias="petWindowMax")
    fusion_window_target: Literal["ct", "pet"] = Field(default="ct", alias="fusionWindowTarget")
    frame_of_reference_matched: bool = Field(default=True, alias="frameOfReferenceMatched")
    alpha: float
    revision: int
    registration: FusionRegistrationInfo

    model_config = {"populate_by_name": True}


class FusionCompositeLayerInfo(BaseModel):
    key: str
    role: str
    image_format: str = Field(default="webp", alias="imageFormat")

    model_config = {"populate_by_name": True}


class FusionCompositeInfo(BaseModel):
    mode: str = "ctPetLayers"
    revision: int
    alpha: float
    registration: FusionRegistrationInfo
    width: int
    height: int
    layers: list[FusionCompositeLayerInfo]
    primary_image_unchanged: bool = Field(default=False, alias="primaryImageUnchanged")

    model_config = {"populate_by_name": True}


class PetUnitAvailability(BaseModel):
    unit: str
    label: str
    available: bool
    reason: str | None = None
    provenance: str | None = None
    scale: float | None = None
    offset: float | None = None
    auto_window_min: float | None = Field(default=None, alias="autoWindowMin")
    auto_window_max: float | None = Field(default=None, alias="autoWindowMax")
    control_window_max: float | None = Field(default=None, alias="controlWindowMax")

    model_config = {"populate_by_name": True}


class PetInfo(BaseModel):
    series_id: str = Field(alias="seriesId")
    source_unit: str = Field(default="UNKNOWN", alias="sourceUnit")
    source_unit_label: str = Field(default="stored value", alias="sourceUnitLabel")
    pet_unit: str = Field(default="source", alias="petUnit")
    pet_unit_label: str = Field(default="Source", alias="petUnitLabel")
    unit_options: list[PetUnitAvailability] = Field(default_factory=list, alias="unitOptions")
    quantitative: bool = False
    quantification_status: Literal[
        "valid",
        "degraded",
        "unsupported",
        "quantitative",
        "source-only",
        "warning",
    ] = Field(
        default="unsupported",
        alias="quantificationStatus",
    )
    dicom_units: str | None = Field(default=None, alias="dicomUnits")
    dicom_suv_type: str | None = Field(default=None, alias="dicomSuvType")
    mapping_provenance: str | None = Field(default=None, alias="mappingProvenance")
    support_status: Literal["static-supported", "unsupported"] = Field(
        default="static-supported",
        alias="supportStatus",
    )
    support_reason: str | None = Field(default=None, alias="supportReason")
    photometric_interpretation: str | None = Field(default=None, alias="photometricInterpretation")
    warnings: list[str] = Field(default_factory=list)
    pet_window_min: float | None = Field(default=None, alias="petWindowMin")
    pet_window_max: float | None = Field(default=None, alias="petWindowMax")
    auto_window_min: float | None = Field(default=None, alias="autoWindowMin")
    auto_window_max: float | None = Field(default=None, alias="autoWindowMax")
    control_window_max: float | None = Field(default=None, alias="controlWindowMax")
    range_is_auto_suggestion: bool = Field(default=False, alias="rangeIsAutoSuggestion")
    pseudocolor_preset: str = Field(default="hotiron", alias="pseudocolorPreset")
    lut_id: str | None = Field(default=None, alias="lutId")
    lut_version: str | None = Field(default=None, alias="lutVersion")
    lut_hash: str | None = Field(default=None, alias="lutHash")
    pet_pane_pseudocolor_preset: str | None = Field(default=None, alias="petPanePseudocolorPreset")
    fusion_overlay_pseudocolor_preset: str | None = Field(default=None, alias="fusionOverlayPseudocolorPreset")
    tracer_name: str | None = Field(default=None, alias="tracerName")
    is_fdg: bool = Field(default=False, alias="isFdg")

    model_config = {"populate_by_name": True}


class MontageDisplayConfigResponse(BaseModel):
    source_voi_lut: bool = Field(default=False, alias="sourceVoiLut")
    series_id: str = Field(alias="seriesId")
    modality: str
    window_info: WindowInfo = Field(alias="windowInfo")
    pet_info: PetInfo | None = Field(default=None, alias="petInfo")

    model_config = {"populate_by_name": True}


class FusionProjectionInfo(BaseModel):
    pane_role: str = Field(alias="paneRole")
    reference_world: tuple[float, float, float] = Field(alias="referenceWorld")
    reference_x: float = Field(alias="referenceX")
    reference_y: float = Field(alias="referenceY")
    normalized_to_world_origin: tuple[float, float, float] = Field(alias="normalizedToWorldOrigin")
    normalized_to_world_x: tuple[float, float, float] = Field(alias="normalizedToWorldX")
    normalized_to_world_y: tuple[float, float, float] = Field(alias="normalizedToWorldY")
    world_to_normalized_x: tuple[float, float, float, float] = Field(alias="worldToNormalizedX")
    world_to_normalized_y: tuple[float, float, float, float] = Field(alias="worldToNormalizedY")

    model_config = {"populate_by_name": True}


class MtfPlane(BaseModel):
    sop_instance_uid: str = Field(alias="sopInstanceUid")
    slice_index: int = Field(alias="sliceIndex", ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    # Patient spacing along source columns, then rows; never detector spacing.
    spacing_xy_mm: tuple[float, float] | None = Field(default=None, alias="spacingXyMm")
    # Normalized source image edges to normalized rendered image edges, in Canvas affine order.
    matrix: tuple[float, float, float, float, float, float]


class ViewImageResponse(BaseModel):
    export_frame_token: str | None = Field(default=None, alias="exportFrameToken", exclude_if=lambda v: v is None,
                                         description="Only present on exportable legacy binary still updates.")
    mtf_plane: MtfPlane | None = Field(default=None, alias="mtfPlane")
    slice_info: SliceInfo = Field(alias="slice_info")
    window_info: WindowInfo = Field(alias="window_info")
    image_format: ImageFormat = Field(alias="imageFormat")
    view_id: str = Field(alias="viewId")
    frame_id: str | None = Field(default=None, alias="frameId")
    data_version: str | None = Field(default=None, alias="dataVersion")
    mpr_crosshair: MprCrosshairInfo | None = Field(default=None, alias="mpr_crosshair")
    mpr_cursor: MprCursorInfo | None = Field(default=None, alias="mprCursor")
    mpr_frame: MprFrameInfo | None = Field(default=None, alias="mprFrame")
    mpr_revision: int | None = Field(default=None, alias="mprRevision")
    mask_plane: MaskPlaneReference | None = Field(default=None, alias="maskPlane")
    mask_plane_unavailable: str | None = Field(default=None, alias="maskPlaneUnavailable")
    mpr_plane: MprPlaneInfo | None = Field(default=None, alias="mprPlane")
    scale_bar: ScaleBarInfo | None = Field(default=None, alias="scaleBar")
    corner_info: CornerInfoPayload | None = Field(default=None, alias="cornerInfo")
    measurements: list["MeasurementOverlayPayload"] = Field(default_factory=list)
    annotations: list["AnnotationOverlayPayload"] = Field(default_factory=list)
    orientation: OrientationInfo | None = None
    transform: ViewTransformPayload | None = None
    color: ViewColorInfo | None = None
    pet_info: PetInfo | None = Field(default=None, alias="petInfo")
    fusion_info: FusionInfo | None = Field(default=None, alias="fusionInfo")
    fusion_composite: FusionCompositeInfo | None = Field(default=None, alias="fusionComposite")
    fusion_projection: FusionProjectionInfo | None = Field(default=None, alias="fusionProjection")
    mpr_mip_config: MprMipConfig | None = Field(default=None, alias="mprMipConfig")
    mpr_segmentation_config: MprSegmentationConfig | None = Field(default=None, alias="mprSegmentationConfig")
    mpr_segmentation_overlay: MprSegmentationOverlay | None = Field(default=None, alias="mprSegmentationOverlay")
    mpr_crosshair_mode: MprCrosshairMode = Field(default="orthogonal", alias="mprCrosshairMode")
    volume_preset: str | None = Field(default=None, alias="volumePreset")
    volume_config: VolumeRenderConfig | None = Field(default=None, alias="volumeConfig")
    render_3d_mode: Render3DMode | None = Field(default=None, alias="render3dMode")
    surface_config: SurfaceRenderConfig | None = Field(default=None, alias="surfaceConfig")
    volume_render_options: VolumeRenderOptions | None = Field(default=None, alias="volumeRenderOptions")

    model_config = {"populate_by_name": True}


class ViewHoverRequest(BaseModel):
    view_id: str = Field(alias="viewId")
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    frame_id: str | None = Field(default=None, alias="frameId")
    data_version: str | None = Field(default=None, alias="dataVersion")

    model_config = {"populate_by_name": True}


class ViewHoverResponse(BaseModel):
    view_id: str = Field(alias="viewId")
    row: int
    col: int
    pixel_value: float | None = Field(default=None, alias="pixelValue")
    value_label: str | None = Field(default=None, alias="valueLabel")
    value_unit: str | None = Field(default=None, alias="valueUnit")
    display_text: str | None = Field(default=None, alias="displayText")
    frame_id: str | None = Field(default=None, alias="frameId")
    data_version: str | None = Field(default=None, alias="dataVersion")
    mpr_revision: int | None = Field(default=None, alias="mprRevision")
    fusion_revision: int | None = Field(default=None, alias="fusionRevision")
    stale: bool = Field(default=False)

    model_config = {"populate_by_name": True}


class MeasurementPointPayload(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class OverlayPointPayload(BaseModel):
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)


class MeasurementOverlayPayload(BaseModel):
    pixel_to_viewport: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] | None = Field(default=None, alias="pixelToViewport")
    outline_points: list[OverlayPointPayload] | None = Field(default=None, alias="outlinePoints")
    freeform_mode: Literal["polygon", "smooth"] | None = Field(default=None, alias="freeformMode")
    measurement_id: str = Field(alias="measurementId")
    tool_type: str = Field(alias="toolType")
    points: list[OverlayPointPayload]
    label_lines: list[str] = Field(alias="labelLines", default_factory=list)
    scope: Literal["image", "series"] = "image"
    slice_index: int | None = Field(default=None, alias="sliceIndex")

    model_config = {"populate_by_name": True}


class AnnotationOverlayPayload(BaseModel):
    annotation_id: str = Field(alias="annotationId")
    tool_type: str = Field(alias="toolType")
    points: list[OverlayPointPayload]
    text: str = ""
    color: str = "#ffd166"
    size: str = "md"
    scope: Literal["image", "series"] = "image"
    slice_index: int | None = Field(default=None, alias="sliceIndex")

    model_config = {"populate_by_name": True}


class NumericSliceContext(BaseModel):
    frame_id: str = Field(alias="frameId", min_length=1)
    data_version: str = Field(alias="dataVersion", min_length=1)
    slice_index: int = Field(alias="sliceIndex", ge=0)
    navigation_generation: int = Field(alias="navigationGeneration", ge=0)

    model_config = {"populate_by_name": True}


class ViewOperationRequest(BaseModel):
    freeform_mode: Literal["polygon", "smooth"] | None = Field(default=None, alias="freeformMode")
    view_id: str = Field(alias="viewId", description="Server-side view ID that receives the interaction.")
    op_type: ViewOperationType = Field(alias="opType", description="Interaction type such as scroll, window, crosshair, or measurement.")
    image_format: ImageFormat = Field(default="webp", alias="imageFormat")
    coordinate_space: Literal["canvas", "patient-lps"] = Field(default="canvas", alias="coordinateSpace")
    expected_mpr_revision: int | None = Field(default=None, ge=0, alias="expectedMprRevision")
    expected_mpr_sampling_revision: int | None = Field(default=None, ge=0, alias="expectedMprSamplingRevision")
    confirmation_id: str | None = Field(default=None, min_length=1, max_length=128, alias="confirmationId")
    patient_point: tuple[float, float, float] | None = Field(default=None, alias="patientPoint")
    patient_anchor: tuple[float, float, float] | None = Field(default=None, alias="patientAnchor")
    patient_pivot: tuple[float, float, float] | None = Field(default=None, alias="patientPivot")
    expected_fusion_revision: int | None = Field(default=None, ge=0, alias="expectedFusionRevision")
    numeric_slice_context: NumericSliceContext | None = Field(default=None, alias="numericSliceContext")
    measurement_id: str | None = Field(default=None, alias="measurementId")
    annotation_id: str | None = Field(default=None, alias="annotationId")
    viewport_key: str | None = Field(default=None, alias="viewportKey")
    sub_op_type: str | None = Field(default=None, alias="subOpType")
    action_type: ViewActionType | None = Field(default=None, alias="actionType")
    x: float | None = None
    y: float | None = None
    canvas_x: float | None = Field(default=None, alias="canvasX")
    canvas_y: float | None = Field(default=None, alias="canvasY")
    canvas_width: float | None = Field(default=None, alias="canvasWidth")
    canvas_height: float | None = Field(default=None, alias="canvasHeight")
    interaction_id: str | None = Field(default=None, alias="interactionId")
    anchor_x: float | None = Field(default=None, alias="anchorX")
    anchor_y: float | None = Field(default=None, alias="anchorY")
    current_x: float | None = Field(default=None, alias="currentX")
    current_y: float | None = Field(default=None, alias="currentY")
    pivot_x: float | None = Field(default=None, alias="pivotX")
    pivot_y: float | None = Field(default=None, alias="pivotY")
    rotation_delta_degrees: float | None = Field(default=None, alias="rotationDeltaDegrees")
    line: MprCrosshairLine | None = None
    points: list[MeasurementPointPayload] | None = Field(default=None, description="Normalized points used by measurement and ROI operations.")
    zoom: float | None = None
    delta: int | None = None
    ww: float | None = None
    wl: float | None = None
    pseudocolor_preset: str | None = Field(default=None, alias="pseudocolorPreset")
    fusion_pseudocolor_targets: list[
        Literal["fusion-ct-ax", "fusion-pet-ax", "fusion-overlay-ax", "fusion-pet-cor-mip"]
    ] | None = Field(default=None, alias="fusionPseudocolorTargets")
    fusion_alpha: float | None = Field(default=None, alias="fusionAlpha")
    fusion_manual_registration: bool | None = Field(default=None, alias="fusionManualRegistration")
    fusion_pet_unit: str | None = Field(default=None, alias="fusionPetUnit")
    fusion_pet_pane_pseudocolor_preset: str | None = Field(
        default=None,
        alias="fusionPetPanePseudocolorPreset",
    )
    fusion_window_target: Literal["ct", "pet"] | None = Field(default=None, alias="fusionWindowTarget")
    fusion_pet_window_min: float | None = Field(default=None, alias="fusionPetWindowMin")
    fusion_pet_window_max: float | None = Field(default=None, alias="fusionPetWindowMax")
    fusion_pet_control_window_max: float | None = Field(default=None, alias="fusionPetControlWindowMax")
    pet_unit: str | None = Field(default=None, alias="petUnit")
    pet_window_min: float | None = Field(default=None, alias="petWindowMin")
    pet_window_max: float | None = Field(default=None, alias="petWindowMax")
    pet_control_window_max: float | None = Field(default=None, alias="petControlWindowMax")
    fusion_registration_file: dict[str, Any] | None = Field(default=None, alias="fusionRegistrationFile")
    mpr_mip_config: MprMipConfig | None = Field(default=None, alias="mprMipConfig")
    mpr_segmentation_config: MprSegmentationConfig | None = Field(default=None, alias="mprSegmentationConfig")
    mpr_crosshair_mode: MprCrosshairMode | None = Field(default=None, alias="mprCrosshairMode")
    tool_type: str | None = Field(default=None, alias="toolType")
    text: str | None = None
    color: str | None = None
    size: str | None = None
    scope: Literal["image", "series"] | None = None
    slice_index: int | None = Field(default=None, alias="sliceIndex")
    source_view_id: str | None = Field(default=None, alias="sourceViewId")
    rotation_degrees: int | None = Field(default=None, alias="rotationDegrees")
    hor_flip: bool | None = Field(default=None, alias="hor_flip")
    ver_flip: bool | None = Field(default=None, alias="ver_flip")
    volume_config: VolumeRenderConfig | None = Field(default=None, alias="volumeConfig", description="3D transfer-function and lighting settings.")
    render_3d_mode: Render3DMode | None = Field(default=None, alias="render3dMode", description="3D renderer mode: volume or surface.")
    surface_config: SurfaceRenderConfig | None = Field(default=None, alias="surfaceConfig", description="3D surface extraction and material settings.")
    volume_render_options: VolumeRenderOptions | None = Field(default=None, alias="volumeRenderOptions", description="3D render-time options such as bed removal and freeform clipping.")
    remove_bed: bool | None = Field(default=None, alias="removeBed", description="Compatibility shortcut for volumeRenderOptions.removeBed.")

    @field_validator("image_format", mode="before")
    @classmethod
    def _normalize_image_format(cls, value: Any) -> ImageFormat:
        return normalize_image_format(value)

    model_config = {"populate_by_name": True}


class MtfSamplingPayload(BaseModel):
    center: tuple[float,float]
    integration_size: tuple[float,float] = Field(alias="integrationSize")
    background_inner_size: tuple[float,float] = Field(alias="backgroundInnerSize")
    background_outer_size: tuple[float,float] = Field(alias="backgroundOuterSize")
    context_pixels: int = Field(alias="contextPixels")


class MtfMetricsPayload(BaseModel):
    sensitivity: list[MtfSensitivityRow] | None = None
    fit_quality: tuple[float,float] | None = Field(default=None,alias="fitQuality")
    sampling: MtfSamplingPayload | None = None
    mtf50: float | None = None
    mtf10: float | None = None
    mtf50_w: float | None = Field(default=None, alias="mtf50W")
    mtf10_w: float | None = Field(default=None, alias="mtf10W")
    mtf50_h: float | None = Field(default=None, alias="mtf50H")
    mtf10_h: float | None = Field(default=None, alias="mtf10H")
    nyquist_w: float | None = Field(default=None, alias="nyquistW")
    nyquist_h: float | None = Field(default=None, alias="nyquistH")
    radial_nyquist: float | None = Field(default=None, alias="radialNyquist")
    fwhm_w: float | None = Field(default=None, alias="fwhmW")
    fwhm_h: float | None = Field(default=None, alias="fwhmH")
    peak_value: float | None = Field(default=None, alias="peakValue")
    sample_count: int | None = Field(default=None, alias="sampleCount")
    unit: str | None = None
    source_size_corrected: bool = Field(default=False, alias="sourceSizeCorrected")

    model_config = {"populate_by_name": True}


class MtfCurvePointPayload(BaseModel):
    frequency: float
    value: float


class MtfQualityWarningPayload(BaseModel):
    code: str
    message: str


class MtfSourceRegion(BaseModel):
    sop_instance_uid: str = Field(alias="sopInstanceUid", min_length=1)
    pixel_corners: tuple[tuple[float,float],tuple[float,float]] = Field(alias="pixelCorners")
    model_config = {"allow_inf_nan": False}


MtfAnalysisMethod = Literal["legacy", "direct_fft", "tukey_fft", "gaussian"]


class ViewMtfAnalyzeRequest(BaseModel):
    check_stability: bool = Field(default=False, alias="checkStability")
    analysis_method: MtfAnalysisMethod = Field(default="legacy", alias="analysisMethod")
    source_region: MtfSourceRegion | None = Field(default=None, alias="sourceRegion")
    view_id: str = Field(alias="viewId", description="2D view ID to analyze.")
    viewport_key: str = Field(alias="viewportKey", description="Frontend viewport key used to route analysis results.")
    points: list[MeasurementPointPayload] = Field(description="Normalized ROI points from the frontend MTF overlay.")
    source_slice_index: int | None = Field(
        default=None,
        alias="sourceSliceIndex",
        ge=0,
        description="Zero-based source slice shown when the ROI was committed.",
    )

    model_config = {"populate_by_name": True}


class ViewMtfAnalyzeResponse(BaseModel):
    analysis_method: MtfAnalysisMethod = Field(default="legacy", alias="analysisMethod")
    actual_method: MtfAnalysisMethod | None = Field(default=None, alias="actualMethod")
    view_id: str = Field(alias="viewId")
    viewport_key: str = Field(alias="viewportKey")
    points: list[MeasurementPointPayload]
    metrics: MtfMetricsPayload
    curve: list[MtfCurvePointPayload]
    curve_w: list[MtfCurvePointPayload] = Field(default_factory=list, alias="curveW")
    curve_h: list[MtfCurvePointPayload] = Field(default_factory=list, alias="curveH")
    quality_warnings: list[MtfQualityWarningPayload] = Field(default_factory=list, alias="qualityWarnings")
    is_placeholder: bool = Field(default=True, alias="isPlaceholder")

    model_config = {"populate_by_name": True}


QaWaterRoiKind = Literal["water", "air", "noise"]


class QaWaterRoiPayload(BaseModel):
    id: str
    label: str
    kind: QaWaterRoiKind
    center: OverlayPointPayload
    radius: float = Field(ge=0.0, le=1.0)
    source_center: tuple[float, float] = Field(alias="sourceCenter")
    source_radii: tuple[float, float] = Field(alias="sourceRadii")
    # Normalized canvas vectors, not positions; retain the scalar for older clients.
    axis_x: tuple[float, float] | None = Field(default=None, alias="axisX")
    axis_y: tuple[float, float] | None = Field(default=None, alias="axisY")

    model_config = {"populate_by_name": True}


class QaWaterAccuracyMetricsPayload(BaseModel):
    center_mean: float = Field(alias="centerMean")
    deviation_hu: float = Field(alias="deviationHu")
    target_hu: float = Field(default=0.0, alias="targetHu")
    unit: str = "HU"

    model_config = {"populate_by_name": True}


class QaWaterRoiStatsPayload(BaseModel):
    id: str
    label: str
    kind: QaWaterRoiKind
    area: float
    width: float
    height: float
    mean: float
    std_dev: float = Field(alias="stdDev")
    sample_count: int = Field(alias="sampleCount")
    deviation_from_center: float | None = Field(default=None, alias="deviationFromCenter")
    size_unit: str = Field(alias="sizeUnit")
    area_unit: str = Field(alias="areaUnit")
    unit: str = "HU"

    model_config = {"populate_by_name": True}


class QaWaterUniformityMetricsPayload(BaseModel):
    center_mean: float = Field(alias="centerMean")
    max_deviation: float = Field(alias="maxDeviation")
    consistency_range: float | None = Field(default=None, alias="consistencyRange")
    horizontal_difference: float | None = Field(default=None, alias="horizontalDifference")
    vertical_difference: float | None = Field(default=None, alias="verticalDifference")
    peripheral_means: list[float] = Field(alias="peripheralMeans")
    roi_stats: list[QaWaterRoiStatsPayload] = Field(default_factory=list, alias="roiStats")
    unit: str = "HU"

    model_config = {"populate_by_name": True}


class QaWaterNoiseMetricsPayload(BaseModel):
    std_dev: float = Field(alias="stdDev")
    sample_count: int = Field(alias="sampleCount")
    diameter_mm: float = Field(alias="diameterMm")
    noise_percent: float = Field(alias="noisePercent")
    unit: str = "HU"

    model_config = {"populate_by_name": True}


class QaAirMetricsPayload(BaseModel):
    mean: float
    std_dev: float = Field(alias="stdDev")
    diameter_mm: float = Field(alias="diameterMm")
    sample_count: int = Field(alias="sampleCount")
    unit: str = "HU"


class QaNamedAirMetricsPayload(QaAirMetricsPayload):
    id: str


class QaWaterMetricsPayload(BaseModel):
    air: QaAirMetricsPayload | None = None
    air_rois: list[QaNamedAirMetricsPayload] | None = Field(default=None, alias="airRois", exclude_if=lambda v: v is None)
    accuracy: QaWaterAccuracyMetricsPayload | None = None
    uniformity: QaWaterUniformityMetricsPayload | None = None
    noise: QaWaterNoiseMetricsPayload | None = None

    model_config = {"populate_by_name": True}


class QaStackSliceIdentity(BaseModel):
    series_id: str = Field(alias="seriesId", min_length=1)
    index: int = Field(ge=0)
    sop_instance_uid: str = Field(alias="sopInstanceUid", min_length=1)


class QaAirPlacementPayload(BaseModel):
    center: tuple[FiniteFloat, FiniteFloat]
    diameter_mm: float = Field(alias="diameterMm", ge=2, allow_inf_nan=False)


class QaNamedAirPlacementPayload(QaAirPlacementPayload):
    id: str = Field(pattern=r"^air(?:-(?:[2-9]|[1-9][0-9]{1,8}))?$")


class QaWaterCirclePlacementPayload(QaAirPlacementPayload):
    id: Literal["center", "left", "right", "top", "bottom", "noise"]


class QaWaterGeometryPayload(BaseModel):
    water_diameter_mm: FiniteFloat | None = Field(default=None, alias="waterDiameterMm", ge=2)
    noise_diameter_mm: FiniteFloat | None = Field(default=None, alias="noiseDiameterMm", ge=2)
    edge_clearance_mm: FiniteFloat = Field(default=10., alias="edgeClearanceMm", ge=0, le=100)


class ViewQaWaterAnalyzeRequest(BaseModel):
    water_placements: list[QaWaterCirclePlacementPayload] | None = Field(default=None, alias="waterPlacements", max_length=6)
    water_geometry: QaWaterGeometryPayload | None = Field(default=None, alias="waterGeometry")
    air_placements: list[QaNamedAirPlacementPayload] | None = Field(default=None, alias="airPlacements", max_length=32)
    air_placement: QaAirPlacementPayload | None = Field(default=None, alias="airPlacement")

    source_slice: QaStackSliceIdentity | None = Field(default=None, alias="sourceSlice")
    view_id: str = Field(alias="viewId", description="2D view ID to analyze.")
    viewport_key: str = Field(alias="viewportKey", description="Frontend viewport key used to route QA results.")
    metrics: list[str] = Field(
        default_factory=list,
        description="Optional metric subset. Empty means the service may return all supported water phantom metrics.",
    )

    model_config = {"populate_by_name": True}


    @model_validator(mode="after")
    def validate_air_layout(self):
        if self.water_placements:
            ids = {p.id for p in self.water_placements}
            active = {"center", "left", "right", "top", "bottom"} if "uniformity" in self.metrics else set()
            if "accuracy" in self.metrics:
                active.add("center")
            if "noise" in self.metrics:
                active.add("noise")
            if (not self.source_slice or self.air_placement is not None or self.air_placements is not None
                    or len(ids) != len(self.water_placements) or not ids <= active):
                raise ValueError("Water edits require a source slice and distinct active water or noise ROIs.")
        if self.air_placements is not None and (self.air_placement is not None or
                len({p.id for p in self.air_placements}) != len(self.air_placements)):
            raise ValueError("Specify one air layout with distinct circle IDs.")
        return self


class QaWaterSamplePayload(BaseModel):
    source_fingerprint: str | None = Field(default=None, alias="sourceFingerprint", exclude_if=lambda v: v is None)
    index: int = Field(ge=0)
    source_size: tuple[int, int] | None = Field(default=None, alias="sourceSize")
    spacing_xy: tuple[float, float] = Field(alias="spacingXY")
    phantom_diameter_mm: float | None = Field(alias="phantomDiameterMm")
    source_slice: QaStackSliceIdentity | None = Field(default=None, alias="sourceSlice")
    normalized_to_pixel: tuple[float, float, float, float, float, float] | None = Field(default=None, alias="normalizedToPixel")
    calculated_at: str = Field(alias="calculatedAt")


class ViewQaWaterAnalyzeResponse(BaseModel):
    sample: QaWaterSamplePayload | None = None
    view_id: str = Field(alias="viewId")
    viewport_key: str = Field(alias="viewportKey")
    rois: list[QaWaterRoiPayload]
    metrics: QaWaterMetricsPayload = Field(default_factory=QaWaterMetricsPayload)
    status: Literal["ready", "error"] = "ready"
    message: str | None = None

    model_config = {"populate_by_name": True}
