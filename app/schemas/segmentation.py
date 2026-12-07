"""Separate mask-plane transport; no source volumes or client geometry authority."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.local_ai import SourceKeyResponse


class MaskPlaneReference(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    confirmation_id: str = Field(alias='confirmationId')
    sample_id: str = Field(alias='sampleId')
    frame_id: str = Field(alias='frameId')
    geometry_revision: int = Field(alias='geometryRevision')
    mask_epoch: int = Field(alias='maskEpoch')


class ConfirmedFrameRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    view_id: str = Field(min_length=1, max_length=256)
    confirmation_id: str = Field(min_length=1, max_length=128)
    frame_id: str = Field(min_length=1, max_length=128)
    expected_geometry_revision: int = Field(ge=0)
    expected_source_revision: str = Field(min_length=1, max_length=128)


class MaskSliceRequest(ConfirmedFrameRequest):
    expected_collection_revision: int = Field(ge=0)
    mask_ids: list[str] | None = Field(default=None, max_length=128)


class MaskLayerResponse(BaseModel):
    mask_id: str
    mask_revision: int
    dtype: Literal['uint8'] = 'uint8'
    encoding: Literal['base64'] = 'base64'
    data_base64: str


class MaskSliceResponse(BaseModel):
    source_key: SourceKeyResponse
    source_fingerprint: str | None = None
    stable_phase_key: str | None = Field(default=None, exclude_if=lambda key: key is None)
    frame_id: str
    sample_id: str
    confirmation_id: str
    geometry_revision: int
    collection_revision: int
    mask_epoch: int
    width: int
    height: int
    pixel_to_lps: tuple[tuple[float, ...], ...]
    thickness_mm: float
    layers: list[MaskLayerResponse]


class MaskMetadata(BaseModel):
    id: str
    organ_code: str
    label: str
    color: str
    visible: bool
    revision: int
    provenance: dict[str, object]


class MaskListResponse(BaseModel):
    source_key: SourceKeyResponse
    collection_revision: int
    masks: list[MaskMetadata]


class MaskDescriptorResponse(MaskListResponse):
    can_undo: bool = False
    can_redo: bool = False
    mask_epoch: int
    confirmation_id: str
    frame_id: str
    sample_id: str
    geometry_revision: int


class EditTargetRequest(MaskSliceRequest):
    source_key: SourceKeyResponse
    idempotency_key: str = Field(min_length=1, max_length=256)
    mask_ids: None = None


class MaskArchiveExportRequest(EditTargetRequest):
    selected_mask_id: str | None = Field(default=None, min_length=1, max_length=256)


class MaskEditRequest(EditTargetRequest):
    mask_id: str = Field(min_length=1, max_length=256)
    expected_mask_revision: int = Field(ge=1)


class NoduleDetectionRequest(ConfirmedFrameRequest):
    source_key: SourceKeyResponse
    device: Literal['auto', 'cpu', 'cuda'] = 'auto'


class NoduleCandidate(BaseModel):
    edit_ref: str | None = None
    score: float
    box_lps_mm: list[float]
    center_lps_mm: list[float]
    corners_lps_mm: list[list[float]]


class NoduleDetectionReport(BaseModel):
    run_id: str
    source_key: SourceKeyResponse
    source_fingerprint: str
    model: Literal['lung_nodule_ct_detection']
    bundle_revision: str
    bundle_version: str
    config_sha256: str
    checkpoint_sha256: str
    coordinate_system: Literal['LPS']
    units: Literal['mm']
    score_threshold: float
    nms_threshold: float
    sliding_window_overlap: float
    device: Literal['cpu','cuda']
    infer_patch_size_voxels: list[int]
    sliding_window: bool
    torch_version: str
    monai_version: str
    candidates: list[NoduleCandidate]


class NoduleMaskRequest(EditTargetRequest):
    edit_ref: str = Field(pattern=r'^[0-9a-f]{64}\.[0-9a-f]{64}$', max_length=129)
    label: str = Field(min_length=1, max_length=128)


class NoduleMaskResponse(BaseModel):
    source_key: SourceKeyResponse
    mask_id: str
    collection_revision: int


class StrokeRequest(MaskEditRequest):
    operation: Literal['paint', 'erase']
    brush_shape: Literal['slice', 'sphere'] = 'slice'
    diameter_mm: float = Field(gt=0, le=200, allow_inf_nan=False)
    points_lps: list[Annotated[list[Annotated[float, Field(allow_inf_nan=False, ge=-1e6, le=1e6)]], Field(min_length=3, max_length=3)]] = Field(max_length=2048)


class RadiomicsFeature(BaseModel):
    group: Literal['shape', 'firstorder', 'glcm']
    name: str
    unit: str
    value: float = Field(allow_inf_nan=False)


class RadiomicsReport(BaseModel):
    source_key: SourceKeyResponse
    source_fingerprint: str
    mask_id: str
    mask_revision: int
    voxel_count: int
    mask_offset_zyx: tuple[int, int, int]
    mask_shape_zyx: tuple[int, int, int]
    mask_sha256: str
    ijk_to_lps: list[list[float]]
    run_id: str
    preset: Literal['CT-native-25HU-v1']
    versions: dict[str, str]
    features: list[RadiomicsFeature] = Field(min_length=14, max_length=14)


class MaskStyleRequest(MaskEditRequest):
    label: str = Field(default=None, min_length=1, max_length=4096)
    color: str = Field(default=None, pattern=r'^#[0-9a-fA-F]{6}$')
    visible: bool = None


class MaskCommandResponse(BaseModel):
    id: str
    source_key: SourceKeyResponse
    collection_revision: int
    mask_ids: list[str]
    masks: list[MaskMetadata]
    mask_epoch: int


class MaskArchiveImportResponse(MaskCommandResponse):
    selected_mask_id: str | None


class MaskStatsResponse(BaseModel):
    mask_revision: int
    voxel_count: int
    volume_cm3: float
    valid_sample_count: int
    mean: float | None
    minimum: float | None
    maximum: float | None
    population_sd: float | None


class MaskStatsStatusResponse(BaseModel):
    requested_revision: int
    busy: bool
    stats: MaskStatsResponse | None
    error: str | None
