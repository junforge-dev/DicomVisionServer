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


class MaskSliceRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    view_id: str = Field(min_length=1, max_length=256)
    confirmation_id: str = Field(min_length=1, max_length=128)
    frame_id: str = Field(min_length=1, max_length=128)
    expected_geometry_revision: int = Field(ge=0)
    expected_source_revision: str = Field(min_length=1, max_length=128)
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
    mask_epoch: int
    confirmation_id: str
    frame_id: str
    sample_id: str
    geometry_revision: int


class EditTargetRequest(MaskSliceRequest):
    source_key: SourceKeyResponse
    idempotency_key: str = Field(min_length=1, max_length=256)
    mask_ids: None = None


class MaskEditRequest(EditTargetRequest):
    mask_id: str = Field(min_length=1, max_length=256)
    expected_mask_revision: int = Field(ge=1)


class StrokeRequest(MaskEditRequest):
    operation: Literal['paint', 'erase']
    diameter_mm: float = Field(gt=0, le=200, allow_inf_nan=False)
    points_lps: list[Annotated[list[Annotated[float, Field(allow_inf_nan=False, ge=-1e6, le=1e6)]], Field(min_length=3, max_length=3)]] = Field(max_length=2048)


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
