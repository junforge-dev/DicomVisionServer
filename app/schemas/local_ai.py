from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator


class LocalAiCapabilitiesResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    config_generation: int
    engine_version: str | None
    devices: tuple[str, ...]
    organs: tuple[str, ...]
    model_ready: bool
    reason: str | None


class RadiomicsRuntimeResponse(BaseModel):
    preset: Literal['CT-native-25HU-v1']
    versions: dict[str, str]


class NoduleRuntimeResponse(BaseModel):
    model: Literal['lung_nodule_ct_detection']
    bundle_version: Literal['0.6.10']
    torch_version: str
    monai_version: str
    devices: tuple[Literal['cpu', 'cuda'], ...]


class LocalAiStartRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    view_id: str = Field(min_length=1, max_length=256)
    series_id: str = Field(min_length=1, max_length=256)
    phase_id: str | None = Field(default=None, min_length=1, max_length=256)
    data_revision: str = Field(min_length=1, max_length=128)
    organs: list[str] = Field(min_length=1, max_length=128)
    analysis_kind: Literal['organs', 'renal_cysts'] = 'organs'
    device: Literal['auto', 'cpu', 'gpu', 'mps']
    config_generation: StrictInt = Field(ge=0, le=2**53 - 1)
    submission_id: str | None = Field(default=None, min_length=1, max_length=128, pattern=r'^\S+$')
    submission_epoch: str | None = Field(default=None, min_length=1, max_length=128, pattern=r'^\S+$')

    @model_validator(mode='after')
    def paired_submission(self):
        if self.analysis_kind == 'renal_cysts' and set(self.organs) != {'kidney_cyst_left', 'kidney_cyst_right'}:
            raise ValueError('renal_cysts requires both and only the renal cyst labels')
        if (self.submission_id is None) != (self.submission_epoch is None):
            raise ValueError('submission_id and submission_epoch must be supplied together')
        return self

    @field_validator('organs')
    @classmethod
    def valid_organs(cls, organs):
        import re
        if len(set(organs)) != len(organs) or any(
                not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', organ) for organ in organs):
            raise ValueError('invalid_organs')
        return organs


class LocalAiApplyRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    view_id: str = Field(min_length=1, max_length=256)
    expected_source_revision: str = Field(min_length=1, max_length=128)
    expected_collection_revision: StrictInt = Field(ge=0)
    idempotency_key: str = Field(min_length=1, max_length=256, pattern=r'^\S+$')


class SourceKeyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    workspace_id: str
    series_id: str
    phase_id: str | None
    data_revision: str


class LocalAiTargetResponse(BaseModel):
    eligible: bool
    reason: str | None
    source_key: SourceKeyResponse | None
    collection_revision: int | None
    submission_epoch: str | None = None
    # Presence advertises detailed withdrawal receipts. Only a fresh epoch plus
    # an idle workspace can fence a receipt stranded by a replaced backend.
    withdrawal_idle: bool | None = None


class LocalAiWithdrawalReceipt(BaseModel):
    submission_id: str
    job_id: str | None
    settled: bool


class RenalLesionSummary(BaseModel):
    mask_id: str
    side: Literal['left', 'right']
    number: int = Field(gt=0)
    center_lps_mm: tuple[float, float, float]
    volume_ml: float = Field(gt=0, allow_inf_nan=False)
    voxel_count: int = Field(gt=0)


class LocalAiResultSummary(BaseModel):
    organs: tuple[str, ...]
    empty_organs: tuple[str, ...]
    renal_lesions: tuple[RenalLesionSummary, ...] | None = None


class LocalAiJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    workspace_id: str
    source_key: SourceKeyResponse
    state: Literal['queued', 'preparing', 'running', 'validating', 'ready', 'applied',
                   'cancelled', 'failed', 'discarded']
    stage: str
    error: str | None
    result_summary: LocalAiResultSummary | None
    expires_at: float | None
    cleanup_state: Literal['clear', 'pending', 'quarantined']


class LocalAiApplyResponse(BaseModel):
    id: str
    source_key: SourceKeyResponse
    mask_ids: tuple[str, ...]
