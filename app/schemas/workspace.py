from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


SeriesId = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=128, pattern=r"\S")]


class SourceIdentitiesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    series_ids: list[SeriesId] = Field(alias="seriesIds", min_length=1, max_length=128)


class SourceIdentity(BaseModel):
    series_id: str = Field(alias="seriesId")
    fingerprint: str
    instance_count: int = Field(alias="instanceCount")


class SourceIdentitiesResponse(BaseModel):
    sources: list[SourceIdentity]


DICOM_UID_PATTERN = r"^(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))*$"
DicomUid = Annotated[str, StringConstraints(strict=True, max_length=64, pattern=DICOM_UID_PATTERN)]


class FrameIndicesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    series_id: str = Field(alias="seriesId", strict=True, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    sop_instance_uids: list[DicomUid] = Field(alias="sopInstanceUids", min_length=1, max_length=1024,
                                               json_schema_extra={"uniqueItems": True})

    @field_validator("sop_instance_uids")
    @classmethod
    def unique_uids(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("Duplicate SOP instance UID")
        return values


class FrameIndicesResponse(BaseModel):
    series_id: str = Field(alias="seriesId")
    indices: list[int]
