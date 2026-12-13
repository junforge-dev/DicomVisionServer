"""Workspace DICOM SEG import, native-grid row runs, and edited DICOM export."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool

Index = Annotated[int, Field(strict=True, ge=0)]
Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
MAX_EDIT_RUNS = 65536


class SegDescription(BaseModel):
    number: int
    label: str
    color: str
    voxelCount: int


class SegDocument(BaseModel):
    revision: str
    instanceCount: int
    sourceSeriesId: str
    sourceDescription: str
    rows: int
    columns: int
    slices: int
    rowSpacing: float
    columnSpacing: float
    initialSlice: int
    segments: list[SegDescription]


class SegRuns(BaseModel):
    number: int
    runs: list[tuple[int, int, int]]


class SegSlice(BaseModel):
    imagePngBase64: str
    segments: list[SegRuns]


class SegEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    segmentNumber: Annotated[int, Field(strict=True, ge=1)]
    sliceIndex: Index
    row: Index
    start: Index
    end: Index
    value: StrictBool


class SegExport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instanceIndex: Index = 0
    revision: Revision
    edits: list[SegEdit] = Field(max_length=MAX_EDIT_RUNS)
