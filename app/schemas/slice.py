"""Versioned numeric planes; independent of the encoded-image protocol."""

from typing import Any, Literal

from pydantic import BaseModel, Field

Matrix4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]


class SliceRequest(BaseModel):
    protocol: Literal["slice-v1"] = "slice-v1"
    view_id: str = Field(alias="viewId", min_length=1)
    request_id: str = Field(default="", alias="requestId", max_length=128)
    generation: int = Field(default=0, ge=0)
    slice_index: int | None = Field(default=None, alias="sliceIndex", ge=0)
    expected_mpr_revision: int | None = Field(default=None, alias="expectedMprRevision", ge=0)

    model_config = {"populate_by_name": True, "extra": "forbid"}


class SliceGeometry(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    # Integer image coordinates are pixel centers. The third coordinate is mm
    # from the sampling plane, not a volume index or a screen coordinate.
    pixel_to_patient: Matrix4 | None = Field(default=None, alias="pixelToPatient")
    patient_to_pixel: Matrix4 | None = Field(default=None, alias="patientToPixel")
    spacing: tuple[float, float] | None = None
    frame_of_reference_uid: str | None = Field(default=None, alias="frameOfReferenceUid")

    model_config = {"populate_by_name": True}


class SliceLayer(BaseModel):
    key: Literal["image", "ct", "pet"]
    dtype: Literal["float32", "uint8"]
    channels: Literal[1, 3]
    byte_offset: int = Field(alias="byteOffset", ge=0)
    byte_length: int = Field(alias="byteLength", gt=0)
    unit: str | None = None
    monochrome1: bool = False

    model_config = {"populate_by_name": True}


class SliceFrameHeader(BaseModel):
    protocol: Literal["slice-v1"] = "slice-v1"
    view_id: str = Field(alias="viewId")
    request_id: str = Field(default="", alias="requestId")
    generation: int = 0
    frame_id: str = Field(alias="frameId")
    data_version: str = Field(alias="dataVersion")
    byte_order: Literal["little"] = Field(default="little", alias="byteOrder")
    geometry: SliceGeometry
    layers: list[SliceLayer]
    metadata: dict[str, Any]

    model_config = {"populate_by_name": True}
