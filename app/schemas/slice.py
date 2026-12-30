"""Versioned numeric planes; independent of the encoded-image protocol."""

from typing import Any, Literal

from pydantic import BaseModel, Field, FiniteFloat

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


class CprSourceRequest(BaseModel):
    model_config = {"extra": "forbid", "allow_inf_nan": False}
    view_id: str = Field(alias="viewId", min_length=1)
    data_version: str = Field(alias="dataVersion", min_length=1)


class CprFrameRequest(CprSourceRequest):
    request_id: str = Field(alias="requestId", min_length=1, max_length=128)
    generation: int = Field(ge=0)


class CprExportCheck(BaseModel):
    dataVersion: str
    pixelRisk: Literal["noDeclaredRisk", "unmarked", "declaredRisk"]


class CprReferenceRequest(CprFrameRequest):
    mpr_revision: int = Field(alias="mprRevision", ge=0)
    offset: int = Field(ge=-100000, le=100000)
    anchor_patient: tuple[FiniteFloat, FiniteFloat, FiniteFloat] | None = Field(default=None, alias="anchorPatient")


class CprPatientPlane(BaseModel):
    model_config = {"extra": "forbid", "allow_inf_nan": False}
    center: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    row: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    col: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    normal: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    width: int = Field(gt=0, le=4194304)
    height: int = Field(gt=0, le=4194304)
    spacingRow: float = Field(gt=0, le=10000)
    spacingCol: float = Field(gt=0, le=10000)


class CprHistoricalReferenceRequest(CprFrameRequest):
    pose: CprPatientPlane
    pixelFingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    frameOfReferenceUid: str = Field(min_length=1, max_length=64)


class CprRequest(CprFrameRequest):
    path_id: str = Field(alias="pathId", min_length=1, max_length=128)
    path_revision: int = Field(alias="pathRevision", ge=1)
    points: list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]] = Field(min_length=2, max_length=4096)
    step_mm: float = Field(default=.5, alias="stepMm", ge=.05, le=10)
    width_mm: float = Field(default=40., alias="widthMm", gt=0, le=500)
    angle_radians: FiniteFloat = Field(default=0., alias="angleRadians")
    projection: Literal["thin", "mean", "mip"] = "thin"
    thickness_mm: float = Field(default=0., alias="thicknessMm", ge=0, le=100)
    section_column: int | None = Field(default=None, alias="sectionColumn", ge=0, le=4096)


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


class PlanarSliceGeometry(SliceGeometry):
    kind: Literal["planar"] = "planar"
    pixel_to_patient: Matrix4 = Field(alias="pixelToPatient")
    patient_to_pixel: Matrix4 = Field(alias="patientToPixel")
    spacing: tuple[float, float]


class UnreferencedSliceGeometry(SliceGeometry):
    kind: Literal["unreferenced"] = "unreferenced"
    source_frame_id: str = Field(alias="sourceFrameId", min_length=1)
    pixel_to_patient: None = Field(default=None, alias="pixelToPatient")
    patient_to_pixel: None = Field(default=None, alias="patientToPixel")


class CurvedSliceGeometry(SliceGeometry):
    kind: Literal["curved"] = "curved"
    pixel_to_patient: None = Field(default=None, alias="pixelToPatient")
    patient_to_pixel: None = Field(default=None, alias="patientToPixel")
    path_id: str = Field(alias="pathId", min_length=1)
    path_revision: int = Field(alias="pathRevision", ge=1)
    centers: list[tuple[float, float, float]]
    laterals: list[tuple[float, float, float]]
    distances_mm: list[float] = Field(alias="distancesMm")
    offsets_mm: list[float] = Field(alias="offsetsMm")


def frame_geometry(plane: SliceGeometry, frame_id: str):
    if isinstance(plane, CurvedSliceGeometry):
        return plane
    if plane.pixel_to_patient is None:
        return UnreferencedSliceGeometry(**plane.model_dump(), sourceFrameId=frame_id)
    return PlanarSliceGeometry(**plane.model_dump())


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
    geometry: PlanarSliceGeometry | CurvedSliceGeometry | UnreferencedSliceGeometry
    layers: list[SliceLayer]
    metadata: dict[str, Any]

    model_config = {"populate_by_name": True}


class VolumeRequest(BaseModel):
    protocol: Literal["volume-v1"] = "volume-v1"
    series_id: str = Field(alias="seriesId", min_length=1)
    max_bytes: int = Field(default=64 * 1024 * 1024, alias="maxBytes", ge=4096, le=256 * 1024 * 1024)
    preferred_dtype: Literal["float32", "int16"] = Field(default="float32", alias="preferredDtype")

    model_config = {"populate_by_name": True, "extra": "forbid"}


class VolumeHeader(BaseModel):
    protocol: Literal["volume-v1"] = "volume-v1"
    series_id: str = Field(alias="seriesId")
    data_version: str = Field(alias="dataVersion")
    byte_order: Literal["little"] = Field(default="little", alias="byteOrder")
    dtype: Literal["float32", "int16"]
    shape_kji: tuple[int, int, int] = Field(alias="shapeKji")
    full_shape_kji: tuple[int, int, int] = Field(alias="fullShapeKji")
    lod_stride_kji: tuple[int, int, int] = Field(alias="lodStrideKji")
    kji_to_patient: Matrix4 = Field(alias="kjiToPatient")
    patient_to_kji: Matrix4 = Field(alias="patientToKji")
    frame_of_reference_uid: str | None = Field(default=None, alias="frameOfReferenceUid")
    unit: str | None = None
    rescale_slope: float = Field(default=1.0, alias="rescaleSlope")
    rescale_intercept: float = Field(default=0.0, alias="rescaleIntercept")
    monochrome1: bool = False
    byte_length: int = Field(alias="byteLength", gt=0)
    quantitative_full_res_required: bool = Field(alias="quantitativeFullResRequired")

    model_config = {"populate_by_name": True}


class MprLocatorColor(BaseModel):
    model_config = {"extra": "forbid"}
    id: str = Field(min_length=1, max_length=128)
    kind: Literal["box", "sphere"]
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")


class MprLocatorRequest(BaseModel):
    """A display-only projection tied to two existing views and one committed 3D frame."""
    model_config = {"extra": "forbid", "populate_by_name": True}
    view_id: str = Field(alias="viewId", min_length=1, max_length=128)
    mpr_view_id: str = Field(alias="mprViewId", min_length=1, max_length=128)
    frame_id: str = Field(alias="frameId", min_length=1, max_length=256)
    data_version: str = Field(alias="dataVersion", min_length=1, max_length=256)
    volume_clip_token: str = Field(alias="volumeClipToken", min_length=1, max_length=128)
    expected_mpr_revision: int = Field(alias="expectedMprRevision", ge=0, strict=True)
    client_revision: int = Field(alias="clientRevision", ge=0, strict=True)
    palette: list[MprLocatorColor] | None = Field(default=None, max_length=512)
    opacity: FiniteFloat | None = Field(default=None, ge=0, le=1)


class MprLocatorResponse(MprLocatorRequest):
    png: str
