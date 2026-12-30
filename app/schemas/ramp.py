from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat

from app.schemas.view import QaStackSliceIdentity

RampDirection = Literal["x", "y"]
RampMethod = Literal["half_height", "gaussian"]
RampWarning = Literal["low-signal", "truncated", "multiple-lobes", "missing-crossing", "poor-fit", "negative-lobe"]


class RampRequest(BaseModel):
    view_id: str = Field(alias="viewId")
    source_slice: QaStackSliceIdentity = Field(alias="sourceSlice")
    pixel_corners: tuple[tuple[FiniteFloat, FiniteFloat], tuple[FiniteFloat, FiniteFloat]] = Field(alias="pixelCorners")
    direction: RampDirection
    method: RampMethod = "half_height"
    angle_degrees: FiniteFloat = Field(alias="angleDegrees", gt=0, lt=90)


class RampProfile(BaseModel):
    direction: RampDirection
    method: RampMethod
    spacing_mm: FiniteFloat = Field(alias="spacingMm")
    angle_degrees: FiniteFloat = Field(alias="angleDegrees")
    background: FiniteFloat
    profile: list[FiniteFloat]
    fitted_profile: list[FiniteFloat] | None = Field(alias="fittedProfile")
    fwhm_mm: FiniteFloat | None = Field(alias="fwhmMm")
    thickness_mm: FiniteFloat | None = Field(alias="thicknessMm")
    warnings: list[RampWarning]


class RampResponse(RampProfile):
    source_slice: QaStackSliceIdentity = Field(alias="sourceSlice")
    pixel_bounds: tuple[int, int, int, int] = Field(alias="pixelBounds")
    sample_count: int = Field(alias="sampleCount")
    requested_method: RampMethod = Field(alias="requestedMethod")
    source_fingerprint: str | None = Field(alias="sourceFingerprint")
    algorithm_version: str = Field(alias="algorithmVersion")
    computed_at: str = Field(alias="computedAt")


class RampSourceRequest(BaseModel):
    view_id: str = Field(alias="viewId")
    index: int = Field(ge=0)


class RampSourceResponse(BaseModel):
    source_slice: QaStackSliceIdentity = Field(alias="sourceSlice")
    fingerprint: str | None
    legacy_fingerprint: str | None = Field(default=None, alias="legacyFingerprint")
    width: int
    height: int
    spacing_xy_mm: tuple[float, float] = Field(alias="spacingXyMm")


class RampReferenceWindow(BaseModel):
    ww: FiniteFloat = Field(gt=0)
    wl: FiniteFloat


class RampReferenceRequest(BaseModel):
    view_id: str = Field(alias="viewId")
    source_slice: QaStackSliceIdentity = Field(alias="sourceSlice")
    fingerprint: str = Field(pattern="^[a-f0-9]{64}$")
    window: RampReferenceWindow | None = None
    preset: str = Field(default="bw", max_length=64)


class RampReferenceResponse(RampSourceResponse):
    png: str
