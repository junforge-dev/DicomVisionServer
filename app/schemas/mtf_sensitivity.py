from typing import Literal

from pydantic import BaseModel


class MtfSensitivityAxis(BaseModel):
    mtf50: float | None = None
    mtf10: float | None = None
    error: Literal["background", "spectrum"] | None = None


class MtfSensitivityRow(BaseModel):
    variant: Literal["baseline110", "window90", "window100", "background55"]
    w: MtfSensitivityAxis
    h: MtfSensitivityAxis
