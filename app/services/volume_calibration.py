"""Source facts for the HU-based 3D filter. No client-supplied settings."""

from fastapi import HTTPException

from app.models.viewer import SeriesRecord


class BedRemovalUnsupported(HTTPException):
    def __init__(self) -> None:
        super().__init__(422, detail={
            "code": "bed-removal-requires-hu-ct",
            "message": "Bed removal requires a CT volume calibrated in HU on every slice.",
        })


class SurfaceThresholdOutOfRange(HTTPException):
    def __init__(self) -> None:
        super().__init__(422, detail={
            "code": "surface-threshold-out-of-range",
            "message": "Surface threshold is outside the source intensity range.",
        })


def calibrated_hu_ct(series: SeriesRecord) -> bool:
    # Each instance is checked against the CT image class, pixel domain and
    # rescale metadata at registration. A missing result cannot establish HU.
    return (
        str(series.modality or "").strip().upper() == "CT"
        and bool(series.instances)
        and all(item.ct_hu_supported is True for item in series.instances)
    )


def require_bed_removal(series: SeriesRecord) -> None:
    if not calibrated_hu_ct(series):
        raise BedRemovalUnsupported()
