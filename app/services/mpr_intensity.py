"""Keep MPR thresholds in the quantitative domain of the displayed volume."""

from fastapi import HTTPException

from app.models.viewer import MprIntensityContextState, SeriesRecord, ViewRecord
from app.schemas.view import MprSegmentationConfig
from app.services.series_references import registered_data_version
from app.services.volume_calibration import calibrated_hu_ct


def require_segmentation_source(view: ViewRecord, series: SeriesRecord, expected: str) -> None:
    # The displayed volume cache key is normally populated. After an identical
    # registration the ordered instance digests suffice, without decoding data.
    if (view.view_type not in {"MPR", "AX", "COR", "SAG"} or view.view_group is None
            or (series.volume_cache_key or registered_data_version(series)) != expected):
        raise HTTPException(409, "Segmentation edit uses a different volume")


class SegmentationIntensityMismatch(HTTPException):
    def __init__(self) -> None:
        super().__init__(422, detail={
            "code": "segmentation-intensity-mismatch",
            "message": "Use a threshold mode and unit supported by the current CT or PET image.",
        })


def pet_intensity(unit, label, context) -> MprIntensityContextState:
    return MprIntensityContextState(
        modality="PT", value_type=unit, unit=unit, label=label,
        quantitative=bool(context and context.quantitative),
        warnings=tuple(context.warnings) if context else (),
    )


def source_intensity(service, series, requested_unit) -> MprIntensityContextState:
    if service._is_pet_series(series):
        _, unit, label, context = service._resolve_pet_display_mapping(series, requested_unit)
        return pet_intensity(unit, label, context)
    modality = str(getattr(series, "modality", "") or "").strip().upper()
    if modality == "CT" and calibrated_hu_ct(series):
        return MprIntensityContextState()
    instances = getattr(series, "instances", ())
    calibration = getattr(instances[0], "scalar_calibration", None) if instances else None
    unit = getattr(calibration, "unit", None) or "a.u."
    return MprIntensityContextState(modality=modality, value_type="source", unit=unit, label=unit, quantitative=False)


def supports_hu_interval(context: MprIntensityContextState) -> bool:
    return (context.modality == "CT" and context.value_type == "HU"
            and context.unit == "HU" and context.quantitative)


def require_threshold_domain(config: MprSegmentationConfig, actual: MprIntensityContextState) -> None:
    pet = actual.modality == "PT"
    if not pet and (actual.modality != "CT" or actual.value_type != "HU"):
        raise SegmentationIntensityMismatch()
    # Older clients send a default CT context on enable. An empty tool or a VOI
    # has no absolute threshold to interpret. The response always uses the source.
    if not config.threshold_regions and config.voi_box is None:
        return
    claimed = config.intensity_context
    fields = claimed.model_fields_set
    if "modality" in fields and claimed.modality.strip().upper() not in ({"PT", "PET"} if pet else {"CT"}):
        raise SegmentationIntensityMismatch()
    for field in ("unit", "value_type"):
        if field in fields and getattr(claimed, field).casefold() != actual.unit.casefold():
            raise SegmentationIntensityMismatch()
    if pet and config.voi_box is not None and (config.lower_value is None or config.upper_value is None):
        raise SegmentationIntensityMismatch()
    for region in config.threshold_regions:
        mode = region.threshold_mode.strip().lower()
        if region.upper_threshold is not None and (
            not supports_hu_interval(actual) or mode not in {"absolute", "hu"}
        ):
            raise SegmentationIntensityMismatch()
        # Existing CT sidecars also support a true fraction of the maximum,
        # distinct from an intensity percentile.
        if mode in {"percentile", "percent", "percentmax", "percent-max", "percent_max"} or (
            pet and mode == "percent-suvmax"
        ):
            continue
        # thresholdHu is an alias in server responses, but a request with just
        # that field must not reinterpret a CT number as PET activity.
        if mode not in {"absolute", "hu"} or (pet and (mode == "hu" or region.threshold_value is None)):
            raise SegmentationIntensityMismatch()
