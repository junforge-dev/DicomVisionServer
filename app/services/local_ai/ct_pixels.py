"""Prepare calibrated CT for local inference without changing quantitative source pixels."""
from isotome_core.errors import IsotomeValueError
from isotome_ai.ct_pixels import prepare_inference_hu

from app.models.segmentation import SegmentationValidationError


def inference_hu(source, *, invalid_code='invalid-inference-hu'):
    try:
        return prepare_inference_hu(
            source.hu_zyx,
            source.padding_hu_ranges,
            stored_padding_planes=source.stored_padding_planes,
            invalid_code=invalid_code,
        )
    except IsotomeValueError as exc:
        raise SegmentationValidationError(invalid_code, invalid_code) from exc
