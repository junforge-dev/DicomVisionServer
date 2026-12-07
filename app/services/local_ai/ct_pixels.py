"""Prepare calibrated CT for local inference without changing quantitative source pixels."""
from radforge_core.errors import RadForgeValueError
from radforge_ai.ct_pixels import prepare_inference_hu

from app.models.segmentation import SegmentationValidationError


def inference_hu(source, *, invalid_code='invalid-inference-hu'):
    try:
        return prepare_inference_hu(
            source.hu_zyx,
            source.padding_hu_ranges,
            invalid_code=invalid_code,
        )
    except RadForgeValueError as exc:
        raise SegmentationValidationError(invalid_code, invalid_code) from exc
