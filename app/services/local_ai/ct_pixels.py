"""Prepare calibrated CT for local inference without changing quantitative source pixels."""
import numpy as np

from app.models.segmentation import SegmentationValidationError


def inference_hu(source, *, invalid_code='invalid-inference-hu'):
    result, valid = source.hu_zyx, False
    for k, plane in enumerate(source.hu_zyx):
        if np.isinf(plane).any():
            raise SegmentationValidationError(invalid_code, invalid_code)
        missing = np.isnan(plane)
        padding = source.padding_hu_ranges[k] if source.padding_hu_ranges else None
        if padding is not None:
            missing |= (plane >= padding[0]) & (plane <= padding[1])
        valid |= not missing.all()
        if missing.any():
            if result is source.hu_zyx:
                result = np.array(result)
            result[k][missing] = -1024
    if not valid:
        raise SegmentationValidationError(invalid_code, invalid_code)
    return result
