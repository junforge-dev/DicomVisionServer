"""Split validated bilateral cyst predictions without resampling the native CT grid."""
from dataclasses import replace
from uuid import uuid4

from radforge_ai.renal_cysts import ORGANS, split_bilateral_renal_cysts
from radforge_core.errors import RadForgeValueError

from app.models.segmentation import MaskRecord, SegmentationValidationError, SourceSnapshot
from app.services.local_ai.results import LIMITS, MAX_MASK_BYTES, RENAL_CYST_ORGANS, ValidatedResults
from app.services.segmentation import nrrd
from app.services.segmentation.store import MAX_RESULT_STRUCTURES

assert ORGANS == RENAL_CYST_ORGANS


def split_renal_cysts(source: SourceSnapshot, batch: ValidatedResults, *, cancelled) -> tuple[ValidatedResults, list[dict]]:
    if cancelled():
        raise InterruptedError('Renal cyst split cancelled')
    shape = source.hu_zyx.shape
    nrrd._byte_count(shape, source.hu_zyx.dtype, LIMITS)
    affine = nrrd._affine(source.ijk_to_lps, shape)

    if len(batch.masks) + len(batch.empty_organs) != len(ORGANS):
        raise SegmentationValidationError('invalid-result', 'Both renal sides must be accounted for exactly once.')
    by_organ_records: dict[str, MaskRecord] = {}
    for mask in batch.masks:
        if not isinstance(mask, MaskRecord) or mask.manual_empty:
            raise SegmentationValidationError('invalid-result', 'Expected a nonempty native mask record.')
        if mask.source_key != source.key or mask.source_fingerprint != source.fingerprint:
            raise SegmentationValidationError('mask-source-mismatch', 'Cyst mask does not belong to this CT.')
        if any(o + n > full for o, n, full in zip(mask.offset_zyx, mask.voxels_zyx.shape, shape)):
            raise SegmentationValidationError('mask-out-of-bounds', 'Cyst crop extends outside the native CT.')
        by_organ_records[mask.organ_code] = mask
    if set((*by_organ_records, *batch.empty_organs)) != set(ORGANS):
        raise SegmentationValidationError('invalid-result', 'Expected one result or explicit empty for each renal side.')

    try:
        lesions_data = split_bilateral_renal_cysts(
            {organ: (mask.offset_zyx, mask.voxels_zyx) for organ, mask in by_organ_records.items()},
            volume_shape=shape,
            ijk_to_lps=affine,
            max_mask_bytes=MAX_MASK_BYTES,
            max_components=MAX_RESULT_STRUCTURES,
            cancelled=cancelled,
        )
    except RadForgeValueError as exc:
        raise SegmentationValidationError(exc.code, exc.params.get('message', exc.code)) from exc

    masks: list[MaskRecord] = []
    lesions: list[dict] = []
    for item in lesions_data:
        source_mask = by_organ_records[item['organ']]
        number = item['number']
        lesion = replace(
            source_mask,
            id=uuid4().hex,
            label=f'{source_mask.label} {number}',
            offset_zyx=item['offset_zyx'],
            voxels_zyx=item['voxels_zyx'],
        )
        masks.append(lesion)
        lesions.append(
            {
                'mask_id': lesion.id,
                'side': item['side'],
                'number': number,
                'center_lps_mm': item['center_lps_mm'],
                'volume_ml': item['volume_ml'],
                'voxel_count': item['voxel_count'],
            }
        )
    return ValidatedResults(tuple(masks), tuple(o for o in ORGANS if o not in by_organ_records)), lesions
