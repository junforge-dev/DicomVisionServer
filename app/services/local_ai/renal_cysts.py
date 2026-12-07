"""Split validated bilateral cyst predictions without resampling the native CT grid."""
from dataclasses import replace
from math import prod
from uuid import uuid4

import numpy as np
from scipy import ndimage

from app.models.segmentation import MaskRecord, SegmentationValidationError, SourceSnapshot
from app.services.local_ai.results import LIMITS, MAX_MASK_BYTES, RENAL_CYST_ORGANS, ValidatedResults
from app.services.segmentation import nrrd
from app.services.segmentation.store import MAX_RESULT_STRUCTURES


ORGANS = RENAL_CYST_ORGANS
_BLOCK = 65536
_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def _check(cancelled):
    if cancelled():
        raise InterruptedError('Renal cyst split cancelled')


def _reject_overlap(left, right, cancelled):
    def end(mask):
        return tuple(o + n for o, n in zip(mask.offset_zyx, mask.voxels_zyx.shape))

    lo = tuple(max(a, b) for a, b in zip(left.offset_zyx, right.offset_zyx))
    hi = tuple(min(a, b) for a, b in zip(end(left), end(right)))
    if any(a >= b for a, b in zip(lo, hi)):
        return

    def shared(m):
        return m.voxels_zyx[tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, m.offset_zyx))]

    for a, b in np.nditer([shared(left), shared(right)], flags=['external_loop', 'buffered'], buffersize=_BLOCK):
        _check(cancelled)
        if np.any(a & b):
            raise SegmentationValidationError('invalid-result', 'Left and right cyst masks overlap.')


def _moments(component, cancelled):
    # Accumulate integer index sums in chunks, not three coordinate arrays
    # proportional to the number of foreground voxels.
    flat = component.ravel()
    count = 0
    sums = np.zeros(3, dtype=np.int64)
    for start in range(0, flat.size, _BLOCK):
        _check(cancelled)
        occupied = np.flatnonzero(flat[start:start + _BLOCK]) + start
        count += occupied.size
        for axis, coords in enumerate(np.unravel_index(occupied, component.shape)):
            sums[axis] += coords.sum()
    return count, sums / count


def _split_side(mask, affine, voxel_ml, masks, lesions, retained, cancelled):
    data = np.asarray(mask.voxels_zyx)
    if data.size * np.dtype(np.int32).itemsize > MAX_MASK_BYTES:
        raise SegmentationValidationError('mask-byte-limit', 'Cropped component label grid exceeds the byte limit.')
    labels, count = ndimage.label(data, structure=_CONNECTIVITY, output=np.int32)
    _check(cancelled)
    if len(masks) + count > MAX_RESULT_STRUCTURES:
        raise SegmentationValidationError('mask-count-limit', 'Too many renal cyst components.')

    # Number by the first occupied native KJI voxel, not by the bounding box
    # origin (which need not be occupied) or a library-specific label order.
    bounds = ndimage.find_objects(labels, max_label=count)
    retained += sum(prod(s.stop - s.start for s in box) for box in bounds)
    if retained > MAX_MASK_BYTES:
        raise SegmentationValidationError('mask-byte-limit', 'Aggregate lesion crops exceed the byte limit.')
    boxes = []
    for index, box in enumerate(bounds, 1):
        _check(cancelled)
        k, j, i = box
        plane = labels[k.start, j, i]
        y, x = np.unravel_index((plane == index).argmax(), plane.shape)
        boxes.append(((k.start, j.start + y, i.start + x), index, box))
    side = mask.organ_code.rsplit('_', 1)[1]
    for number, (_, index, box) in enumerate(sorted(boxes), 1):
        _check(cancelled)
        component = labels[box] == index
        n, mean_kji = _moments(component, cancelled)
        offset = tuple(o + s.start for o, s in zip(mask.offset_zyx, box))
        center = (affine @ [*(mean_kji + offset)[::-1], 1])[:3]
        lesion = replace(mask, id=uuid4().hex, label=f'{mask.label} {number}', offset_zyx=offset, voxels_zyx=component)
        masks.append(lesion)
        lesions.append(dict(mask_id=lesion.id, side=side, number=number, center_lps_mm=center.tolist(),
                            volume_ml=n * voxel_ml, voxel_count=n))
    return retained


def split_renal_cysts(source: SourceSnapshot, batch: ValidatedResults, *, cancelled) -> tuple[ValidatedResults, list[dict]]:
    _check(cancelled)
    shape = source.hu_zyx.shape
    nrrd._byte_count(shape, source.hu_zyx.dtype, LIMITS)
    affine = nrrd._affine(source.ijk_to_lps, shape)
    voxel_ml = float(abs(np.linalg.det(affine[:3, :3])) / 1000)
    if not 0 < voxel_ml or not np.isfinite(voxel_ml * prod(shape)):
        raise SegmentationValidationError('invalid-result', 'Invalid physical voxel volume.')

    if len(batch.masks) + len(batch.empty_organs) != len(ORGANS):
        raise SegmentationValidationError('invalid-result', 'Both renal sides must be accounted for exactly once.')
    by_organ = {}
    for mask in batch.masks:
        if not isinstance(mask, MaskRecord) or mask.manual_empty:
            raise SegmentationValidationError('invalid-result', 'Expected a nonempty native mask record.')
        if mask.source_key != source.key or mask.source_fingerprint != source.fingerprint:
            raise SegmentationValidationError('mask-source-mismatch', 'Cyst mask does not belong to this CT.')
        if any(o + n > full for o, n, full in zip(mask.offset_zyx, mask.voxels_zyx.shape, shape)):
            raise SegmentationValidationError('mask-out-of-bounds', 'Cyst crop extends outside the native CT.')
        by_organ[mask.organ_code] = mask
    if set((*by_organ, *batch.empty_organs)) != set(ORGANS):
        raise SegmentationValidationError('invalid-result', 'Expected one result or explicit empty for each renal side.')
    if sum(m.voxels_zyx.nbytes for m in batch.masks) > MAX_MASK_BYTES:
        raise SegmentationValidationError('mask-byte-limit', 'Aggregate organ crops exceed the byte limit.')
    if len(by_organ) == 2:
        _reject_overlap(by_organ[ORGANS[0]], by_organ[ORGANS[1]], cancelled)

    masks, lesions = [], []
    retained = 0
    for organ in ORGANS:
        if organ in by_organ:
            _check(cancelled)
            retained = _split_side(by_organ[organ], affine, voxel_ml, masks, lesions, retained, cancelled)
    _check(cancelled)
    return ValidatedResults(tuple(masks), tuple(o for o in ORGANS if o not in by_organ)), lesions
