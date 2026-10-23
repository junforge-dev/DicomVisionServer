"""Bounded original-grid XOR runs; history never owns full mask arrays."""
from dataclasses import dataclass, fields, is_dataclass
from collections.abc import Mapping
import json
import sys

import numpy as np

from app.models.segmentation import MaskProvenance, MaskRecord, SourceKey, SegmentationValidationError

MAX_HISTORY_BYTES = 128 * 1024 * 1024
CHUNK_VOXELS = 65536


def retained_bytes(value, seen=None):
    """Conservative Python-container accounting, including both replay and stacks."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if is_dataclass(value):
        size += sys.getsizeof(value.__dict__)
        size += sum(retained_bytes(getattr(value, f.name), seen) for f in fields(value))
    elif isinstance(value, Mapping):
        size += sum(retained_bytes(k, seen) + retained_bytes(v, seen) for k, v in value.items())
    elif isinstance(value, (tuple, list)):
        size += sum(retained_bytes(v, seen) for v in value)
    return size


def metadata(mask):
    if mask is None:
        return None
    p, key = mask.provenance, mask.source_key
    return json.dumps(dict(id=mask.id, organ_code=mask.organ_code, label=mask.label, color=mask.color,
        visible=mask.visible, source_key=dict(workspace_id=key.workspace_id, series_id=key.series_id,
            phase_id=key.phase_id, data_revision=key.data_revision), source_fingerprint=mask.source_fingerprint,
        offset_zyx=mask.offset_zyx, shape=mask.voxels_zyx.shape, manual_empty=mask.manual_empty,
        provenance=dict(engine=p.engine, model=p.model, versions=dict(p.versions), device=p.device,
                        created_at=p.created_at, manually_edited=p.manually_edited)),
        sort_keys=True, separators=(',', ':')).encode()


def values_at(mask, kji):
    result = np.zeros(len(kji), bool)
    if mask is not None:
        local = kji - mask.offset_zyx
        inside = np.all((local >= 0) & (local < mask.voxels_zyx.shape), axis=1)
        result[inside] = mask.voxels_zyx[tuple(local[inside].T)]
    return result


@dataclass(frozen=True)
class VoxelDelta:
    mask_id: str
    before: bytes | None
    after: bytes | None
    position: int
    runs: bytes  # little-endian uint64 (global KJI flat start, length) pairs


@dataclass(frozen=True)
class HistoryEntry:
    source_key: SourceKey
    deltas: tuple[VoxelDelta, ...]
    sequence: int = 0


def make_delta(before, after, shape, position, *, max_bytes=None):
    max_bytes = MAX_HISTORY_BYTES if max_bytes is None else min(max_bytes, MAX_HISTORY_BYTES)
    records = [m for m in (before, after) if m is not None]
    low = np.min([m.offset_zyx for m in records], axis=0)
    high = np.max([np.asarray(m.offset_zyx) + m.voxels_zyx.shape for m in records], axis=0)
    extent = tuple(high - low)
    payload = bytearray()
    # Flatten only the union crop, evaluating bounded coordinate chunks.
    for start in range(0, int(np.prod(extent)), CHUNK_VOXELS):
        indices = np.arange(start, min(start + CHUNK_VOXELS, int(np.prod(extent))))
        kji = np.column_stack(np.unravel_index(indices, extent)) + low
        changed = values_at(before, kji) != values_at(after, kji)
        selected = np.ravel_multi_index(kji[changed].T, shape)
        if not len(selected):
            continue
        breaks = np.flatnonzero(np.diff(selected) != 1) + 1
        if len(payload) + (len(breaks) + 1) * 16 > max_bytes:
            raise SegmentationValidationError('history-byte-limit', 'Changed voxel runs exceed the history budget.')
        first, last = np.r_[0, breaks], np.r_[breaks - 1, len(selected) - 1]
        runs = np.column_stack((selected[first], selected[last] - selected[first] + 1)).astype('<u8')
        payload.extend(runs.tobytes())
    return VoxelDelta(records[0].id, metadata(before), metadata(after), position, bytes(payload))


def restore(delta, current, shape, revision, *, forward):
    encoded = delta.after if forward else delta.before
    if encoded is None:
        return None
    data = json.loads(encoded)
    extent, offset = tuple(data.pop('shape')), tuple(data['offset_zyx'])
    voxels = np.zeros(extent, bool)
    if current is not None:
        low = np.maximum(offset, current.offset_zyx)
        high = np.minimum(np.array(offset) + extent, np.array(current.offset_zyx) + current.voxels_zyx.shape)
        if np.all(high > low):
            target = tuple(slice(int(a), int(b)) for a, b in zip(low - offset, high - offset))
            old = tuple(slice(int(a), int(b)) for a, b in zip(low - current.offset_zyx, high - current.offset_zyx))
            voxels[target] = current.voxels_zyx[old]
    for start, length in np.frombuffer(delta.runs, '<u8').reshape(-1, 2):
        for first in range(int(start), int(start + length), CHUNK_VOXELS):
            kji = np.column_stack(np.unravel_index(np.arange(first, min(first + CHUNK_VOXELS, int(start + length))), shape))
            local = kji - offset
            inside = np.all((local >= 0) & (local < extent), axis=1)
            coords = tuple(local[inside].T)
            voxels[coords] = ~voxels[coords]
    data['source_key'] = SourceKey(**data['source_key'])
    data['provenance'] = MaskProvenance(**data['provenance'])
    return MaskRecord(**data, revision=revision, voxels_zyx=voxels)
