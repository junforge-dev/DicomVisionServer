"""Portable cropped masks: magic, big-endian header length, SHA-256(header + bits),
UTF-8 JSON header, then contiguous C-order crops packed MSB first (one per mask).
No compression, embedded dtype, executable serialization, or file-provided IDs.
"""

from datetime import UTC, datetime
import hashlib
from itertools import chain
import json
import math
import re
import struct
from uuid import uuid4

import numpy as np

from app.models.segmentation import MaskProvenance, MaskRecord, SegmentationValidationError, SourceSnapshot


MAX_ARCHIVE_BYTES = 66 * 1024**2
MAX_RAW_BYTES = 512 * 1024**2
_MAX_HEADER = 1024**2
_MAX_MASKS = 128
_MAGIC = {1: b"DVMSK001", 2: b"DVMSK002"}
_PREFIX = struct.Struct(">8sI32s")
_HASH = re.compile(r"[a-f0-9]{64}")
_FIELDS = {"organ", "label", "color", "visible", "empty", "offset", "shape"}


def _check(ok, code="mask-archive-invalid"):
    if not ok:
        raise SegmentationValidationError(code, {
            "mask-archive-invalid": "Invalid mask archive.",
            "mask-archive-source-mismatch": "Mask archive does not match the active source.",
            "mask-archive-too-large": "Mask archive exceeds its size limit.",
        }[code])


def _binding(source, phase_key, version):
    _check(isinstance(source.fingerprint, str) and _HASH.fullmatch(source.fingerprint))
    fingerprint = source.fingerprint if version == 1 else source.archive_fingerprint
    _check(isinstance(fingerprint, str) and _HASH.fullmatch(fingerprint), "mask-archive-source-mismatch")
    if phase_key is None:
        # Multi-series group membership additionally requires a registry check by the caller.
        _check(source.key.phase_id is None and "::phase::" not in source.key.series_id,
               "mask-archive-source-mismatch")
    else:
        _check(isinstance(phase_key, str) and _HASH.fullmatch(phase_key))
    shape = source.hu_zyx.shape
    _check(len(shape) == 3 and min(shape) > 0 and source.ijk_to_lps.shape == (4, 4)
           and np.isfinite(source.ijk_to_lps).all())
    return {"fingerprint": fingerprint, "phaseKey": phase_key,
            "shape": list(shape), "affine": source.ijk_to_lps.tolist()}


def _triplet(value, minimum):
    return type(value) is list and len(value) == 3 and all(type(i) is int and i >= minimum for i in value)


def _validate_binding(binding, expected):
    _check(type(binding) is dict and binding.keys() == expected.keys())
    fp, key = binding["fingerprint"], binding["phaseKey"]
    _check(isinstance(fp, str) and _HASH.fullmatch(fp))
    _check(key is None or isinstance(key, str) and _HASH.fullmatch(key))
    affine = binding["affine"]
    _check(_triplet(binding["shape"], 1) and type(affine) is list and len(affine) == 4
           and all(type(row) is list and len(row) == 4 and all(type(v) in (int, float) for v in row)
                   for row in affine))
    _check(binding == expected, "mask-archive-source-mismatch")


def _text(value):
    return (type(value) is str and 0 < len(value) <= 4096 and value.strip()
            and all(c.isprintable() for c in value))


def _crop_size(entry, grid):
    _check(type(entry) is dict and entry.keys() == _FIELDS)
    _check(_text(entry["organ"]) and _text(entry["label"]))
    _check(type(entry["color"]) is str and re.fullmatch(r"#[0-9a-fA-F]{6}", entry["color"]))
    _check(type(entry["visible"]) is bool and type(entry["empty"]) is bool)
    shape, offset = entry["shape"], entry["offset"]
    _check(_triplet(shape, 1) and _triplet(offset, 0))
    _check(all(o + n <= limit for o, n, limit in zip(offset, shape, grid)))
    if entry["empty"]:
        _check(shape == [1, 1, 1] and offset == [0, 0, 0])
    return math.prod(shape)  # Python ints: no wrap before budgeting.


def encode_mask_archive(source: SourceSnapshot, masks: tuple[MaskRecord, ...], phase_key: str | None,
                        selected_mask_id: str | None = None) -> bytes:
    version = 2 if source.archive_fingerprint is not None else 1
    binding = _binding(source, phase_key, version)
    _check(len(masks) <= _MAX_MASKS, "mask-archive-too-large")
    entries, ids = [], {}
    raw = packed = 0
    for mask in masks:
        _check(mask.source_key == source.key and mask.source_fingerprint == source.fingerprint,
               "mask-archive-source-mismatch")
        _check(mask.id not in ids)
        ids[mask.id] = len(entries)
        entry = dict(organ=mask.organ_code, label=mask.label, color=mask.color, visible=mask.visible,
                     empty=mask.manual_empty, offset=list(mask.offset_zyx), shape=list(mask.voxels_zyx.shape))
        n = _crop_size(entry, binding["shape"])
        raw += n
        packed += (n + 7) // 8
        _check(raw <= MAX_RAW_BYTES, "mask-archive-too-large")
        entries.append(entry)
    _check(selected_mask_id is None or isinstance(selected_mask_id, str) and selected_mask_id in ids)
    header = json.dumps(dict(version=version, binding=binding, masks=entries, selected=ids.get(selected_mask_id)),
                        ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    _check(len(header) <= _MAX_HEADER and _PREFIX.size + len(header) + packed <= MAX_ARCHIVE_BYTES,
           "mask-archive-too-large")
    chunks = [header]
    digest = hashlib.sha256(header)
    for mask in masks:
        chunk = np.packbits(mask.voxels_zyx, axis=None, bitorder="big")
        digest.update(chunk)
        chunks.append(chunk)
    return b"".join([_PREFIX.pack(_MAGIC[version], len(header), digest.digest()), *chunks])


def _unique_fields(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs))
    return obj


def _canonical(bits, entry, n):
    _check(not bits[-1] & ((1 << (-n % 8)) - 1))
    if entry["empty"]:
        _check(bits[0] == 0)
        return
    # MaskRecord would silently trim loose faces. Prove all six faces occupied
    # before constructing even the first record, using bounded scratch space.
    shape = entry["shape"]
    strides = (shape[1] * shape[2], shape[2], 1)
    faces = set()
    chunk = 8192
    last = (len(bits) - 1) // chunk * chunk
    for start in chain((last,), range(0, last, chunk)):
        window = np.frombuffer(bits[start:start + chunk], dtype=np.uint8)
        positions = np.flatnonzero(np.unpackbits(window)) + start * 8
        if not positions.size:
            continue
        for axis, (stride, size) in enumerate(zip(strides, shape)):
            if (axis, 0) in faces and (axis, 1) in faces:
                continue
            indices = (positions // stride) % size
            if indices.min() == 0:
                faces.add((axis, 0))
            if indices.max() == size - 1:
                faces.add((axis, 1))
        if len(faces) == 6:
            return
    _check(False)


def decode_mask_archive(data: bytes, source: SourceSnapshot, phase_key: str | None
                        ) -> tuple[tuple[MaskRecord, ...], str | None]:
    _check(type(data) is bytes and len(data) >= _PREFIX.size)
    _check(len(data) <= MAX_ARCHIVE_BYTES, "mask-archive-too-large")
    magic, length, digest = _PREFIX.unpack_from(data)
    _check(magic in _MAGIC.values() and 0 < length <= _MAX_HEADER)
    body = memoryview(data)[_PREFIX.size:]
    _check(length <= len(body) and hashlib.sha256(body).digest() == digest)
    try:
        header = json.loads(bytes(body[:length]).decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        raise SegmentationValidationError("mask-archive-invalid", "Invalid mask archive header.") from exc
    _check(type(header) is dict and header.keys() == {"version", "binding", "selected", "masks"})
    version = header["version"]
    _check(type(version) is int and _MAGIC.get(version) == magic)
    # A version 2 mismatch never retries the older, owner-independent key.
    expected = _binding(source, phase_key, version)
    _validate_binding(header["binding"], expected)
    entries, selected = header["masks"], header["selected"]
    _check(type(entries) is list and len(entries) <= _MAX_MASKS)
    _check(selected is None or type(selected) is int and 0 <= selected < len(entries))
    chunks = []
    raw, cursor = 0, length
    for entry in entries:
        n = _crop_size(entry, expected["shape"])
        raw += n
        _check(raw <= MAX_RAW_BYTES, "mask-archive-too-large")
        end = cursor + (n + 7) // 8
        _check(end <= len(body))
        chunks.append((entry, body[cursor:end], n))
        cursor = end
    _check(cursor == len(body))
    for entry, bits, n in chunks:
        _canonical(bits, entry, n)

    provenance = MaskProvenance("mask-archive", "imported", {}, "archive", datetime.now(UTC).isoformat(), True)
    result = []
    for entry, bits, n in chunks:
        crop = np.unpackbits(np.frombuffer(bits, np.uint8), count=n).view(np.bool_).reshape(entry["shape"])
        result.append(MaskRecord(uuid4().hex, entry["organ"], entry["label"], entry["color"], entry["visible"],
                                 1, source.key, source.fingerprint, tuple(entry["offset"]), crop, provenance,
                                 manual_empty=entry["empty"]))
    return tuple(result), None if selected is None else result[selected].id
