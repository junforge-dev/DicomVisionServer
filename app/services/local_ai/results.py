"""Validate the entire worker batch before constructing any publishable masks."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from colorsys import hsv_to_rgb
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from uuid import uuid4

import numpy as np

from app.models.segmentation import MaskProvenance, MaskRecord, SegmentationValidationError
from app.services.segmentation import nrrd


MAX_TEMP_BYTES = 4 * 1024**3
MAX_MASK_BYTES = 512 * 1024**2
LIMITS = nrrd.ExchangeLimits(256_000_000, MAX_TEMP_BYTES, 1024**2)
RENAL_CYST_ORGANS = ('kidney_cyst_left', 'kidney_cyst_right')


def _organ_color(organ: str) -> str:
    colors = {'liver': '#45B8A5', 'spleen': '#E6AE50', 'kidney_left': '#659FE6',
              'kidney_right': '#D77EC6', 'brain': '#AB91E6', 'aorta': '#E66B72'}
    if organ in colors:
        return colors[organ]
    # Keep a structure's color independent of process hash randomization and selection order.
    digest = sha256(organ.encode('ascii')).digest()
    hue = int.from_bytes(digest[:4], 'big') / 2**32
    saturation = .45 + .3 * digest[4] / 255
    brightness = .75 + .2 * digest[5] / 255
    return '#' + ''.join(f'{round(channel * 255):02X}' for channel in hsv_to_rgb(hue, saturation, brightness))


def _invalid(code='invalid-result'):
    return SegmentationValidationError(code, code.replace('-', ' '))


def check_job_budget(root: Path, *, max_bytes=MAX_TEMP_BYTES, additional_bytes=0):
    """Count source, outputs, runtime and hidden staging; never follow links.

    The supervisor polls this while the child runs. It is a fail-closed monitor,
    not an OS disk quota: a writer can overshoot between polls before termination.
    """
    total = additional_bytes
    pending = [root]
    entries = 0
    root_identity = None
    while pending:
        directory = pending.pop()
        try:
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode):
                raise _invalid('unsafe-job-file')
            if directory == root:
                root_identity = (info.st_dev, info.st_ino)
            children = os.scandir(directory)
        except FileNotFoundError:
            if directory == root:
                raise
            # ENOENT may instead mean root loss or a dangling-link target.
            # Suppress only actual descendant absence under the original root.
            try:
                remaining = directory.lstat()
            except FileNotFoundError:
                current_root = root.lstat()
                if (not stat.S_ISDIR(current_root.st_mode)
                        or (current_root.st_dev, current_root.st_ino) != root_identity):
                    raise _invalid('unsafe-job-file')
                continue
            if not stat.S_ISDIR(remaining.st_mode):
                raise _invalid('unsafe-job-file')
            raise
        with children:
            for child in children:
                entries += 1
                if entries > 100_000:
                    raise _invalid('job-file-limit')
                try:
                    info = child.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue  # Runtime atomic rename/removal during monitoring.
                if stat.S_ISDIR(info.st_mode):
                    pending.append(Path(child.path))
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    total += info.st_size
                else:
                    raise _invalid('unsafe-job-file')
                if total > max_bytes:
                    raise _invalid('job-byte-limit')
    if total > max_bytes:
        raise _invalid('job-byte-limit')
    return total


@contextmanager
def _safe_file(path):
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise _invalid('unsafe-result-file')
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0))
    with os.fdopen(descriptor, 'rb') as stream:
        opened = os.fstat(stream.fileno())
        if ((opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
                or not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1):
            raise _invalid('unsafe-result-file')
        yield stream
        after = path.lstat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise _invalid('result-changed')


def _document(path, *, limit=65536):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise _invalid()
            result[key] = value
        return result
    with _safe_file(path) as stream:
        value = stream.read(limit + 1)
    if len(value) > limit:
        raise _invalid()
    return json.loads(value, object_pairs_hook=unique)


@dataclass(frozen=True)
class ValidatedResults:
    masks: tuple[MaskRecord, ...]
    empty_organs: tuple[str, ...]


def validate_results(root, source, *, organs, config_generation, device, engine_version,
                     max_temp_bytes=MAX_TEMP_BYTES, max_decoded_bytes=MAX_TEMP_BYTES,
                     max_mask_bytes=MAX_MASK_BYTES, allow_empty=False):
    try:
        return _validate(root, source, organs=organs, config_generation=config_generation,
                         device=device, engine_version=engine_version, max_temp_bytes=max_temp_bytes,
                         max_decoded_bytes=max_decoded_bytes, max_mask_bytes=max_mask_bytes, allow_empty=allow_empty)
    except SegmentationValidationError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
        raise _invalid() from None


def _validate(root, source, *, organs, config_generation, device, engine_version,
              max_temp_bytes, max_decoded_bytes, max_mask_bytes, allow_empty):
    check_job_budget(root, max_bytes=max_temp_bytes)
    if (not 1 <= len(organs) <= 128 or len(set(organs)) != len(organs)
            or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', organ) for organ in organs)):
        raise _invalid()
    manifest = _document(root / 'result.json')
    if (not isinstance(manifest, dict) or set(manifest) != {
            'protocol', 'config_generation', 'engine_version', 'device', 'model', 'completed_at', 'outputs'}
            or type(manifest['protocol']) is not int or manifest['protocol'] != 1
            or type(manifest['config_generation']) is not int or manifest['config_generation'] != config_generation
            or manifest['engine_version'] != engine_version
            or not re.fullmatch(r'[0-9][A-Za-z0-9.+_-]{0,63}', manifest['engine_version'])
            or device not in ('cpu', 'gpu', 'mps') or manifest['device'] != device
            or manifest['model'] != 'total-fast-297'
            or manifest['outputs'] != {organ: organ + '.nrrd' for organ in organs}):
        raise _invalid()
    completed = manifest['completed_at']
    if not isinstance(completed, str) or len(completed) > 64 or datetime.fromisoformat(completed).tzinfo is None:
        raise _invalid()
    expected_files = {organ + '.nrrd' for organ in organs}
    actual_files = {path.name for path in root.glob('*.nrrd') if path.name != 'source.nrrd'}
    if actual_files != expected_files:
        raise _invalid()
    # Validate all headers and the aggregate decoded allocation before reading
    # any payload. Reuse the strict exchange parser, never a second NRRD grammar.
    layouts = []
    decoded = 0
    for organ in organs:
        path = root / (organ + '.nrrd')
        with _safe_file(path) as stream:
            header = nrrd._read_header(stream, LIMITS)
        fields = nrrd._parse_header(header)
        shape, dtype, affine, size = nrrd._layout(fields, LIMITS)
        if dtype.kind not in ('u', 'i') or dtype.itemsize > 4:
            raise _invalid('invalid-result-dtype')
        # Zero-stride metadata view: check shape/corners without a full array.
        grid = np.broadcast_to(np.uint8(0), shape)
        nrrd.assert_matching_grid(source, nrrd.NrrdVolume(grid, affine, fields))
        decoded += size
        if decoded > min(max_decoded_bytes, MAX_TEMP_BYTES):
            raise _invalid('result-byte-limit')
        layouts.append((organ, path, header, fields, shape, dtype, size))
    crops, empty = [], []
    cropped_bytes = 0
    for organ, path, header, fields, shape, dtype, size in layouts:
        check_job_budget(root, max_bytes=max_temp_bytes)
        with _safe_file(path) as stream:
            if nrrd._read_header(stream, LIMITS) != header:
                raise _invalid('result-changed')
            payload = nrrd._read_payload(stream, size, fields['encoding'].lower(),
                                         nrrd._encoded_cap(size, len(header)))
        data = np.frombuffer(payload, dtype=dtype).reshape(shape)
        if not np.all((data == 0) | (data == 1)):
            raise _invalid('nonbinary-result')
        occupied = [np.flatnonzero(data.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
        if not occupied[0].size:
            empty.append(organ)
            continue
        offset = tuple(int(indices[0]) for indices in occupied)
        slices = tuple(slice(start, int(indices[-1]) + 1) for start, indices in zip(offset, occupied))
        crop = data[slices]
        cropped_bytes += crop.size
        if cropped_bytes > min(max_mask_bytes, MAX_MASK_BYTES):
            raise _invalid('mask-byte-limit')
        crops.append((organ, offset, crop.astype(np.bool_)))
    if not crops and not (allow_empty is True and set(organs) == set(RENAL_CYST_ORGANS)):
        raise _invalid('all-empty-results')
    check_job_budget(root, max_bytes=max_temp_bytes)
    provenance = MaskProvenance('TotalSegmentator', 'total-fast-297', {'TotalSegmentator': engine_version},
                                device, completed, False)
    masks = tuple(MaskRecord(uuid4().hex, organ, organ, _organ_color(organ), True, 1, source.key,
                             source.fingerprint, offset, crop, provenance) for organ, offset, crop in crops)
    return ValidatedResults(masks, tuple(empty))
