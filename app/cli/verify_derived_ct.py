"""Offline, read-only verification of a derived CT against a trusted original NIfTI.

From the server project with its normal venv provisioned:
  uv run --no-sync --with SimpleITK python -m app.cli.verify_derived_ct --dicom DIRECTORY --reference ORIGINAL.nii.gz
Only a local administrator can activate a successful digest in DICOMVISION_VERIFIED_DERIVED_CT_SHA256.
"""
import argparse
from contextlib import contextmanager
from decimal import Decimal
from fractions import Fraction
import gzip
import hashlib
from itertools import product
from math import prod
import os
from pathlib import Path
import re
import stat
import struct
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from fastapi import HTTPException
from pydicom.dataset import Dataset
from pydicom.pixels import pixel_array

from app.schemas.dicom import LoadFolderRequest
from app.services.segmentation.source import MAX_SOURCE_VOXELS, assert_source_current, verification_candidate
from app.services.series_registry import series_registry


_TYPES = {2: 'u1', 4: 'i2', 8: 'i4', 16: 'f4', 64: 'f8', 256: 'i1', 512: 'u2', 768: 'u4',
          1024: 'i8', 1280: 'u8'}
_BLOCK = 65536
_MAX_BYTES = 2 * 1024**3


def _local(value):
    if '://' in value or value.startswith(('//', '\\\\')) or Path(value).drive.startswith('\\\\'):
        raise ValueError('Only local filesystem paths are accepted.')
    path = Path(value).expanduser().absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('Symlinked inputs are not accepted.')
    return path.resolve(strict=True)


def _inventory(root):
    if not root.is_dir():
        raise ValueError('--dicom must be a directory containing exactly one complete series.')
    pending, files, entries = [root], set(), 0
    while pending:
        with os.scandir(pending.pop()) as children:
            for entry in children:
                entries += 1
                if entries > 65536:
                    raise ValueError('DICOM directory entry limit exceeded.')
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    files.add(Path(entry.path))
                else:
                    raise ValueError('DICOM directory contains a symlink or special file.')
    return files


def _layout(stream):
    # Admit only scalar single-file NIfTI-1. Validate before invoking native IO;
    # extensions, detached payloads and dimensions beyond the CT limit are refused.
    h = stream.read(352)
    if len(h) != 352 or h[344:352] != b'n+1\0\0\0\0\0':
        raise ValueError('Expected single-file NIfTI-1 without extensions.')
    endian = '<' if h[:4] == struct.pack('<i', 348) else '>'
    if struct.unpack_from(endian + 'i', h)[0] != 348:
        raise ValueError('Invalid NIfTI header.')
    dim = struct.unpack_from(endian + '8h', h, 40)
    shape = dim[1:4]
    if dim[0] != 3 or min(shape) <= 0 or any(n not in (0, 1) for n in dim[4:]) or prod(shape) > MAX_SOURCE_VOXELS:
        raise ValueError('Expected bounded three-dimensional reference grid.')
    if not any(c > 0 for c in struct.unpack_from(endian + 'hh', h, 252)):
        raise ValueError('Reference has no declared spatial transform.')
    code, bits = struct.unpack_from(endian + 'hh', h, 70)
    if code not in _TYPES:
        raise ValueError('Unsupported scalar reference type.')
    dtype = np.dtype(endian + _TYPES[code])
    offset, slope, intercept = struct.unpack_from(endian + 'fff', h, 108)
    if bits != dtype.itemsize * 8 or offset != 352 or prod(shape) * dtype.itemsize > _MAX_BYTES:
        raise ValueError('Invalid or oversized NIfTI payload.')
    if not np.isfinite([slope, intercept]).all():
        raise ValueError('Nonfinite NIfTI calibration.')
    return shape, dtype, (slope, intercept) if slope else (1., 0.), h[123] & 7


def _aligned(ct, shape, reader):
    axes = np.asarray(reader.GetDirection()).reshape(3, 3) * reader.GetSpacing()
    source = np.asarray(ct.ijk_to_lps)
    unit = source[:3, :3] / np.linalg.norm(source[:3, :3], axis=0)
    rotation = unit.T @ (axes / np.linalg.norm(axes, axis=0))
    perm = np.argmax(abs(rotation), axis=0)
    signs = np.sign(rotation[perm, np.arange(3)]).astype(int)
    if len(set(perm)) != 3 or not np.allclose(rotation, np.eye(3)[:, perm] * signs, atol=1e-5, rtol=0):
        raise ValueError('Reference is not a lossless axis permutation/flip.')
    pixels = np.asarray(ct.hu_zyx).T.transpose(perm)[tuple(slice(None, None, int(s)) for s in signs)]
    if pixels.shape != shape:
        raise ValueError('Grid shapes differ.')
    for corner in product(*[(0, n - 1) for n in shape]):
        index = np.zeros(3)
        index[perm] = np.where(signs > 0, corner, np.subtract(shape, 1) - corner)
        delta = source[:3, :3] @ index + source[:3, 3] - (axes @ corner + reader.GetOrigin())
        if not np.linalg.norm(delta) <= .001:
            raise ValueError('Physical grid corners differ by more than 0.001 mm.')
    return pixels


def _equal(stored, actual, scale):
    if not (np.isfinite(stored).all() and np.isfinite(actual).all()):
        return False
    if scale == (1., 0.) and (stored.dtype.kind == 'f' or stored.dtype.itemsize <= 4):
        # Widen both; never narrow the reference to the float32 snapshot.
        return np.array_equal(stored.astype(np.float64, copy=False), actual.astype(np.float64))
    # For scaled data and 64-bit integers, avoid a rounded intermediate that
    # could equal a candidate HU even though the calibrated rational differs.
    values, inverse = np.unique(stored, return_inverse=True)
    slope, intercept = map(Fraction, scale)
    calibrated = []
    for value in values:
        exact = Fraction(value.item()) * slope + intercept
        widened = float(exact)
        if widened != exact:
            return False
        calibrated.append(widened)
    return np.array_equal(np.asarray(calibrated)[inverse], actual)


def _check_dicom_calibration(ct, series):
    # The viewer snapshot is float32. Verify its HU against the original DS
    # decimal calibration as well, so two values rounded alike cannot pass.
    paths = {i.sop_instance_uid: i.path for i in series.instances}
    for frame, actual in zip(ct.frames, ct.hu_zyx, strict=True):
        ds = Dataset()
        stored = pixel_array(paths[frame.sop_instance_uid], ds_out=ds, raw=True,
                             specific_tags=[0x00281052, 0x00281053])
        decimals = [Decimal(str(value)) for value in (ds.RescaleSlope, ds.RescaleIntercept)]
        if any(not v.is_finite() or abs(v.as_tuple().exponent) > 512 for v in decimals):
            raise ValueError('Invalid or unsupported DICOM HU calibration.')
        scale = tuple(map(Fraction, decimals))
        if stored.shape != actual.shape or stored.dtype.kind not in 'iu':
            raise ValueError('Unexpected stored CT pixel format.')
        for start in range(0, stored.size, _BLOCK):
            part = slice(start, start + _BLOCK)
            if not _equal(stored.ravel()[part], np.asarray(actual).ravel()[part], scale):
                raise ValueError('Calibrated DICOM HU are not losslessly represented in the snapshot.')


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def _reference_snapshot(path, info):
    # The native reader takes a pathname. Give all three readers the same
    # private bytes even if the source directory is renamed during verification.
    with TemporaryDirectory(prefix='dv-ct-reference-') as tmp:
        snapshot = Path(tmp) / ('input.nii.gz' if path.suffix.lower() == '.gz' else 'input.nii')
        def opener(name, flags):
            return os.open(name, flags | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
        with open(path, 'rb', opener=opener) as source:
            if _stamp(os.fstat(source.fileno())) != _stamp(info):
                raise ValueError('Reference changed before verification.')
            digest, size = hashlib.sha256(), 0
            with snapshot.open('xb') as target:
                while block := source.read(1 << 20):
                    size += len(block)
                    if size > info.st_size:
                        raise ValueError('Reference grew during verification.')
                    target.write(block)
                    digest.update(block)
            if size != info.st_size or _stamp(os.fstat(source.fileno())) != _stamp(info):
                raise ValueError('Reference changed during verification.')
        yield snapshot, digest.hexdigest()


def verify(dicom, reference, *, confirm_mm_for=None):
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise ValueError('Offline verifier needs SimpleITK: use uv run --no-sync --with SimpleITK python -m app.cli.verify_derived_ct') from exc
    root, path = _local(dicom), _local(reference)
    info = path.stat()
    if (not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES
            or not path.name.lower().endswith(('.nii', '.nii.gz'))):
        raise ValueError('Reference must be a bounded local .nii or .nii.gz file.')
    files = _inventory(root)
    with (_reference_snapshot(path, info) as (snapshot, reference_sha),
          (gzip.open if snapshot.suffix == '.gz' else open)(snapshot, 'rb') as stream):
        shape, dtype, scale, spatial_units = _layout(stream)
        # SimpleITK interprets unspecified NIfTI distances numerically as mm.
        # That default isn't evidence of physical units for an AI approval.
        if spatial_units == 0:
            if not confirm_mm_for or not re.fullmatch('[0-9a-f]{64}', confirm_mm_for):
                raise ValueError('Reference has no spatial units; confirm millimetres from provenance before using --confirm-mm-for SHA256.')
            if reference_sha != confirm_mm_for:
                raise ValueError('Millimetre confirmation is for a different reference file.')
        elif spatial_units not in (1, 2, 3) or confirm_mm_for is not None:
            raise ValueError('Invalid spatial units or an attempt to override the declared reference units.')
        reader = sitk.ImageFileReader()
        reader.SetImageIO('NiftiImageIO')
        reader.SetFileName(str(snapshot))
        reader.ReadImageInformation()
        if reader.GetSize() != shape or reader.GetNumberOfComponents() != 1:
            raise ValueError('Reference metadata does not describe the declared scalar grid.')
        workspace = uuid4().hex
        try:
            loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)), workspace_id=workspace)
            if len(loaded.series_list) != 1:
                raise ValueError('Expected exactly one DICOM series.')
            series = series_registry.get(loaded.series_id, workspace_id=workspace)
            if {i.path for i in series.instances} != files or len(series.instances) != len(files):
                raise ValueError('Not every input file is represented exactly once.')
            ct, proof = verification_candidate(series)
            pixels = _aligned(ct, shape, reader)
            _check_dicom_calibration(ct, series)
            # NIfTI x varies fastest. The iterator buffers bounded blocks even
            # for a permuted or reversed non-contiguous candidate view.
            for block in np.nditer(pixels, order='F', flags=['external_loop', 'buffered'], buffersize=_BLOCK):
                raw = stream.read(block.size * dtype.itemsize)
                if len(raw) != block.size * dtype.itemsize or not _equal(np.frombuffer(raw, dtype), block, scale):
                    raise ValueError('Reference and candidate calibrated HU differ.')
            if stream.read(1):
                raise ValueError('Unexpected trailing NIfTI payload.')
            assert_source_current(ct, series)
            final = path.stat()
            if (_stamp(info) != _stamp(final)
                    or _inventory(root) != files or not re.fullmatch('[0-9a-f]{64}', proof)):
                raise ValueError('Inputs changed or verification proof is invalid.')
            return proof
        finally:
            series_registry.clear(workspace_id=workspace)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dicom', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--confirm-mm-for', metavar='REFERENCE_FILE_SHA256',
                        help='Confirm from trusted provenance that this exact reference with undeclared spatial units uses millimetres.')
    args = parser.parse_args(argv)
    try:
        digest = verify(args.dicom, args.reference, confirm_mm_for=args.confirm_mm_for)
    except (OSError, EOFError, ValueError, RuntimeError, OverflowError, HTTPException) as exc:
        print(f'Verification failed: {exc}', file=sys.stderr)
        return 1
    print(digest)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
