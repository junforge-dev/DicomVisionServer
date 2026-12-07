"""Bounded attached scalar NRRD exchange backed by radforge_core.nrrd_exchange."""

import os
from pathlib import Path
import zlib

import numpy as np
from radforge_core.errors import RadForgeValueError
from radforge_core.nrrd_exchange import (
    _MAX_SCALAR_BYTES,
    ExchangeLimits as _CoreExchangeLimits,
    ScalarNrrdVolume as NrrdVolume,
    assert_matching_nrrd_grid,
    parse_scalar_nrrd_header,
    read_scalar_nrrd,
    read_scalar_nrrd_header,
    read_scalar_nrrd_payload,
    scalar_nrrd_encoded_cap,
    validate_scalar_nrrd_affine,
    validate_scalar_nrrd_bytes,
    validate_scalar_nrrd_layout,
    write_scalar_nrrd,
)

from app.models.segmentation import SegmentationValidationError, SourceSnapshot

_MAX_BYTES = _MAX_SCALAR_BYTES


def _error(message: str) -> SegmentationValidationError:
    return SegmentationValidationError("invalid-nrrd", message)


class ExchangeLimits(_CoreExchangeLimits):
    def __post_init__(self) -> None:
        try:
            super().__post_init__()
        except RadForgeValueError as exc:
            raise _error("Exchange limits must be positive integers.") from exc


def _translate_nrrd_error(exc: RadForgeValueError) -> SegmentationValidationError:
    detail = exc.params.get("detail")
    if isinstance(detail, str) and detail:
        return _error(detail)
    if exc.code == "nrrd.voxel_limit_exceeded":
        return _error("NRRD voxel limit exceeded before allocation.")
    if exc.code == "nrrd.byte_limit_exceeded":
        return _error("NRRD uncompressed byte limit exceeded before allocation.")
    if exc.code == "nrrd.header_limit_exceeded":
        return _error("NRRD header is truncated or exceeds its byte limit.")
    return _error(str(exc))


def read_nrrd(path: Path, *, limits: ExchangeLimits) -> NrrdVolume:
    """Validate the entire bounded payload before exposing a voxel ndarray."""
    try:
        return read_scalar_nrrd(path, limits=limits, max_total_bytes=_MAX_BYTES)
    except RadForgeValueError as exc:
        raise _translate_nrrd_error(exc) from exc


def write_nrrd(path: Path, volume: NrrdVolume, *, limits: ExchangeLimits) -> None:
    """Stream bounded chunks to a sibling temp file; replace only on success."""
    try:
        write_scalar_nrrd(path, volume, limits=limits, max_total_bytes=_MAX_BYTES)
    except RadForgeValueError as exc:
        raise _translate_nrrd_error(exc) from exc


def assert_matching_grid(source: SourceSnapshot, result: NrrdVolume) -> None:
    """Require the same shape and <=0.001 mm Euclidean error at every corner."""
    try:
        assert_matching_nrrd_grid(
            source.hu_zyx.shape,
            source.ijk_to_lps,
            result.data.shape,
            result.ijk_to_lps,
        )
    except RadForgeValueError as exc:
        raise _translate_nrrd_error(exc) from exc


def _wrap_nrrd_helper(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except RadForgeValueError as exc:
        raise _translate_nrrd_error(exc) from exc


def _byte_count(shape, dtype, limits):
    return _wrap_nrrd_helper(validate_scalar_nrrd_bytes, shape, dtype, limits, max_total_bytes=_MAX_BYTES)


def _affine(value, shape):
    return _wrap_nrrd_helper(validate_scalar_nrrd_affine, value, shape)


def _read_header(stream, limits):
    return _wrap_nrrd_helper(read_scalar_nrrd_header, stream, limits)


def _parse_header(header):
    return _wrap_nrrd_helper(parse_scalar_nrrd_header, header)


def _layout(fields, limits):
    return _wrap_nrrd_helper(validate_scalar_nrrd_layout, fields, limits, max_total_bytes=_MAX_BYTES)


def _read_payload(stream, size, encoding, cap):
    return _wrap_nrrd_helper(read_scalar_nrrd_payload, stream, size, encoding, cap)


def _encoded_cap(size, header_size):
    return scalar_nrrd_encoded_cap(size, header_size, max_total_bytes=_MAX_BYTES)
