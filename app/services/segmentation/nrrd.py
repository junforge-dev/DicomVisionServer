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
    read_scalar_nrrd,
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
