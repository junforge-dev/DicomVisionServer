"""Portable identity of the registered file sequence, without decoding pixels."""

from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from threading import Lock

from fastapi import HTTPException

from app.core.source_file import FileStamp
from app.schemas.workspace import SourceIdentitiesResponse, SourceIdentity
from app.services.series_registry import series_registry


MAX_ACTIVE = 2
MAX_INSTANCES = 32_768
MAX_BYTES = 16 * 1024**3
CACHE_ENTRIES = 8192
CHUNK_BYTES = 1024**2

_lock = Lock()
_active: set[str] = set()
# Keys hold neither paths nor records/upload leases. A registration version
# is an opaque process-local token and cannot recur after reload or release.
_digests: OrderedDict[tuple[object, str, int, FileStamp], bytes] = OrderedDict()


@contextmanager
def _admit(workspace: str):
    with _lock:
        if workspace in _active or len(_active) >= MAX_ACTIVE:
            raise HTTPException(429, "Source identity worker busy", headers={"Retry-After": "1"})
        _active.add(workspace)
    try:
        yield
    finally:
        with _lock:
            _active.remove(workspace)


def _changed() -> HTTPException:
    return HTTPException(409, "Registered source changed or is unavailable; reload the series")


def _check_files(files: dict[str, list[tuple[Path, FileStamp]]]) -> None:
    for group in files.values():
        for path, stamp in group:
            if FileStamp.from_stat(path.stat()) != stamp:
                raise _changed()


def _check_registration(workspace: str, version: object) -> None:
    if series_registry.registration_version(workspace) is not version:
        raise _changed()


def _read_digest(path: Path, stamp: FileStamp) -> bytes:
    # A regular file replaced with a FIFO between stat and open must not
    # monopolize a worker. Verify the opened descriptor, not just its name.
    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    digest = hashlib.sha256()
    with open(path, "rb", opener=opener) as stream:
        if FileStamp.from_stat(os.fstat(stream.fileno())) != stamp:
            raise _changed()
        remaining = stamp.size
        while remaining:
            chunk = stream.read(min(remaining, CHUNK_BYTES))
            if not chunk:
                raise _changed()
            digest.update(chunk)
            remaining -= len(chunk)
        if FileStamp.from_stat(os.fstat(stream.fileno())) != stamp:
            raise _changed()
    return digest.digest()


def _cached_digest(version: object, series_id: str, index: int, path: Path, stamp: FileStamp) -> bytes:
    key = (version, series_id, index, stamp)
    with _lock:
        if key in _digests:
            _digests.move_to_end(key)
            return _digests[key]
    value = _read_digest(path, stamp)
    with _lock:
        _digests[key] = value
        if len(_digests) > CACHE_ENTRIES:
            _digests.popitem(last=False)
    return value


def identify_sources(workspace: str, series_ids: list[str]) -> SourceIdentitiesResponse:
    with _admit(workspace):
        # Hold record references (and their upload leases) through the read,
        # but do not hold registry locks during filesystem I/O.
        with series_registry.publication_guard():
            records = {sid: series_registry.get(sid, workspace) for sid in dict.fromkeys(series_ids)}
            version = series_registry.registration_version(workspace)

        if any(s.is_virtual or not s.is_image_series or not s.instances for s in records.values()):
            raise HTTPException(422, "Source must be a nonvirtual image series with registered instances")
        if sum(len(s.instances) for s in records.values()) > MAX_INSTANCES:
            raise HTTPException(413, "Source identity instance limit exceeded")
        files: dict[str, list[tuple[Path, FileStamp]]] = {}
        total_bytes = 0
        for sid, series in records.items():
            files[sid] = []
            for instance in series.instances:
                stamp = instance.registered_stamp
                if stamp is None:
                    raise _changed()
                total_bytes += stamp.size
                if total_bytes > MAX_BYTES:
                    raise HTTPException(413, "Source identity byte limit exceeded")
                files[sid].append((instance.path, stamp))

        try:
            _check_files(files)
            sources = {}
            for sid, group in files.items():
                # Fixed-width SHA-256 leaves frame file boundaries unambiguously.
                digest = hashlib.sha256(b"DicomVision:ordered-dicom-files:v1\0")
                for index, (path, stamp) in enumerate(group):
                    _check_registration(workspace, version)
                    digest.update(_cached_digest(version, sid, index, path, stamp))
                sources[sid] = SourceIdentity(seriesId=sid, fingerprint=digest.hexdigest(), instanceCount=len(group))
            # Include cache hits and files read early in a multi-series batch.
            _check_files(files)
        except OSError as exc:
            raise _changed() from exc
        _check_registration(workspace, version)
        return SourceIdentitiesResponse(sources=[sources[sid] for sid in series_ids])
