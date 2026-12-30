"""Only a successfully removed upload loses its cached sources."""
import asyncio
import io
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from fastapi import HTTPException, UploadFile

from app.core.source_file import FileStamp
from app.services.dicom_cache import dicom_cache
from app.services.dicom_upload_service import DicomUploadService
from tests.test_dicom_zip_import import _create_dicom
from tests.test_upload_cleanup import _age


@pytest.fixture
def service(tmp_path):
    dicom_cache.clear()
    try:
        yield DicomUploadService(upload_root=tmp_path / "uploads", max_age_seconds=60)
    finally:
        dicom_cache.clear()


def session_file(service):
    session = service._resolve_upload_root() / uuid4().hex
    path = session / "nested" / "image.dcm"
    with service._create_upload_session(session):
        path.parent.mkdir()
        _create_dicom(path)
    _age(session)
    return path


def test_deleted_upload_retires_only_its_last_reference(service, tmp_path):
    first = session_file(service)
    second = session_file(service)
    second.write_bytes(first.read_bytes())
    external = tmp_path / "source.dcm"
    _create_dicom(external)
    first_stamp = FileStamp.from_path(first)
    shared = dicom_cache.get("same-sop", first)
    assert dicom_cache.get("same-sop", second) is shared
    dicom_cache.get(None, first)
    other = dicom_cache.get("same-sop", external)
    assert dicom_cache.stats()["entries"] == 3
    assert service._delete_upload_dir(first.parents[1])
    assert dicom_cache.registered_content_key("same-sop", first, first_stamp) is None
    assert dicom_cache.stats()["entries"] == 2
    assert dicom_cache.get("same-sop", second) is shared
    assert service.cleanup_uploads() == 1
    assert dicom_cache.get("same-sop", external) is other
    assert dicom_cache.stats()["current_bytes"] == other.byte_size
    assert dicom_cache.stats()["entries"] == 1


def test_removed_upload_already_evicted_keeps_current_lru_entry(service, tmp_path, monkeypatch):
    monkeypatch.setattr(dicom_cache, "max_entries", 1)
    expired = session_file(service)
    stamp = FileStamp.from_path(expired)
    dicom_cache.get(None, expired)
    current = tmp_path / "local.dcm"
    _create_dicom(current)
    live = dicom_cache.get(None, current)
    assert service.cleanup_uploads() == 1
    assert dicom_cache.registered_content_key(None, expired, stamp) is None
    assert dicom_cache.get(None, current) is live


def test_cancelled_staging_session_drops_observed_source(service, tmp_path, monkeypatch):
    source = tmp_path / "source.dcm"
    _create_dicom(source)
    original = dicom_cache.get("uid", source)

    def cancel(folder, *_):
        dicom_cache.get(None, folder / "image.dcm")
        raise asyncio.CancelledError()

    monkeypatch.setattr(service, "_load_uploaded_session", cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(service.upload_and_load([UploadFile(io.BytesIO(source.read_bytes()), filename="image.dcm")]))
    assert not list(service._resolve_upload_root().rglob("*.dcm"))
    assert dicom_cache.get("uid", source) is original
    assert dicom_cache.stats()["entries"] == 1


def test_failed_removal_preserves_cache_until_retry(service, monkeypatch):
    path = session_file(service)
    cached = dicom_cache.get(None, path)

    def refuse(*_):
        raise PermissionError()

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", refuse)
        assert service.cleanup_uploads() == 0
    assert dicom_cache.get(None, path) is cached
    assert service.cleanup_uploads() == 1
    assert dicom_cache.stats()["current_bytes"] == 0


@pytest.mark.parametrize("stage", ["digest", "pixels"])
@pytest.mark.parametrize("removed", [True, False])
def test_late_cache_write_after_cleanup(service, tmp_path, monkeypatch, stage, removed):
    target = session_file(service)
    path = target if removed else tmp_path / "unrelated.dcm"
    if not removed:
        _create_dicom(path)
    stamp = FileStamp.from_path(path)
    ready, resume = Event(), Event()

    def pause():
        ready.set()
        assert resume.wait(8)

    if stage == "digest":
        # Wait after closing the file so cleanup can proceed on Windows too.
        resolved = path.resolve()
        original = Path.open

        @contextmanager
        def delayed_close(file):
            with original(file, "rb") as stream:
                yield stream
            pause()

        def open_path(file, *args, **kwargs):
            if file == resolved and args == ("rb",):
                return delayed_close(file)
            return original(file, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_path)
    else:
        decode = dicom_cache._decode_source_pixels

        def delayed_decode(dataset):
            pause()
            return decode(dataset)

        monkeypatch.setattr(dicom_cache, "_decode_source_pixels", delayed_decode)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(dicom_cache.get, "uid", path)
        try:
            assert ready.wait(8)
            assert service.cleanup_uploads() == 1
        finally:
            resume.set()
        if removed:
            with pytest.raises((FileNotFoundError, HTTPException)) as caught:
                pending.result(timeout=8)
            if isinstance(caught.value, HTTPException):
                assert caught.value.status_code == 409
        else:
            assert pending.result(timeout=8).source_pixels.tolist() == [[1, 2], [3, 4]]
    assert (dicom_cache.registered_content_key("uid", path, stamp) is None) is removed
    assert dicom_cache.stats()["entries"] == (0 if removed else 1)
