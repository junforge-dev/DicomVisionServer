import asyncio
import gc
import io
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import pytest
from fastapi import HTTPException, UploadFile

from app.core.config import Settings
from app.schemas.dicom import LoadFolderRequest
from app.services.dicom_cache import dicom_cache
from app.services.dicom_upload_service import DicomUploadService
from app.services.series_registry import series_registry
from tests.test_dicom_zip_import import _create_dicom


def _age(path: Path) -> None:
    old = time.time() - 2400
    os.utime(path, (old, old))


def _cleanup_in_other_process(root: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", "from app.services.dicom_upload_service import dicom_upload_service; dicom_upload_service.cleanup_uploads()"],
        env={**os.environ, "WEB_UPLOAD_DICOM_ROOT": str(root), "WEB_UPLOAD_MAX_AGE_SECONDS": "60"},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("archive", [False, True])
def test_live_uploaded_source_survives_age_and_other_process(tmp_path: Path, archive: bool) -> None:
    source = tmp_path / "original.dcm"
    _create_dicom(source)
    original_bytes = source.read_bytes()
    root = tmp_path / "uploads"
    service = DicomUploadService(upload_root=root, max_age_seconds=60)
    workspace = "lease-regression"
    try:
        if archive:
            archive_path = tmp_path / "study.zip"
            with ZipFile(archive_path, "w") as output:
                output.write(source, "study/1.dcm")
            response = service.load_archive_path(str(archive_path), workspace_id=workspace)
        else:
            response = asyncio.run(service.upload_and_load(
                [UploadFile(io.BytesIO(original_bytes), filename="1.dcm")], workspace_id=workspace,
            ))
        record = series_registry.get(response.series_id, workspace_id=workspace)
        session = Path(record.folder_path)
        instance = record.instances[0]
        _age(session)
        assert service.cleanup_uploads() == 0
        _cleanup_in_other_process(root)
        assert instance.path.read_bytes() == original_bytes
        dicom_cache.clear()
        assert dicom_cache.get(instance.sop_instance_uid, instance.path).source_pixels.tolist() == [[1, 2], [3, 4]]

        series_registry.clear(workspace_id="unrelated-workspace")
        assert service.cleanup_uploads() == 0
        series_registry.clear(workspace_id=workspace)
        del record
        gc.collect()
        assert service.cleanup_uploads() == 0  # An in-flight reader still holds an instance.
        del instance
        gc.collect()
        assert service.cleanup_uploads() == 1
        assert not session.exists()
        assert source.read_bytes() == original_bytes
    finally:
        series_registry.clear(workspace_id=workspace)
        dicom_cache.clear()


def test_cleanup_cannot_delete_upload_while_streaming(tmp_path: Path) -> None:
    source = tmp_path / "source.dcm"
    _create_dicom(source)
    service = DicomUploadService(upload_root=tmp_path / "uploads", max_age_seconds=60)

    class SlowUpload(UploadFile):
        async def read(self, size: int = -1) -> bytes:
            session = next(path for path in service._resolve_upload_root().iterdir() if path.is_dir())
            _age(session)
            assert service.cleanup_uploads() == 0
            return await super().read(size)

    try:
        response = asyncio.run(service.upload_and_load(
            [SlowUpload(io.BytesIO(source.read_bytes()), filename="1.dcm")], workspace_id="streaming",
        ))
        assert series_registry.get(response.series_id).instances[0].path.exists()
    finally:
        series_registry.clear(workspace_id="streaming")


def test_reloading_uploaded_source_preserves_ownership(tmp_path: Path) -> None:
    source = tmp_path / "source.dcm"
    _create_dicom(source)
    service = DicomUploadService(upload_root=tmp_path / "uploads", max_age_seconds=60)
    try:
        response = asyncio.run(service.upload_and_load(
            [UploadFile(io.BytesIO(source.read_bytes()), filename="1.dcm")], workspace_id="reload",
        ))
        session = Path(series_registry.get(response.series_id).folder_path)
        series_registry.load_folder(LoadFolderRequest(folderPath=str(session)), workspace_id="reload")
        series_registry.load_folder(LoadFolderRequest(folderPath=str(session)), workspace_id="second")
        series_registry.clear(workspace_id="reload")
        gc.collect()
        _age(session)
        assert service.cleanup_uploads() == 0
        series_registry.clear(workspace_id="second")
        gc.collect()
        assert service.cleanup_uploads() == 1
    finally:
        series_registry.clear(workspace_id="reload")
        series_registry.clear(workspace_id="second")


def test_cancelled_upload_releases_lease_and_removes_partial_data(tmp_path: Path) -> None:
    service = DicomUploadService(upload_root=tmp_path / "uploads")

    class CancelledUpload(UploadFile):
        async def read(self, size: int = -1) -> bytes:
            raise asyncio.CancelledError()

    upload = CancelledUpload(io.BytesIO(b"partial"), filename="1.dcm")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(service.upload_and_load([upload]))
    assert upload.file.closed
    assert not any(path.is_dir() for path in service._resolve_upload_root().iterdir())


@pytest.mark.parametrize("import_kind", ["raw-upload", "zip-upload", "local-zip"])
def test_unreadable_import_cleans_immediately_with_retained_exception(tmp_path: Path, import_kind: str) -> None:
    service = DicomUploadService(upload_root=tmp_path / "uploads")
    workspace = "unreadable-import"
    archive_path = tmp_path / "unreadable.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("study/1.dcm", b"not a DICOM dataset")
    archive_bytes = archive_path.read_bytes()

    with pytest.raises(HTTPException) as caught:
        if import_kind == "local-zip":
            service.load_archive_path(str(archive_path), workspace_id=workspace)
        else:
            payload = archive_bytes if import_kind == "zip-upload" else b"not a DICOM dataset"
            filename = "study.zip" if import_kind == "zip-upload" else "1.dcm"
            asyncio.run(service.upload_and_load(
                [UploadFile(io.BytesIO(payload), filename=filename)], workspace_id=workspace,
            ))

    assert caught.value.status_code == 404
    assert caught.value.__traceback__ is not None
    assert series_registry.list_all(workspace_id=workspace) == []
    # No GC, traceback clearing, TTL expiry, or subsequent cleanup sweep.
    assert not any(path.is_dir() for path in service._resolve_upload_root().iterdir())
    assert archive_path.read_bytes() == archive_bytes


def test_partial_archive_extraction_cleans_with_retained_exception(tmp_path: Path) -> None:
    service = DicomUploadService(upload_root=tmp_path / "uploads")
    archive_path = tmp_path / "unsafe.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("study/1.dcm", b"partially extracted bytes")
        archive.writestr("../escape.dcm", b"unsafe")
    archive_bytes = archive_path.read_bytes()
    with pytest.raises(HTTPException) as caught:
        service.load_archive_path(str(archive_path))
    assert caught.value.status_code == 400
    assert caught.value.__traceback__ is not None
    assert not any(path.is_dir() for path in service._resolve_upload_root().iterdir())
    assert not (tmp_path / "escape.dcm").exists()
    assert archive_path.read_bytes() == archive_bytes


def test_failed_import_before_publication_cleans_with_retained_records(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.dcm"
    _create_dicom(source)
    service = DicomUploadService(upload_root=tmp_path / "uploads")
    workspace = "before-publication"

    def fail_sort(_instances):
        raise RuntimeError("sort failure before publication")

    monkeypatch.setattr(series_registry, "_sort_instances", fail_sort)
    with pytest.raises(RuntimeError, match="sort failure") as caught:
        asyncio.run(service.upload_and_load(
            [UploadFile(io.BytesIO(source.read_bytes()), filename="1.dcm")], workspace_id=workspace,
        ))
    assert caught.value.__traceback__ is not None
    assert series_registry.list_all(workspace_id=workspace) == []
    assert not any(path.is_dir() for path in service._resolve_upload_root().iterdir())


def test_failed_import_keeps_partially_published_source_alive(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.dcm"
    _create_dicom(source)
    source_bytes = source.read_bytes()
    service = DicomUploadService(upload_root=tmp_path / "uploads", max_age_seconds=60)
    workspace = "partial-publication"

    def fail_index(_series):
        raise RuntimeError("index failure after series publication")

    monkeypatch.setattr(series_registry, "_index_series_instances", fail_index)
    try:
        with pytest.raises(RuntimeError, match="index failure") as caught:
            asyncio.run(service.upload_and_load(
                [UploadFile(io.BytesIO(source_bytes), filename="1.dcm")], workspace_id=workspace,
            ))
        record, = series_registry.list_all(workspace_id=workspace)
        session = Path(record.folder_path)
        _age(session)
        assert service.cleanup_uploads() == 0
        _cleanup_in_other_process(service._resolve_upload_root())
        assert record.instances[0].path.read_bytes() == source_bytes
        series_registry.clear(workspace_id=workspace)
        assert service.cleanup_uploads() == 0
        del record
        caught.value.__traceback__ = None
        del caught
        gc.collect()
        assert service.cleanup_uploads() == 1
    finally:
        series_registry.clear(workspace_id=workspace)


def test_upload_owner_exit_releases_source_for_cleanup(tmp_path: Path) -> None:
    source = tmp_path / "source.dcm"
    _create_dicom(source)
    root = tmp_path / "uploads"
    script = """
import asyncio, sys
from fastapi import UploadFile
from app.services.dicom_upload_service import dicom_upload_service
asyncio.run(dicom_upload_service.upload_and_load([UploadFile(open(sys.argv[1], 'rb'), filename='1.dcm')]))
print('READY', flush=True)
sys.stdin.readline()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(source)],
        env={**os.environ, "WEB_UPLOAD_DICOM_ROOT": str(root)},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    reader = ThreadPoolExecutor(max_workers=1)
    try:
        assert reader.submit(process.stdout.readline).result(timeout=30).strip() == "READY"
        session = next(path for path in root.iterdir() if path.is_dir())
        _age(session)
        service = DicomUploadService(upload_root=root, max_age_seconds=60)
        assert service.cleanup_uploads() == 0
    finally:
        process.kill()
        process.communicate(timeout=30)
        reader.shutdown(wait=True)
    assert service.cleanup_uploads() == 1
    assert not session.exists()


def test_cleanup_does_not_follow_session_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "uploads"
    root.mkdir()
    outside = tmp_path / "originals"
    outside.mkdir()
    (outside / "1.dcm").write_bytes(b"original")
    _age(outside)
    try:
        (root / f"viewer-{uuid4().hex}").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    service = DicomUploadService(upload_root=root, max_age_seconds=60)
    assert service.cleanup_uploads() == 0
    assert (outside / "1.dcm").read_bytes() == b"original"


@pytest.mark.parametrize("prefix", ["", "default-", "Viewer_1.case-a-"])
def test_upload_cleanup_deletes_stale_session_dirs(tmp_path: Path, prefix: str) -> None:
    service = DicomUploadService(
        upload_root=tmp_path,
        max_age_seconds=60,
        cleanup_interval_seconds=60,
    )
    # Legacy uploads had a UUID4 name, later a workspace prefix, before
    # the lease file became part of every new upload.
    stale_session = tmp_path / (prefix + uuid4().hex)
    fresh_session = tmp_path / (prefix + uuid4().hex)
    stale_session.mkdir()
    fresh_session.mkdir()
    (stale_session / "image.dcm").write_bytes(b"old")
    (fresh_session / "image.dcm").write_bytes(b"new")

    stale_timestamp = time.time() - 120
    os.utime(stale_session, (stale_timestamp, stale_timestamp))

    assert service.cleanup_uploads() == 1
    assert not stale_session.exists()
    assert fresh_session.exists()


@pytest.mark.parametrize("name", [
    "stale-session", "saved-workspaces", "viewer-" + "a" * 32, "not a workspace-1111111111114111a111111111111111",
])
def test_upload_cleanup_preserves_unrecognized_directories(tmp_path: Path, name: str) -> None:
    original = tmp_path / name
    original.mkdir()
    saved = original / "image.dcm"
    saved.write_bytes(b"original")
    _age(original)
    service = DicomUploadService(upload_root=tmp_path, max_age_seconds=60)
    removed = service.cleanup_uploads()
    assert saved.read_bytes() == b"original"
    assert list(original.iterdir()) == [saved]
    assert removed == 0


def test_upload_cleanup_skips_a_linked_root(tmp_path: Path) -> None:
    original = tmp_path / "originals"
    folder = original / ("viewer-" + uuid4().hex)
    folder.mkdir(parents=True)
    saved = folder / "image.dcm"
    saved.write_bytes(b"original")
    _age(folder)
    root = tmp_path / "uploads"
    try:
        root.symlink_to(original, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    service = DicomUploadService(upload_root=root, max_age_seconds=60)
    removed = service.cleanup_uploads()
    assert saved.read_bytes() == b"original"
    assert removed == 0


def test_api_docs_are_hidden_by_default_in_production() -> None:
    assert Settings(APP_ENV="production").api_docs_enabled is False


def test_web_production_defaults_do_not_expose_api_docs(monkeypatch) -> None:
    for name in ("APP_ENV", "EXPOSE_API_DOCS"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=Path(__file__).resolve().parents[1] / ".env.web.production")
    assert settings.app_env == "production"
    assert not settings.api_docs_enabled


def test_api_docs_can_be_enabled_explicitly() -> None:
    assert Settings(APP_ENV="production", EXPOSE_API_DOCS=True).api_docs_enabled is True


def test_web_upload_default_allows_complete_studies_with_more_than_one_thousand_instances() -> None:
    assert Settings().web_upload_max_files == 20_000


def test_3d_transport_settings_are_normalized_and_bounded() -> None:
    settings = Settings(
        DICOMVISION_3D_TRANSPORT="WebRTC",
        DICOMVISION_WEBRTC_VIDEO_CODEC="H264",
        DICOMVISION_WEBRTC_VIDEO_BITRATE_BPS=99_000_000,
        DICOMVISION_WEBRTC_VIDEO_FPS=120,
        DICOMVISION_WEBRTC_INITIAL_BURST_FRAMES=9,
        DICOMVISION_3D_FINAL_WEBP_METHOD="9",
    )

    assert settings.normalized_three_d_transport == "webrtc"
    assert settings.normalized_webrtc_video_codec == "h264"
    assert settings.normalized_webrtc_video_bitrate_bps == 20_000_000
    assert settings.normalized_webrtc_video_fps == 60
    assert settings.normalized_webrtc_initial_burst_frames == 3
    assert settings.normalized_three_d_final_webp_method == 6


def test_webrtc_default_frame_rate_matches_interactive_render_cadence() -> None:
    assert Settings().normalized_webrtc_video_fps == 30


def test_3d_final_webp_method_defaults_and_invalid_values_use_auto() -> None:
    assert Settings().normalized_three_d_final_webp_method == "auto"
    assert Settings(DICOMVISION_3D_FINAL_WEBP_METHOD="invalid").normalized_three_d_final_webp_method == "auto"
