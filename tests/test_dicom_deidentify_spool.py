import os
import stat
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.schemas.dicom import DicomDeidentifyRequest
from app.services.dicom_deidentify_job_service import DicomDeidentifyJobService
from app.services.dicom_deidentify_service import DicomDeidentifyArtifact


pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and mode")
LEGACY = "dicomvision-deidentify-jobs"


@contextmanager
def service(**kwargs):
    jobs = DicomDeidentifyJobService(**kwargs)
    try:
        yield jobs
    finally:
        jobs._executor.shutdown()


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    return tmp_path / LEGACY, tmp_path / f"{LEGACY}-{os.geteuid()}"


def stale(directory):
    path = directory / ("a" * 32 + ".zip")
    path.write_bytes(b"old")
    os.utime(path, (1, 1))
    return path


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.parametrize("collision", ["foreign", "symlink", "dangling-link"])
def test_collision_uses_private_uid_spool_only(roots, monkeypatch, collision):
    legacy, fallback = roots
    target = legacy if collision == "foreign" else legacy.with_name("target")
    if collision != "dangling-link":
        target.mkdir()
        target.chmod(0o755)
        untouched = stale(target)
    if collision != "foreign":
        legacy.symlink_to(target, target_is_directory=True)
    else:
        inode = target.stat().st_ino
        real_fstat = os.fstat

        def foreign_fstat(fd):
            st = real_fstat(fd)
            return SimpleNamespace(st_uid=os.geteuid() + 1, st_mode=st.st_mode) if st.st_ino == inode else st
        monkeypatch.setattr(os, "fstat", foreign_fstat)

    with service() as jobs:
        assert jobs._temp_root == fallback
        assert mode(fallback) == 0o700 and fallback.stat().st_uid == os.geteuid()
        stored = jobs._store_artifact("b" * 32, DicomDeidentifyArtifact(
            b"synthetic", "copy.zip", "application/zip", 1, "zip", "copy"))
        assert stored.path.parent == fallback and mode(stored.path) == 0o600
    if collision == "dangling-link":
        assert not target.exists() and legacy.is_symlink()
    else:
        assert mode(target) == 0o755 and untouched.read_bytes() == b"old"
    expired = stale(fallback)
    with service() as restarted:
        assert restarted._temp_root == fallback and not expired.exists()
        assert stored.path.exists()


def test_owned_legacy_spool_is_migrated_and_cleaned(roots):
    legacy, fallback = roots
    legacy.mkdir()
    legacy.chmod(0o755)
    expired = stale(legacy)
    with service() as jobs:
        assert jobs._temp_root == legacy and mode(legacy) == 0o700
        assert not expired.exists() and not fallback.exists()


def test_no_usable_managed_spool_disables_job_not_server(roots):
    legacy, fallback = roots
    target = legacy.with_name("untrusted")
    target.mkdir()
    target.chmod(0o755)
    untouched = stale(target)
    for path in roots:
        path.symlink_to(target, target_is_directory=True)
    with service() as jobs, pytest.raises(HTTPException) as exc:
        jobs.create_job(DicomDeidentifyRequest(seriesId="unused", fieldKeys=["datesAndTimes"]))
    assert exc.value.status_code == 503
    assert untouched.exists() and mode(target) == 0o755
    assert list(target.iterdir()) == [untouched]


def test_custom_root_keeps_its_location_permissions_and_cleanup(roots):
    custom = roots[0].with_name("configured")
    custom.mkdir()
    custom.chmod(0o750)
    expired = stale(custom)
    with service(temp_root=custom) as jobs:
        assert jobs._temp_root == custom and mode(custom) == 0o750
        assert not expired.exists() and not any(path.exists() for path in roots)


def test_replaceable_temp_parent_is_not_a_private_location(roots):
    legacy, fallback = roots
    parent = legacy.parent
    saved_mode = mode(parent)
    parent.chmod(0o777)
    try:
        with service() as jobs, pytest.raises(HTTPException) as exc:
            jobs.create_job(DicomDeidentifyRequest(seriesId="unused", fieldKeys=["datesAndTimes"]))
        assert exc.value.status_code == 503
        assert not legacy.exists() and not fallback.exists()
    finally:
        parent.chmod(saved_mode)


def test_explicit_symlink_never_falls_back_or_cleans_target(roots):
    target = roots[0].with_name("target")
    target.mkdir()
    untouched = stale(target)
    custom = roots[0].with_name("configured")
    custom.symlink_to(target, target_is_directory=True)
    with pytest.raises(OSError):
        DicomDeidentifyJobService(temp_root=custom)
    assert untouched.exists() and not any(path.exists() for path in roots)
