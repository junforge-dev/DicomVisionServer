"""Only live downloads in a job's own managed spool may be served or collected."""
import os
import stat
import tempfile

import pytest
from fastapi import HTTPException

from app.schemas.dicom import DicomTagModifyRequest
from app.services.dicom_tag_job_service import DicomTagModifyJobService
from app.services.dicom_job_utils import delete_stale_temp_files


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and mode")
@pytest.mark.parametrize("fallback_available", [True, False])
def test_tag_edit_reuses_private_spool_policy_without_touching_link_target(tmp_path, monkeypatch, fallback_available):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    legacy = tmp_path / "dicomvision-tag-edit-jobs"
    alternate = tmp_path / f"{legacy.name}-{os.geteuid()}"
    target = tmp_path / "unrelated"
    target.mkdir()
    unrelated = target / ("a" * 32 + ".dcm")
    unrelated.write_bytes(b"keep")
    os.utime(unrelated, (1, 1))
    legacy.symlink_to(target, target_is_directory=True)
    if not fallback_available:
        alternate.symlink_to(target, target_is_directory=True)
    service = DicomTagModifyJobService()
    try:
        assert unrelated.read_bytes() == b"keep"
        if fallback_available:
            assert service._temp_root == alternate
            assert stat.S_IMODE(alternate.stat().st_mode) == 0o700
        else:
            assert service._temp_root is None
            with pytest.raises(HTTPException) as exc:
                service.create_job(DicomTagModifyRequest(seriesId="unused", tagPath=["00100020"], value="test"))
            assert exc.value.status_code == 503
    finally:
        service._executor.shutdown()


def test_cleanup_ignores_unrelated_32_character_filenames(tmp_path):
    original = tmp_path / ("report-" + "x" * 25 + ".zip")
    original.write_bytes(b"keep")
    os.utime(original, (1, 1))
    delete_stale_temp_files(tmp_path, max_age_seconds=60, allowed_suffixes={".zip"})
    assert original.read_bytes() == b"keep"
