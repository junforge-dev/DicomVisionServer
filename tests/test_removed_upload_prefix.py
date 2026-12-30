from pathlib import Path

from app.core.source_file import FileStamp
from app.services.dicom_cache import DicomCache
from tests.test_dicom_zip_import import _create_dicom


def test_upload_removal_preserves_sibling_sharing_the_name_prefix(tmp_path: Path) -> None:
    cache = DicomCache()
    removal = tmp_path / "upload"
    sibling = tmp_path / "upload-copy"
    removal.mkdir()
    sibling.mkdir()
    removed = removal / "scan.dcm"
    kept = sibling / "scan.dcm"
    _create_dicom(removed)
    kept.write_bytes(removed.read_bytes())
    shared = cache.get("same-sop", removed)
    assert cache.get("same-sop", kept) is shared
    stamp = FileStamp.from_path(removed)
    removed.unlink()
    removal.rmdir()
    cache.discard_removed_upload(removal.resolve())
    assert cache.registered_content_key("same-sop", removed, stamp) is None
    assert cache.get("same-sop", kept) is shared
