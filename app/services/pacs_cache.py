"""Keep a PACS spool alive while the registry or a reader still owns its files."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import re
import shutil

from app.core.logging import get_logger
from app.core.upload_lease import UPLOAD_GATE_NAME, UPLOAD_LEASE_NAME, UploadLease

logger = get_logger(__name__)


@contextmanager
def pacs_source(directory: Path) -> Iterator[UploadLease]:
    with UploadLease(directory.parent / UPLOAD_GATE_NAME, blocking=True):
        if directory.is_symlink() or not directory.is_dir():
            raise OSError("Missing PACS cache directory")
        lease = UploadLease(directory / UPLOAD_LEASE_NAME)
    try:
        yield lease
    finally:
        # SeriesRegistry retains the lease on published records and their instances.
        lease.close_if_unpublished()


def remove_pacs_cache(root: Path, path: Path, *, dimse: bool) -> None:
    pattern = r"dimse-[a-f0-9]{32}" if dimse else r"[a-f0-9]{32}"
    if not re.fullmatch(pattern, path.name):
        return
    try:
        with UploadLease(root / UPLOAD_GATE_NAME, blocking=True):
            if path.is_symlink() or not path.is_dir() or path.resolve() != root.resolve() / path.name:
                return
            # Release the handle before deleting on Windows, retaining the gate
            # until deletion is complete to exclude a new owner in another process.
            with UploadLease(path / UPLOAD_LEASE_NAME):
                pass
            shutil.rmtree(path)
    except OSError:
        logger.debug("PACS cache directory still in use or unavailable")
