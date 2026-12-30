"""OS-backed upload ownership; closing the last handle releases the lease."""

import os
from pathlib import Path
from typing import BinaryIO, Literal
from weakref import finalize

if os.name == "nt":
    import msvcrt
else:
    import fcntl


UPLOAD_LEASE_NAME = ".dicomvision-source.json"
UPLOAD_GATE_NAME = ".dicomvision-cleanup.lock"


class UploadLease:
    def __init__(
        self, path: Path, *, blocking: bool = False, upload_kind: Literal["files", "archive"] | None = None,
    ) -> None:
        self._published = False
        # Neither PACS spools nor cleanup locks are user file uploads.
        self.upload_kind = upload_kind
        if path.is_symlink():
            raise OSError("Upload lock must not be a symbolic link")
        self._file: BinaryIO = path.open("a+b")
        try:
            self._file.seek(0)
            if os.name == "nt":
                # Windows byte locks can extend past EOF. Do not write/truncate
                # the file, which may already be locked by another process.
                msvcrt.locking(self._file.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BaseException:
            self._file.close()
            raise
        self._release = finalize(self, self._file.close)

    def close(self) -> None:
        self._release()

    def mark_published(self) -> None:
        # Ownership cannot be revoked: readers may outlive registry removal.
        self._published = True

    @property
    def direct_files(self) -> bool:
        return self.upload_kind == "files"

    @property
    def can_reselect(self) -> bool:
        return self.upload_kind is not None and self._published and self._release.alive

    def close_if_unpublished(self) -> bool:
        # Failed loader tracebacks can retain this object without owning data.
        if not self._published:
            self.close()
            return True
        return False

    def __enter__(self) -> "UploadLease":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def __deepcopy__(self, _memo: dict) -> "UploadLease":
        # Copies of records must share ownership, not duplicate OS handles.
        return self
