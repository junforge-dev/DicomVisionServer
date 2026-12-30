from __future__ import annotations

from datetime import UTC, datetime
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Protocol

from app.core.logging import get_logger

logger = get_logger(__name__)


class _WorkspaceJob(Protocol):
    workspace_id: str


def detach_jobs[T: _WorkspaceJob](jobs: dict[str, T], workspace_id: str | None) -> list[T]:
    """Revoke access under the job lock. Files can be removed after unlocking."""
    ids = [key for key, job in jobs.items() if workspace_id is None or job.workspace_id == workspace_id]
    return [jobs.pop(key) for key in ids]


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamps for background job bookkeeping."""
    return datetime.now(UTC)


def format_datetime(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()


def normalize_progress_counts(processed_count: int, total_count: int) -> tuple[int, int]:
    total = max(0, total_count)
    processed = max(0, min(processed_count, total or processed_count))
    return processed, total


def resolve_progress_percent(status: str, processed_count: int, total_count: int) -> int:
    if status == "succeeded":
        return 100
    if total_count <= 0:
        return 0
    progress = max(0, round((processed_count / total_count) * 100))
    return min(100, progress)


def _prepare_spool(path: Path, *, managed: bool) -> Path:
    if os.name != "posix":
        if path.is_symlink() or path.is_junction():
            raise OSError("DICOM copy spool must be a real directory")
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        return path

    if not managed:
        path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass  # Inspect the entry itself, not the destination of a link.
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid():
            raise PermissionError("DICOM copy spool is not owned by the current user")
        if managed and stat.S_IMODE(info.st_mode) != 0o700:
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)
    return path


def prepare_job_spool(name: str, temp_root: Path | None) -> Path | None:
    """Use owner-only storage for managed DICOM copies and never clean a linked spool."""
    if temp_root is not None:
        return _prepare_spool(temp_root, managed=False)
    try:
        if os.name != "posix":
            return _prepare_spool(Path(tempfile.gettempdir()) / name, managed=True)
        uid = os.geteuid()
        parent = Path(tempfile.gettempdir()).resolve(strict=True)
        # Later writes/cleanup use paths. Other users must not be able to
        # replace an owned directory after the descriptor check (e.g. sticky /tmp).
        for ancestor in (*reversed(parent.parents), parent):
            info = ancestor.stat()
            if info.st_uid not in (0, uid) or (info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX):
                raise PermissionError("Untrusted temporary directory")
        for candidate in (name, f"{name}-{uid}"):
            try:
                return _prepare_spool(parent / candidate, managed=True)
            except OSError:
                continue
    except OSError:
        pass
    logger.warning("Private storage unavailable for %s. Asynchronous copying is disabled.", name)
    return None


def delete_stale_temp_files(
    temp_root: Path,
    *,
    max_age_seconds: int,
    allowed_suffixes: set[str],
) -> None:
    cutoff_timestamp = utc_now().timestamp() - max_age_seconds
    normalized_suffixes = {suffix.lower() for suffix in allowed_suffixes}
    for path in temp_root.iterdir():
        try:
            if not _is_stale_job_artifact(path, cutoff_timestamp, normalized_suffixes):
                continue
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _is_stale_job_artifact(path: Path, cutoff_timestamp: float, allowed_suffixes: set[str]) -> bool:
    return (
        path.suffix.lower() in allowed_suffixes
        and re.fullmatch(r"[0-9a-f]{32}", path.stem) is not None
        and not path.is_symlink()
        and path.is_file()
        and path.stat().st_mtime < cutoff_timestamp
    )
