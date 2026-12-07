from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import os
import stat
import tempfile
import threading
from typing import Literal
from urllib.parse import quote
from uuid import uuid4

from fastapi import HTTPException

from app.core.logging import get_logger
from app.core.workspace import DEFAULT_WORKSPACE_ID, WORKSPACE_QUERY_PARAM, normalize_workspace_id
from app.schemas.dicom import DicomDeidentifyRequest, DicomTagModifyJobStatusResponse
from app.services.dicom_deidentify_service import DicomDeidentifyArtifact, dicom_deidentify_service
from app.services.dicom_job_utils import (
    delete_stale_temp_files,
    format_datetime,
    normalize_progress_counts,
    resolve_progress_percent,
    utc_now,
)


DicomDeidentifyJobState = Literal["pending", "running", "succeeded", "failed"]
logger = get_logger(__name__)


def _prepare_spool(path: Path, *, managed: bool) -> Path:
    if os.name != "posix":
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


def _default_spool() -> Path | None:
    name = "dicomvision-deidentify-jobs"
    if os.name != "posix":
        return _prepare_spool(Path(tempfile.gettempdir()) / name, managed=True)

    uid = os.geteuid()
    try:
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
    logger.warning("Private DICOM metadata copy spool unavailable; asynchronous copies disabled")
    return None


@dataclass(frozen=True)
class DicomDeidentifyJobArtifact:
    path: Path
    file_name: str
    media_type: str
    modified_count: int
    artifact_kind: Literal["zip"]
    series_folder: str


@dataclass
class DicomDeidentifyJob:
    job_id: str
    workspace_id: str
    status: DicomDeidentifyJobState
    created_at: datetime
    processed_count: int = 0
    total_count: int = 0
    completed_at: datetime | None = None
    error: str | None = None
    artifact: DicomDeidentifyJobArtifact | None = None


class DicomDeidentifyJobService:
    _MAX_RETAINED_JOBS = 64
    _ARTIFACT_MAX_AGE_SECONDS = 24 * 60 * 60
    _TEMP_ARTIFACT_SUFFIXES = {".zip"}

    def __init__(self, *, temp_root: Path | None = None) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dicom-deidentify")
        self._jobs: dict[str, DicomDeidentifyJob] = {}
        self._lock = threading.Lock()
        self._temp_root = _default_spool() if temp_root is None else _prepare_spool(temp_root, managed=False)
        self._delete_stale_temp_files()

    def create_job(
        self,
        payload: DicomDeidentifyRequest,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> DicomTagModifyJobStatusResponse:
        if self._temp_root is None:
            raise HTTPException(status_code=503, detail="Private DICOM metadata copy storage is unavailable")
        job_id = uuid4().hex
        normalized_workspace_id = normalize_workspace_id(workspace_id)
        job = DicomDeidentifyJob(
            job_id=job_id,
            workspace_id=normalized_workspace_id,
            status="pending",
            created_at=utc_now(),
        )
        with self._lock:
            self._jobs[job_id] = job
            self._prune_locked()

        self._executor.submit(self._run_job, job_id, normalized_workspace_id, payload)
        return self.get_status(job_id, workspace_id=normalized_workspace_id)

    def get_status(
        self,
        job_id: str,
        workspace_id: str | None = None,
    ) -> DicomTagModifyJobStatusResponse:
        with self._lock:
            job = self._get_job_locked(job_id, workspace_id=workspace_id)
            if job is None:
                raise HTTPException(status_code=404, detail="DICOM de-identification job was not found")
            return self._to_response(job)

    def get_completed_artifact(
        self,
        job_id: str,
        workspace_id: str | None = None,
    ) -> DicomDeidentifyJobArtifact:
        with self._lock:
            job = self._get_job_locked(job_id, workspace_id=workspace_id)
            if job is None:
                raise HTTPException(status_code=404, detail="DICOM de-identification job was not found")
            if job.status != "succeeded" or job.artifact is None:
                raise HTTPException(status_code=409, detail="DICOM de-identification job is not complete")
            artifact = job.artifact

        if not artifact.path.is_file():
            raise HTTPException(status_code=410, detail="DICOM de-identification artifact is no longer available")
        return artifact

    def clear(self) -> None:
        with self._lock:
            artifacts = [job.artifact for job in self._jobs.values() if job.artifact is not None]
            self._jobs.clear()
        for artifact in artifacts:
            self._delete_artifact(artifact)

    def _run_job(self, job_id: str, workspace_id: str, payload: DicomDeidentifyRequest) -> None:
        if not self._mark_running(job_id):
            return
        try:
            artifact = dicom_deidentify_service.deidentify_series(
                payload,
                progress_callback=lambda processed_count, total_count: self._update_progress(
                    job_id,
                    processed_count,
                    total_count,
                ),
                workspace_id=workspace_id,
            )
            stored_artifact = self._store_artifact(job_id, artifact)
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
            self._mark_failed(job_id, detail)
            return
        except Exception:
            self._mark_failed(job_id, "Could not create the DICOM metadata copy")
            return

        self._mark_succeeded(job_id, stored_artifact)

    def _mark_running(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            job.status = "running"
            return True

    def _update_progress(self, job_id: str, processed_count: int, total_count: int) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.processed_count, job.total_count = normalize_progress_counts(processed_count, total_count)

    def _mark_failed(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.status = "failed"
                job.error = error
                job.completed_at = utc_now()
            self._prune_locked()

    def _mark_succeeded(self, job_id: str, artifact: DicomDeidentifyJobArtifact) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                self._delete_artifact(artifact)
                return
            job.status = "succeeded"
            job.artifact = artifact
            job.total_count = max(job.total_count, artifact.modified_count)
            job.processed_count = artifact.modified_count
            job.completed_at = utc_now()
            self._prune_locked()

    def _store_artifact(self, job_id: str, artifact: DicomDeidentifyArtifact) -> DicomDeidentifyJobArtifact:
        if self._temp_root is None:
            raise RuntimeError("Private DICOM metadata copy storage is unavailable")
        artifact_path = self._temp_root / f"{job_id}.zip"
        fd = os.open(artifact_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(artifact.content)
        except OSError:
            artifact_path.unlink(missing_ok=True)
            raise
        return DicomDeidentifyJobArtifact(
            path=artifact_path,
            file_name=artifact.file_name,
            media_type=artifact.media_type,
            modified_count=artifact.modified_count,
            artifact_kind="zip",
            series_folder=artifact.series_folder,
        )

    def _to_response(self, job: DicomDeidentifyJob) -> DicomTagModifyJobStatusResponse:
        artifact = job.artifact
        artifact_url = (
            self._artifact_url(job.job_id, job.workspace_id)
            if artifact is not None and job.status == "succeeded"
            else None
        )
        return DicomTagModifyJobStatusResponse(
            jobId=job.job_id,
            status=job.status,
            statusUrl=self._status_url(job.job_id, job.workspace_id),
            artifactUrl=artifact_url,
            error=job.error,
            artifactKind=artifact.artifact_kind if artifact is not None else None,
            fileName=artifact.file_name if artifact is not None else None,
            mediaType=artifact.media_type if artifact is not None else None,
            modifiedCount=artifact.modified_count if artifact is not None else None,
            processedCount=job.processed_count,
            progressPercent=resolve_progress_percent(job.status, job.processed_count, job.total_count),
            seriesFolder=artifact.series_folder if artifact is not None else None,
            totalCount=job.total_count,
            createdAt=format_datetime(job.created_at),
            completedAt=format_datetime(job.completed_at),
        )

    def _prune_locked(self) -> None:
        now = utc_now()
        expired_jobs = [
            job
            for job in self._jobs.values()
            if job.status in {"succeeded", "failed"}
            and job.completed_at is not None
            and (now - job.completed_at).total_seconds() > self._ARTIFACT_MAX_AGE_SECONDS
        ]
        for job in expired_jobs:
            self._remove_job_locked(job)

        if len(self._jobs) <= self._MAX_RETAINED_JOBS:
            return

        final_jobs = sorted(
            (job for job in self._jobs.values() if job.status in {"succeeded", "failed"}),
            key=lambda item: item.completed_at or item.created_at,
        )
        for job in final_jobs[: max(0, len(self._jobs) - self._MAX_RETAINED_JOBS)]:
            self._remove_job_locked(job)

    def _remove_job_locked(self, job: DicomDeidentifyJob) -> None:
        self._jobs.pop(job.job_id, None)
        if job.artifact is not None:
            self._delete_artifact(job.artifact)

    def _get_job_locked(self, job_id: str, workspace_id: str | None = None) -> DicomDeidentifyJob | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if workspace_id is not None and job.workspace_id != normalize_workspace_id(workspace_id):
            return None
        return job

    @staticmethod
    def _workspace_query(workspace_id: str) -> str:
        if normalize_workspace_id(workspace_id) == DEFAULT_WORKSPACE_ID:
            return ""
        return f"?{WORKSPACE_QUERY_PARAM}={quote(workspace_id, safe='')}"

    @classmethod
    def _status_url(cls, job_id: str, workspace_id: str) -> str:
        return f"/api/v1/dicom/deidentify/jobs/{job_id}{cls._workspace_query(workspace_id)}"

    @classmethod
    def _artifact_url(cls, job_id: str, workspace_id: str) -> str:
        return f"/api/v1/dicom/deidentify/jobs/{job_id}/artifact{cls._workspace_query(workspace_id)}"

    @staticmethod
    def _delete_artifact(artifact: DicomDeidentifyJobArtifact) -> None:
        try:
            artifact.path.unlink(missing_ok=True)
        except OSError:
            pass

    def _delete_stale_temp_files(self) -> None:
        if self._temp_root is None:
            return
        delete_stale_temp_files(
            self._temp_root,
            max_age_seconds=self._ARTIFACT_MAX_AGE_SECONDS,
            allowed_suffixes=self._TEMP_ARTIFACT_SUFFIXES,
        )


dicom_deidentify_job_service = DicomDeidentifyJobService()
