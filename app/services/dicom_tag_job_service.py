from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import threading
from typing import Literal
from urllib.parse import quote
from uuid import uuid4

from fastapi import HTTPException

from app.core.workspace import DEFAULT_WORKSPACE_ID, WORKSPACE_QUERY_PARAM, normalize_workspace_id
from app.services.workspace_activity import workspace_activity_service
from app.services.dicom_source_guard import bind_job_source, publish_copy
from app.schemas.dicom import DicomTagModifyJobStatusResponse, DicomTagModifyRequest
from app.services.dicom_job_utils import (
    delete_stale_temp_files,
    detach_jobs,
    format_datetime,
    normalize_progress_counts,
    prepare_job_spool,
    resolve_progress_percent,
    utc_now,
)
from app.services.dicom_tag_service import DicomTagModifyArtifact, dicom_tag_service


DicomTagModifyJobState = Literal["pending", "running", "succeeded", "failed"]


@dataclass(frozen=True)
class DicomTagModifyJobArtifact:
    path: Path
    file_name: str
    media_type: str
    modified_count: int
    artifact_kind: Literal["dicom", "zip"]
    series_folder: str
    tag: str
    keyword: str
    vr: str
    data_version: str | None = None


@dataclass
class DicomTagModifyJob:
    job_id: str
    workspace_id: str
    status: DicomTagModifyJobState
    created_at: datetime
    data_version: str | None = None
    processed_count: int = 0
    total_count: int = 0
    completed_at: datetime | None = None
    error: str | None = None
    artifact: DicomTagModifyJobArtifact | None = None


class DicomTagModifyJobService:
    _MAX_RETAINED_JOBS = 64
    _ARTIFACT_MAX_AGE_SECONDS = 24 * 60 * 60
    _TEMP_ARTIFACT_SUFFIXES = {".dcm", ".zip"}

    def __init__(self, *, temp_root: Path | None = None) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dicom-tag-edit")
        self._jobs: dict[str, DicomTagModifyJob] = {}
        self._lock = threading.Lock()
        self._temp_root = prepare_job_spool("dicomvision-tag-edit-jobs", temp_root)
        self._delete_stale_temp_files()

    def create_job(
        self,
        payload: DicomTagModifyRequest,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> DicomTagModifyJobStatusResponse:
        if self._temp_root is None:
            raise HTTPException(status_code=503, detail="Private DICOM tag edit storage is unavailable")
        job_id = uuid4().hex
        normalized_workspace_id = normalize_workspace_id(workspace_id)
        payload = bind_job_source(payload, normalized_workspace_id)
        job = DicomTagModifyJob(
            job_id=job_id,
            workspace_id=normalized_workspace_id,
            status="pending",
            created_at=utc_now(),
            data_version=payload.expected_data_version,
        )
        with self._lock:
            workspace_activity_service.require_current_request(normalized_workspace_id)
            self._jobs[job_id] = job
            self._prune_locked()

        future = self._executor.submit(self._run_job, job_id, normalized_workspace_id, payload)
        workspace_activity_service.protect(normalized_workspace_id, future)
        return self.get_status(job_id, workspace_id=normalized_workspace_id)

    def get_status(
        self,
        job_id: str,
        workspace_id: str | None = None,
    ) -> DicomTagModifyJobStatusResponse:
        with self._lock:
            job = self._get_job_locked(job_id, workspace_id=workspace_id)
            if job is None:
                raise HTTPException(status_code=404, detail="DICOM tag edit job was not found")
            return self._to_response(job)

    def get_completed_artifact(
        self,
        job_id: str,
        workspace_id: str | None = None,
    ) -> DicomTagModifyJobArtifact:
        with self._lock:
            job = self._get_job_locked(job_id, workspace_id=workspace_id)
            if job is None:
                raise HTTPException(status_code=404, detail="DICOM tag edit job was not found")
            if job.status != "succeeded" or job.artifact is None:
                raise HTTPException(status_code=409, detail="DICOM tag edit job is not complete")
            artifact = job.artifact

        if not artifact.path.is_file():
            raise HTTPException(status_code=410, detail="DICOM tag edit artifact is no longer available")
        return artifact

    def clear(self, workspace_id: str | None = None) -> None:
        with self._lock:
            jobs = detach_jobs(self._jobs, workspace_id)
        for job in jobs:
            if job.artifact is not None:
                self._delete_artifact(job.artifact)

    def _run_job(self, job_id: str, workspace_id: str, payload: DicomTagModifyRequest) -> None:
        if not self._mark_running(job_id):
            return
        try:
            artifact = dicom_tag_service.modify_series_tag(
                payload,
                progress_callback=lambda processed_count, total_count: self._update_progress(
                    job_id,
                    processed_count,
                    total_count,
                ),
                workspace_id=workspace_id,
            )
            stored_artifact = self._store_artifact(job_id, artifact)
            try:
                with publish_copy(payload, workspace_id, stored_artifact.data_version):
                    self._mark_succeeded(job_id, stored_artifact)
            except Exception:
                self._delete_artifact(stored_artifact)
                raise
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
            self._mark_failed(job_id, detail)
            return
        except Exception:
            self._mark_failed(job_id, "DICOM tag edit job failed")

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

    def _mark_succeeded(self, job_id: str, artifact: DicomTagModifyJobArtifact) -> None:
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

    def _store_artifact(self, job_id: str, artifact: DicomTagModifyArtifact) -> DicomTagModifyJobArtifact:
        if self._temp_root is None:
            raise RuntimeError("Private DICOM tag edit storage is unavailable")
        suffix = ".zip" if artifact.artifact_kind == "zip" else ".dcm"
        artifact_path = self._temp_root / f"{job_id}{suffix}"
        fd = os.open(artifact_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(artifact.content)
        except OSError:
            artifact_path.unlink(missing_ok=True)
            raise
        return DicomTagModifyJobArtifact(
            path=artifact_path,
            file_name=artifact.file_name,
            media_type=artifact.media_type,
            modified_count=artifact.modified_count,
            artifact_kind="zip" if artifact.artifact_kind == "zip" else "dicom",
            series_folder=artifact.series_folder,
            data_version=artifact.data_version,
            tag=artifact.tag,
            keyword=artifact.keyword,
            vr=artifact.vr,
        )

    def _to_response(self, job: DicomTagModifyJob) -> DicomTagModifyJobStatusResponse:
        artifact = job.artifact
        artifact_url = (
            self._artifact_url(job.job_id, job.workspace_id)
            if artifact is not None and job.status == "succeeded"
            else None
        )
        return DicomTagModifyJobStatusResponse(
            jobId=job.job_id,
            dataVersion=job.data_version,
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

    def _remove_job_locked(self, job: DicomTagModifyJob) -> None:
        self._jobs.pop(job.job_id, None)
        if job.artifact is not None:
            self._delete_artifact(job.artifact)

    def _get_job_locked(self, job_id: str, workspace_id: str | None = None) -> DicomTagModifyJob | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if workspace_id is not None and job.workspace_id != normalize_workspace_id(workspace_id):
            return None
        if job.completed_at and (utc_now() - job.completed_at).total_seconds() > self._ARTIFACT_MAX_AGE_SECONDS:
            self._remove_job_locked(job)
            return None
        return job

    @staticmethod
    def _workspace_query(workspace_id: str) -> str:
        if normalize_workspace_id(workspace_id) == DEFAULT_WORKSPACE_ID:
            return ""
        return f"?{WORKSPACE_QUERY_PARAM}={quote(workspace_id, safe='')}"

    @classmethod
    def _status_url(cls, job_id: str, workspace_id: str) -> str:
        return f"/api/v1/dicom/modifyTag/jobs/{job_id}{cls._workspace_query(workspace_id)}"

    @classmethod
    def _artifact_url(cls, job_id: str, workspace_id: str) -> str:
        return f"/api/v1/dicom/modifyTag/jobs/{job_id}/artifact{cls._workspace_query(workspace_id)}"

    @staticmethod
    def _delete_artifact(artifact: DicomTagModifyJobArtifact) -> None:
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


dicom_tag_job_service = DicomTagModifyJobService()
