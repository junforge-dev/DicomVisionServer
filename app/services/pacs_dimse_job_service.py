from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import tempfile
import threading
from time import monotonic
from typing import Literal
from urllib.parse import quote
from uuid import uuid4

from fastapi import HTTPException

from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.workspace import DEFAULT_WORKSPACE_ID, WORKSPACE_QUERY_PARAM, normalize_workspace_id
from app.services.workspace_activity import workspace_activity_service
from app.models.viewer import SeriesRecord
from app.schemas.dicom import LoadFolderRequest, LoadFolderResponse
from app.schemas.pacs import PacsDimseSeriesDownloadJobStatusResponse, PacsDimseSeriesDownloadRequest
from app.services.dicom_job_utils import detach_jobs, format_datetime, normalize_progress_counts, resolve_progress_percent, utc_now
from app.services.pacs_dimse_service import PacsDimseError, PacsDimseService, pacs_dimse_service
from app.services.pacs_cache import pacs_source, remove_pacs_cache
from app.services.pacs_selection import PacsSelection, PacsSelectionError
from app.services.registration_recovery import RegistrationRequest
from app.services.series_registry import series_registry


PacsDimseDownloadJobState = Literal["pending", "running", "succeeded", "failed", "cancelled"]
logger = get_logger(__name__)


@dataclass
class PacsDimseDownloadJob:
    job_id: str
    workspace_id: str
    status: PacsDimseDownloadJobState
    created_at: datetime
    processed_count: int = 0
    total_count: int = 0
    completed_at: datetime | None = None
    error: str | None = None
    folder_path: str | None = None
    load_response: LoadFolderResponse | None = None
    cancel_requested: bool = False
    publishing: bool = False
    study_instance_uid: str | None = None
    series_instance_uid: str | None = None


class PacsDimseDownloadJobService:
    _MAX_RETAINED_JOBS = 64
    _FINAL_STATUSES = {"succeeded", "failed", "cancelled"}

    def __init__(
        self,
        *,
        dimse_service: PacsDimseService | None = None,
        cache_root: Path | None = None,
        cache_max_age_seconds: int | None = None,
        cleanup_interval_seconds: int | None = None,
        start_cleanup_worker: bool = False,
    ) -> None:
        settings = get_settings()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pacs-dimse-download")
        self._jobs: dict[str, PacsDimseDownloadJob] = {}
        self._lock = threading.Lock()
        self._dimse_service = dimse_service or pacs_dimse_service
        configured_cache_root = Path(settings.pacs_wado_cache_root).expanduser() if settings.pacs_wado_cache_root else None
        self._cache_root = cache_root or configured_cache_root or Path(tempfile.gettempdir()) / "dicomvision-pacs-cache"
        self._cache_max_age_seconds = max(
            1,
            cache_max_age_seconds
            if cache_max_age_seconds is not None
            else settings.pacs_wado_cache_max_age_seconds,
        )
        self._cleanup_interval_seconds = max(
            1,
            cleanup_interval_seconds
            if cleanup_interval_seconds is not None
            else settings.pacs_wado_cache_cleanup_interval_seconds,
        )
        self._cleanup_stop_event = threading.Event()
        self._cleanup_thread: threading.Thread | None = None
        self._cleanup_schedule_lock = threading.Lock()
        self._cleanup_run_lock = threading.Lock()
        self._cleanup_future: Future[None] | None = None
        self._last_cleanup_started_at = 0.0
        self._cache_root.mkdir(parents=True, exist_ok=True)
        if start_cleanup_worker:
            self._start_cleanup_worker()
        self._schedule_cache_cleanup(force=True)

    def create_job(
        self,
        payload: PacsDimseSeriesDownloadRequest,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        *,
        registration: RegistrationRequest | None = None,
    ) -> PacsDimseSeriesDownloadJobStatusResponse:
        self._schedule_cache_cleanup()
        job_id = f"dimse-{uuid4().hex}"
        normalized_workspace_id = normalize_workspace_id(workspace_id)
        job = PacsDimseDownloadJob(
            job_id=job_id,
            workspace_id=normalized_workspace_id,
            status="pending",
            created_at=utc_now(),
        )
        with self._lock:
            workspace_activity_service.require_current_request(normalized_workspace_id)
            self._jobs[job_id] = job
            self._prune_locked()

        future = self._executor.submit(self._run_job, job_id, payload, registration)
        workspace_activity_service.protect(normalized_workspace_id, future)
        return self.get_status(job_id, workspace_id=normalized_workspace_id)

    def get_status(
        self,
        job_id: str,
        workspace_id: str | None = None,
    ) -> PacsDimseSeriesDownloadJobStatusResponse:
        with self._lock:
            job = self._get_job_locked(job_id, workspace_id=workspace_id)
            if job is None:
                raise HTTPException(status_code=404, detail="PACS download job was not found")
            return self._to_response(job)

    def cancel_job(
        self,
        job_id: str,
        workspace_id: str | None = None,
    ) -> PacsDimseSeriesDownloadJobStatusResponse:
        should_delete_cache = False
        with self._lock:
            job = self._get_job_locked(job_id, workspace_id=workspace_id)
            if job is None:
                raise HTTPException(status_code=404, detail="PACS download job was not found")
            if job.status not in self._FINAL_STATUSES and not job.publishing:
                job.cancel_requested = True
                job.status = "cancelled"
                job.error = "PACS download was cancelled."
                job.completed_at = utc_now()
                should_delete_cache = True
            response = self._to_response(job)
            self._prune_locked()

        if should_delete_cache:
            self._delete_job_cache_dir(job_id)
        return response

    def clear(self, workspace_id: str | None = None) -> None:
        with self._lock:
            detach_jobs(self._jobs, workspace_id)

    def cleanup_cache(self) -> None:
        with self._cleanup_run_lock:
            with self._cleanup_schedule_lock:
                self._last_cleanup_started_at = monotonic()
            self._prune_expired_jobs()
            self._delete_stale_cache_dirs()

    def shutdown(self) -> None:
        self._cleanup_stop_event.set()
        if self._cleanup_thread is not None:
            self._cleanup_thread.join(timeout=2)
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run_job(
        self, job_id: str, payload: PacsDimseSeriesDownloadRequest, registration: RegistrationRequest | None,
    ) -> None:
        self._mark_running(job_id)
        download_dir = self._job_cache_dir(job_id)
        try:
            if self._should_stop_cancelled_job(job_id):
                self._delete_job_cache_dir(job_id)
                return

            selection = PacsSelection(payload)
            received_count = self._dimse_service.retrieve_series(
                payload.profile,
                study_instance_uid=payload.study_instance_uid,
                series_instance_uid=payload.series_instance_uid,
                output_dir=download_dir,
                progress_callback=lambda processed, total: self._update_progress(job_id, processed, total),
                should_cancel=lambda: self._is_cancel_requested(job_id),
            )
            self._update_progress(job_id, received_count, received_count)

            if self._should_stop_cancelled_job(job_id):
                self._delete_job_cache_dir(job_id)
                return
            job_workspace_id = self._get_job_workspace_id(job_id)
            load_payload = LoadFolderRequest(folderPath=str(download_dir))

            def validate_batch(records: Iterable[SeriesRecord]) -> None:
                selection.check_batch(
                    records, payload.study_instance_uid, payload.series_instance_uid, received_count,
                )
                # Once publication starts, a late cancel must not remove files
                # that are about to become the workspace's registered source.
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is None or job.status != "running":
                        raise PacsSelectionError
                    job.publishing = True

            with pacs_source(download_dir) as lease:
                load_response = series_registry.load_folder(
                    load_payload, workspace_id=job_workspace_id, source_lease=lease,
                    registration=registration, validate_header=selection.check_header, validate_batch=validate_batch,
                )
            if not load_response.series_list:
                raise HTTPException(status_code=400, detail="Downloaded PACS series did not contain readable DICOM images")
        except (PacsDimseError, PacsSelectionError) as exc:
            if self._is_cancel_requested(job_id):
                self._delete_job_cache_dir(job_id)
                self._mark_cancelled(job_id)
            else:
                logger.warning("DIMSE operation=C-GET category=%s", type(exc).__name__)
                self._fail_job(job_id, str(exc))
            return
        except Exception as exc:
            logger.warning("DIMSE operation=C-GET category=%s", type(exc).__name__)
            self._fail_job(job_id, "PACS series download failed.")
            return

        self._mark_succeeded(job_id, str(download_dir), load_response, payload)

    def _mark_running(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job.status == "pending":
                job.status = "running"

    def _update_progress(self, job_id: str, processed_count: int, total_count: int) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status in self._FINAL_STATUSES:
                return
            job.processed_count, job.total_count = normalize_progress_counts(processed_count, total_count)

    def _fail_job(self, job_id: str, error: str) -> None:
        self._delete_job_cache_dir(job_id)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job.status != "cancelled":
                job.status = "failed"
                job.error = error
                job.completed_at = utc_now()
            self._prune_locked()

    def _mark_succeeded(
        self, job_id: str, folder_path: str, load_response: LoadFolderResponse, payload: PacsDimseSeriesDownloadRequest,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job.status != "cancelled":
                job.status = "succeeded"
                job.folder_path = folder_path
                job.load_response = load_response
                job.study_instance_uid = payload.study_instance_uid
                job.series_instance_uid = payload.series_instance_uid
                job.processed_count = max(job.processed_count, job.total_count)
                job.completed_at = utc_now()
            self._prune_locked()

    def _mark_cancelled(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job.status not in {"succeeded", "failed"}:
                job.cancel_requested = True
                job.status = "cancelled"
                job.error = job.error or "PACS download was cancelled."
                job.completed_at = job.completed_at or utc_now()
            self._prune_locked()

    def _is_cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return job is None or job.cancel_requested or job.status == "cancelled"

    def _should_stop_cancelled_job(self, job_id: str) -> bool:
        should_stop = self._is_cancel_requested(job_id)
        if should_stop:
            self._mark_cancelled(job_id)
        return should_stop

    def _to_response(self, job: PacsDimseDownloadJob) -> PacsDimseSeriesDownloadJobStatusResponse:
        load_response = job.load_response
        return PacsDimseSeriesDownloadJobStatusResponse(
            jobId=job.job_id,
            status=job.status,
            statusUrl=self._status_url(job.job_id, job.workspace_id),
            error=job.error,
            folderPath=job.folder_path,
            studyInstanceUid=job.study_instance_uid,
            seriesInstanceUid=job.series_instance_uid,
            processedCount=job.processed_count,
            progressPercent=resolve_progress_percent(job.status, job.processed_count, job.total_count),
            **(load_response.model_dump() if load_response is not None else {}),
            totalCount=job.total_count,
            createdAt=format_datetime(job.created_at),
            completedAt=format_datetime(job.completed_at),
        )

    def _prune_locked(self) -> None:
        if len(self._jobs) <= self._MAX_RETAINED_JOBS:
            return

        final_jobs = sorted(
            (job for job in self._jobs.values() if job.status in self._FINAL_STATUSES),
            key=lambda item: item.completed_at or item.created_at,
        )
        for job in final_jobs[: max(0, len(self._jobs) - self._MAX_RETAINED_JOBS)]:
            self._jobs.pop(job.job_id, None)

    def _prune_expired_jobs(self) -> None:
        cutoff_timestamp = utc_now().timestamp() - self._cache_max_age_seconds
        with self._lock:
            expired_job_ids = [
                job.job_id
                for job in self._jobs.values()
                if job.status in self._FINAL_STATUSES
                and (job.completed_at or job.created_at).timestamp() < cutoff_timestamp
            ]
            for job_id in expired_job_ids:
                self._jobs.pop(job_id, None)

    def _delete_stale_cache_dirs(self) -> None:
        cutoff_timestamp = utc_now().timestamp() - self._cache_max_age_seconds
        protected_job_ids = self._protected_job_ids()
        try:
            candidates = list(self._cache_root.iterdir())
        except OSError:
            logger.debug("failed to list PACS cache root")
            return

        for path in candidates:
            if not path.name.startswith("dimse-") or path.name in protected_job_ids:
                continue
            try:
                if not path.is_dir() or path.stat().st_mtime >= cutoff_timestamp:
                    continue
            except OSError:
                continue
            self._delete_cache_dir(path)

    def _delete_job_cache_dir(self, job_id: str) -> None:
        self._delete_cache_dir(self._job_cache_dir(job_id))

    def _delete_cache_dir(self, path: Path) -> None:
        remove_pacs_cache(self._cache_root, path, dimse=True)

    def _protected_job_ids(self) -> set[str]:
        with self._lock:
            return set(self._jobs)

    def _job_cache_dir(self, job_id: str) -> Path:
        return self._cache_root / job_id

    def _start_cleanup_worker(self) -> None:
        if self._cleanup_thread is not None:
            return
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop,
            name="pacs-dimse-cache-cleanup",
            daemon=True,
        )
        self._cleanup_thread.start()

    def _cleanup_loop(self) -> None:
        while not self._cleanup_stop_event.wait(self._cleanup_interval_seconds):
            self.cleanup_cache()

    def _schedule_cache_cleanup(self, *, force: bool = False) -> None:
        now = monotonic()
        with self._cleanup_schedule_lock:
            if self._cleanup_future is not None and not self._cleanup_future.done():
                return
            if not force and now - self._last_cleanup_started_at < self._cleanup_interval_seconds:
                return
            self._last_cleanup_started_at = now
            self._cleanup_future = self._executor.submit(self.cleanup_cache)

    def _get_job_locked(self, job_id: str, workspace_id: str | None = None) -> PacsDimseDownloadJob | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if workspace_id is not None and job.workspace_id != normalize_workspace_id(workspace_id):
            return None
        return job

    def _get_job_workspace_id(self, job_id: str) -> str:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise PacsSelectionError
            return job.workspace_id

    @staticmethod
    def _workspace_query(workspace_id: str) -> str:
        if normalize_workspace_id(workspace_id) == DEFAULT_WORKSPACE_ID:
            return ""
        return f"?{WORKSPACE_QUERY_PARAM}={quote(workspace_id, safe='')}"

    @classmethod
    def _status_url(cls, job_id: str, workspace_id: str) -> str:
        return f"/api/v1/pacs/dimse/downloadSeries/jobs/{job_id}{cls._workspace_query(workspace_id)}"


pacs_dimse_download_job_service = PacsDimseDownloadJobService(start_cleanup_worker=True)
