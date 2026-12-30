"""Host-owned local inference lifetimes and atomic, explicitly targeted append.

Lock order: service -> mask workspace -> series registry -> view registry ->
authorization. Registry guards cover only final ownership checks/publication,
not source capture, file hashing, process supervision or thread joins. The slot
is nonblocking and stays on its owning worker thread (including on Windows).
"""
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
from uuid import uuid4
import weakref

from fastapi import HTTPException

from app.api.local_ai_access import LocalAiAccess, local_ai_access_guard, local_ai_operation
from app.models.segmentation import SourceKey, SegmentationValidationError
from app.schemas.local_ai import LocalAiResultSummary, LocalAiStartRequest
from app.services.segmentation.nrrd import NrrdVolume, write_nrrd
from app.services.segmentation.source import capture_source, assert_source_current
from app.services.segmentation.store import segmentation_store
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from .process import (ERROR_CODES, WorkerBusy, WorkerCancelled, WorkerCleanupError,
                      WorkerTimeout, reserve_worker, run_worker)
from .results import LIMITS, MAX_TEMP_BYTES, check_job_budget, validate_results
from .ct_pixels import inference_hu


READY_SECONDS = 30 * 60
TERMINAL = frozenset(('applied', 'cancelled', 'failed', 'discarded'))
_SERVICES = weakref.WeakSet()
_SERVICES_LOCK = threading.Lock()


def has_pending_workspace_job(workspace_id):
    """An automatic release must not cancel inference or discard an unapplied result."""
    with _SERVICES_LOCK:
        services = tuple(_SERVICES)
    for service in services:
        with service._lock:
            if workspace_id in service._preflights.values() or any(
                e.job.workspace_id == workspace_id and
                (e.job.state not in TERMINAL or (e.thread is not None and e.thread.is_alive()))
                for e in service._jobs.values()
            ):
                return True
    return False


@contextmanager
def release_local_ai_workspace(workspace_id):
    """Keep every service closed until the caller's workspace teardown succeeds."""
    with _SERVICES_LOCK:
        services = tuple(_SERVICES)
    releases = [(service, service._begin_release(workspace_id)) for service in services]
    for service, (_, entries, preflights) in releases:
        service._finish(entries, preflights)
    yield
    for service, (epoch, _, _) in releases:
        service._complete_release(workspace_id, epoch)


@dataclass(frozen=True)
class LocalAiJob:
    id: str
    workspace_id: str
    source_key: SourceKey
    state: str = 'queued'
    stage: str = 'queued'
    error: str | None = None
    result_summary: LocalAiResultSummary | None = None
    expires_at: float | None = None
    cleanup_state: str = 'clear'


@dataclass
class _Entry:
    job: LocalAiJob
    access: LocalAiAccess
    request: object
    device: str
    version: str
    cancel: threading.Event = field(default_factory=threading.Event)
    admitted: threading.Event = field(default_factory=threading.Event)
    admission_error: BaseException | None = None
    thread: threading.Thread | None = None
    source: object = None
    batch: object = None
    root: Path | None = None
    ticket: object = None
    transaction: object = None
    applied_command: tuple | None = None
    quarantined: bool = False
    cleanup_pending: bool = False
    withdrawn: bool = False
    epoch: int = 0
    history: list[str] = field(default_factory=lambda: ['queued'])


@dataclass(frozen=True)
class _Withdrawal:
    request: LocalAiStartRequest


def _target(view_id, workspace_id):
    view = view_registry.get(view_id, workspace_id=workspace_id)
    if view.view_type not in ('MPR', 'AX', 'COR', 'SAG'):
        raise HTTPException(409, 'unsupported-target')
    series = series_registry.get(view.series_id, workspace_id=workspace_id)
    if str(series.modality).upper() != 'CT':
        raise HTTPException(409, 'unsupported-modality')
    return view, series, series.series_id if series.is_virtual else None


def _ticket(series):
    owner = (series_registry.get(series.source_series_id, workspace_id=series.workspace_id)
             if series.is_virtual else series)
    files = []
    for instance in tuple(series.instances):
        info = instance.path.stat()
        files.append((str(instance.path), instance.sop_instance_uid, info.st_dev, info.st_ino,
                      info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return (id(owner), weakref.ref(owner), series.series_id, series.source_series_id, series.modality,
            series.is_image_series, series.four_d_phase_sort_value, tuple(sorted(files)))


class LocalAiJobService:
    def __init__(self, app, *, store=segmentation_store, worker=run_worker,
                 scratch_root=None, clock=time.time, max_retained_jobs=128,
                 max_temp_bytes=MAX_TEMP_BYTES, max_retained_bytes=MAX_TEMP_BYTES):
        self.app, self.store, self.worker = app, store, worker
        self.scratch_root = Path(scratch_root) if scratch_root is not None else Path(
            tempfile.mkdtemp(prefix='dicomvision-ai-jobs-'))
        self.scratch_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._owns_root = scratch_root is None
        self.clock = clock
        self.max_retained_jobs = max_retained_jobs
        self.max_temp_bytes = min(max_temp_bytes, MAX_TEMP_BYTES)
        self.max_retained_bytes = min(max_retained_bytes, MAX_TEMP_BYTES)
        self._lock = threading.RLock()
        self._jobs = {}
        self._released = set()
        self._epochs = {}
        self._submission_epochs: dict[str, tuple[str, LocalAiAccess]] = {}
        self._submissions = {}
        self._retired = {}
        self._closed = False
        self._preflights = {}
        self._stop = threading.Event()
        self._reaper = threading.Thread(target=self._reap, name='local-ai-expiry', daemon=True)
        self._reaper.start()
        with _SERVICES_LOCK:
            _SERVICES.add(self)

    def _live(self, workspace, epoch=None):
        if (self._closed or workspace in self._released
                or (epoch is not None and epoch != self._epochs.get(workspace, 0))):
            raise HTTPException(409, 'workspace-released')

    def _fresh(self, series):
        owner = (series_registry.get(series.source_series_id, workspace_id=series.workspace_id)
                 if series.is_virtual else series)
        if any(ref() is owner for ref in self._retired.get(series.workspace_id, ())):
            raise HTTPException(409, 'workspace-released')

    def _submission_epoch(self, access):
        issued = self._submission_epochs.get(access.workspace_id)
        if issued is not None:
            token, original = issued
            if (original._state is access._state and original._config is access._config
                    and original._revision == access._revision):
                return token
        token = uuid4().hex
        self._submission_epochs[access.workspace_id] = (token, access)
        return token

    @staticmethod
    def _public(entry):
        return replace(entry.job, cleanup_state=(
            'quarantined' if entry.quarantined else 'pending' if entry.cleanup_pending else 'clear'))

    @contextmanager
    def _admission(self, access, epoch=None):
        with self._lock:
            self._live(access.workspace_id, epoch)
            with local_ai_access_guard(self.app, access):
                yield

    def target(self, access, view_id):
        done = threading.Event()
        with self._admission(access):
            epoch = self._epochs.get(access.workspace_id, 0)
            self._preflights[done] = access.workspace_id
        try:
            # The existing capture API is the geometry/calibration authority.
            # Serialize even preflight captures with the cross-process slot;
            # return metadata only and retain no source arrays after this call.
            with local_ai_operation(self.app, access), reserve_worker(admission=lambda: self._admission(access, epoch)):
                view, series, phase = _target(view_id, access.workspace_id)
                with self._lock:
                    self._fresh(series)
                source = capture_source(series, phase_id=phase)
                ticket = _ticket(series)
                assert_source_current(source, series)
                with self._lock, self.store.publication_guard(access.workspace_id), \
                        series_registry.publication_guard(), view_registry.publication_guard():
                    with self._admission(access, epoch):
                        current_view, current, current_phase = _target(view_id, access.workspace_id)
                        self._fresh(current)
                        if current_view is not view or _ticket(current) != ticket or current_phase != phase:
                            raise HTTPException(409, 'source-not-current')
                        return dict(eligible=True, reason=None, source_key=source.key,
                                    collection_revision=self.store.list(source.key).revision,
                                    submission_epoch=self._submission_epoch(access),
                                    withdrawal_idle=all(self._settled(e) for e in self._jobs.values()
                                                        if e.job.workspace_id == access.workspace_id))
        except SegmentationValidationError as exc:
            return dict(eligible=False, reason=exc.code, source_key=None, collection_revision=None)
        except HTTPException as exc:
            if exc.status_code == 409 and exc.detail in ('unsupported-target', 'unsupported-modality'):
                return dict(eligible=False, reason=exc.detail, source_key=None, collection_revision=None)
            raise
        finally:
            with self._lock:
                self._preflights.pop(done, None)
            done.set()

    def _submission_key(self, access, request):
        issued = self._submission_epochs.get(access.workspace_id)
        if issued is None or request.submission_epoch != issued[0]:
            raise HTTPException(409, 'workspace-released')
        # An unseen command is still bound to the grant that issued its epoch.
        with local_ai_access_guard(self.app, issued[1]):
            return (access.workspace_id, request.submission_id)

    @staticmethod
    def _settled(entry):
        return (entry.job.state in TERMINAL and not entry.thread.is_alive() and
                not entry.quarantined and not entry.cleanup_pending and entry.root is None)

    def withdraw(self, access, request, *, receipt=False):
        if request.submission_id is None:
            raise HTTPException(422, 'invalid-submission')
        with self._lock:
            with self._admission(access):
                key = self._submission_key(access, request)
                previous = self._submissions.get(key)
                if previous is None:
                    if len(self._submissions) >= self.max_retained_jobs:
                        raise HTTPException(409, 'job-retention-limit')
                    previous = self._submissions[key] = _Withdrawal(request.model_copy(deep=True))
                if previous.request != request:
                    raise HTTPException(409, 'idempotency-conflict')
                if isinstance(previous, _Withdrawal):
                    return dict(submission_id=request.submission_id, job_id=None, settled=True) if receipt else True
                with local_ai_access_guard(self.app, previous.access):
                    previous.withdrawn = True
                    previous.cancel.set()
            if previous.job.id in self._jobs:
                self.cancel(access, previous.job.id)
            return (dict(submission_id=request.submission_id, job_id=previous.job.id,
                         settled=self._settled(previous)) if receipt else True)

    def start(self, access, request):
        # Freeze the validated public request before handing it to another thread.
        request = request.model_copy(deep=True)
        with self._lock:
            self._sweep()
            with self._admission(access):
                submission = None
                if request.submission_id is not None:
                    submission = self._submission_key(access, request)
                    previous = self._submissions.get(submission)
                    if previous is not None:
                        if previous.request != request:
                            raise HTTPException(409, 'idempotency-conflict')
                        if isinstance(previous, _Withdrawal) or previous.withdrawn:
                            raise HTTPException(409, 'submission-withdrawn')
                        with local_ai_access_guard(self.app, previous.access):
                            if previous.ticket is not None:
                                _, current, phase = _target(request.view_id, access.workspace_id)
                                self._fresh(current)
                                if phase != request.phase_id or _ticket(current) != previous.ticket:
                                    raise HTTPException(409, 'source-not-current')
                        entry = (None if previous.admission_error is not None
                                 and not previous.thread.is_alive() else previous)
                    else:
                        entry = None
                else:
                    entry = None
            if entry is None:
                entry = self._start_new(access, request, submission)
        # Neither authorization nor service locks are held across this handshake.
        entry.admitted.wait()
        if entry.admission_error is not None:
            entry.thread.join()
            with self._lock:
                self._jobs.pop(entry.job.id, None)
            raise entry.admission_error
        with self._lock:
            with self._admission(access, entry.epoch), local_ai_access_guard(self.app, entry.access):
                return self._public(entry)

    def _start_new(self, access, request, submission):
        # Caller holds the service lock. Submission entries are never evicted
        # within an epoch, so a late retry cannot start a second worker.
        with self._lock:
            with self._admission(access), local_ai_access_guard(self.app, access) as state:
                capabilities = state.capabilities
                if (request.config_generation != access._config.generation or capabilities is None
                        or capabilities.config_generation != request.config_generation or not capabilities.model_ready):
                    raise HTTPException(409, 'local_ai_not_ready')
                if any(organ not in capabilities.organs for organ in request.organs):
                    raise HTTPException(422, 'invalid-organs')
                device = capabilities.devices[0] if request.device == 'auto' else request.device
                if device not in capabilities.devices:
                    raise HTTPException(422, 'device-unavailable')
            if any(item.job.workspace_id == access.workspace_id and
                   (item.cleanup_pending or item.quarantined) for item in self._jobs.values()):
                raise HTTPException(409, 'cleanup-pending')
            self._trim()
            if (len(self._jobs) >= self.max_retained_jobs or
                    (submission is not None and submission not in self._submissions
                     and len(self._submissions) >= self.max_retained_jobs)):
                raise HTTPException(409, 'job-retention-limit')
            key = SourceKey(access.workspace_id, request.series_id, request.phase_id, request.data_revision)
            entry = _Entry(LocalAiJob(uuid4().hex, access.workspace_id, key), access, request,
                           device, capabilities.engine_version, epoch=self._epochs.get(access.workspace_id, 0))
            self._jobs[entry.job.id] = entry
            if submission is not None:
                self._submissions[submission] = entry
            entry.thread = threading.Thread(target=self._run, args=(entry,), name='local-ai-job', daemon=True)
            entry.thread.start()
            return entry

    def _set(self, entry, state, **values):
        if entry.job.state != state:
            entry.history.append(state)
        entry.job = replace(entry.job, state=state, stage=state, **values)

    def _stage(self, entry, stage):
        order = ('queued', 'preparing', 'running', 'validating')
        with self._lock:
            if entry.job.state in order and stage in order and order.index(stage) > order.index(entry.job.state):
                self._set(entry, stage)

    def _monitor(self, entry):
        if entry.cancel.is_set():
            raise WorkerCancelled('cancelled')
        check_job_budget(entry.root, max_bytes=self.max_temp_bytes)

    def _run(self, entry):
        try:
            with local_ai_operation(self.app, entry.access) as cancel:
                with self._lock:
                    if entry.cancel.is_set():
                        cancel.set()
                    entry.cancel = cancel
                with reserve_worker(admission=lambda: self._admission(entry.access, entry.epoch)) as reservation:
                    try:
                        with self._admission(entry.access, entry.epoch):
                            if cancel.is_set():
                                raise WorkerCancelled('cancelled')
                            entry.admitted.set()
                            self._set(entry, 'preparing')
                        view, series, phase = _target(entry.request.view_id, entry.job.workspace_id)
                        with self._lock:
                            self._fresh(series)
                        if series.series_id != entry.request.series_id or phase != entry.request.phase_id:
                            raise HTTPException(409, 'target-mismatch')
                        source = capture_source(series, phase_id=phase)
                        if source.key != entry.job.source_key:
                            raise HTTPException(409, 'source-not-current')
                        with self._lock:
                            entry.source, entry.ticket = source, _ticket(series)
                            self._check_retention()
                        entry.root = Path(tempfile.mkdtemp(prefix='job-', dir=self.scratch_root))
                        self._monitor(entry)
                        # Reserve a conservative header allowance before the codec
                        # creates its sibling staging file; the source is raw float32.
                        check_job_budget(entry.root, max_bytes=self.max_temp_bytes,
                                         additional_bytes=source.hu_zyx.nbytes + LIMITS.max_header_bytes)
                        write_nrrd(entry.root / 'source.nrrd', NrrdVolume(inference_hu(source), source.ijk_to_lps, {}),
                                   limits=LIMITS)
                        manifest = entry.root / 'manifest.json'
                        manifest.write_text(json.dumps(dict(protocol=1, config_generation=entry.request.config_generation,
                                            organs=entry.request.organs, device=entry.request.device)), encoding='ascii')
                        self._monitor(entry)
                        try:
                            result = self.worker(entry.access._config, manifest_path=manifest, cancel=cancel,
                                on_stage=lambda stage: self._stage(entry, stage),
                                admission=lambda: self._admission(entry.access, entry.epoch), reservation=reservation,
                                monitor=lambda: self._monitor(entry))
                        except BaseException as exc:
                            entry.quarantined = reservation.quarantined or isinstance(exc, WorkerCleanupError)
                            raise
                        self._monitor(entry)
                        if result.returncode:
                            reason = result.diagnostic_tail if result.diagnostic_tail in ERROR_CODES else 'inference_failed'
                            raise SegmentationValidationError(reason, reason)
                        self._stage(entry, 'validating')
                        renal = entry.request.analysis_kind == 'renal_cysts'
                        batch = validate_results(entry.root, source, organs=tuple(entry.request.organs),
                            config_generation=entry.request.config_generation, device=entry.device,
                            engine_version=entry.version, max_temp_bytes=self.max_temp_bytes, allow_empty=renal)
                        organs = tuple(mask.organ_code for mask in batch.masks)
                        lesions = None
                        if renal:
                            from .renal_cysts import split_renal_cysts
                            batch, lesions = split_renal_cysts(source, batch, cancelled=cancel.is_set)
                        summary = LocalAiResultSummary(organs=organs, empty_organs=batch.empty_organs,
                                                       renal_lesions=lesions)
                        assert_source_current(source, series_registry.get(source.key.series_id,
                                                                         workspace_id=source.key.workspace_id))
                        self._monitor(entry)
                        with self._admission(entry.access, entry.epoch):
                            if cancel.is_set():
                                raise WorkerCancelled('cancelled')
                            entry.batch = batch
                            self._check_retention()
                            self._set(entry, 'ready', expires_at=self.clock() + READY_SECONDS,
                                      result_summary=summary)
                    except BaseException:
                        # Attempt cleanup before unlocking. Confirmed-dead scratch
                        # failures retain ownership for retry; process quarantine
                        # instead retains both the slot and uncertain assets.
                        self._cleanup(entry)
                        raise
        except BaseException as exc:
            with self._lock:
                if not entry.admitted.is_set():
                    entry.admission_error = exc
                cancelled = (entry.cancel.is_set() or isinstance(exc, WorkerCancelled)) and not isinstance(
                    exc, WorkerCleanupError)
                error = ('worker_timeout' if isinstance(exc, WorkerTimeout) else
                         'cleanup-failed' if isinstance(exc, WorkerCleanupError) else
                         exc.code if isinstance(exc, SegmentationValidationError) else
                         exc.detail if isinstance(exc, HTTPException) else 'job-failed')
                self._set(entry, 'cancelled' if cancelled else 'failed', error=None if cancelled else error,
                          expires_at=None)
        finally:
            entry.admitted.set()

    def _cleanup(self, entry):
        try:
            self._remove_scratch(entry)
        except WorkerCleanupError:
            with self._lock:
                entry.cleanup_pending = not entry.quarantined
                self._set(entry, 'failed', error='cleanup-failed', expires_at=None)
            raise
        entry.cleanup_pending = False
        entry.source, entry.batch = None, None

    def _check_retention(self):
        # Count all references we retain, including failed sources and applied
        # transaction masks. Shared array objects are counted only once.
        arrays = {}
        for entry in self._jobs.values():
            if entry.source is not None:
                for array in (entry.source.hu_zyx, entry.source.ijk_to_lps):
                    arrays[id(array)] = array.nbytes
                for packed in entry.source.stored_padding_planes.values():
                    arrays[id(packed)] = len(packed)
            masks = list(entry.batch.masks) if entry.batch is not None else []
            if entry.transaction is not None:
                masks.extend(mask for change in entry.transaction.changes
                             for mask in (change.before, change.after) if mask is not None)
            for mask in masks:
                arrays[id(mask.voxels_zyx)] = mask.voxels_zyx.nbytes
        if sum(arrays.values()) > self.max_retained_bytes:
            raise SegmentationValidationError('result-retention-limit', 'result retention limit')

    def _remove_scratch(self, entry):
        if entry.quarantined:
            raise WorkerCleanupError('process_tree_cleanup_unresolved')
        if entry.root is not None:
            try:
                shutil.rmtree(entry.root)
            except FileNotFoundError:
                pass
            except OSError:
                raise WorkerCleanupError('job_cleanup_failed') from None
            entry.root = None

    def _owned(self, access, job_id):
        with local_ai_access_guard(self.app, access):
            entry = self._jobs.get(job_id)
            if entry is None or entry.job.workspace_id != access.workspace_id:
                raise HTTPException(404, 'job-not-found')
        return entry

    def _sweep(self):
        for entry in self._jobs.values():
            if entry.cleanup_pending and not entry.quarantined and not entry.thread.is_alive():
                try:
                    self._cleanup(entry)
                except WorkerCleanupError:
                    pass
            if entry.job.state != 'ready':
                continue
            reason = None
            try:
                with self._admission(entry.access, entry.epoch):
                    pass
                current = series_registry.get(entry.job.source_key.series_id, workspace_id=entry.job.workspace_id)
                if _ticket(current) != entry.ticket:
                    reason = 'source-not-current'
            except (HTTPException, OSError):
                reason = 'source-not-current'
            if entry.cancel.is_set() or reason or self.clock() >= entry.job.expires_at:
                try:
                    self._cleanup(entry)
                except WorkerCleanupError:
                    self._set(entry, 'failed', error='cleanup-failed', expires_at=None)
                else:
                    self._set(entry, 'cancelled' if entry.cancel.is_set() else 'failed' if reason else 'discarded',
                              error=reason or ('result-expired' if not entry.cancel.is_set() else None), expires_at=None)

    def _trim(self):
        for job_id, entry in list(self._jobs.items()):
            if len(self._jobs) < self.max_retained_jobs:
                break
            if (entry.job.state in TERMINAL and not entry.thread.is_alive() and entry.root is None
                    and entry.source is None and entry.batch is None and not entry.quarantined
                    and not any(item is entry for item in self._submissions.values())):
                self._jobs.pop(job_id)

    def _reap(self):
        while not self._stop.wait(1):
            with self._lock:
                self._sweep()

    def get(self, access, job_id):
        with self._lock:
            entry = self._owned(access, job_id)
            self._sweep()
            return self._public(entry)

    def cancel(self, access, job_id):
        with self._lock:
            entry = self._owned(access, job_id)
            if entry.job.state not in TERMINAL:
                entry.cancel.set()
                if entry.job.state == 'ready':
                    self._cleanup(entry)
                    self._set(entry, 'cancelled', expires_at=None)
                # Active workers publish cancelled only after supervision and
                # scratch cleanup; a signal is not a completed terminal state.
            return self._public(entry)

    def discard(self, access, job_id):
        with self._lock:
            entry = self._owned(access, job_id)
            self._sweep()
            if entry.job.state == 'ready':
                self._cleanup(entry)
                self._set(entry, 'discarded', expires_at=None)
            elif entry.job.state not in TERMINAL:
                raise HTTPException(409, 'job-not-ready')
            return self._public(entry)

    def apply(self, access, job_id, *, view_id, expected_source_revision,
              expected_collection_revision, idempotency_key):
        command = (view_id, expected_source_revision, expected_collection_revision, idempotency_key)
        with self._lock:
            entry = self._owned(access, job_id)
            self._live(access.workspace_id, entry.epoch)
            self._sweep()
            if entry.job.state not in ('ready', 'applied'):
                raise HTTPException(409, 'job-not-ready')
            if entry.job.result_summary is not None and entry.job.result_summary.renal_lesions == ():
                raise HTTPException(409, 'no-renal-lesions')
            source, batch = entry.source, entry.batch
        # File hashing deliberately outside service/registry/authorization locks.
        if source is not None:
            try:
                series = series_registry.get(source.key.series_id, workspace_id=access.workspace_id)
                assert_source_current(source, series)
            except (HTTPException, SegmentationValidationError):
                with self._lock:
                    if entry.job.state == 'ready':
                        self._cleanup(entry)
                        self._set(entry, 'failed', error='source-not-current', expires_at=None)
                raise HTTPException(409, 'source-not-current') from None
        # Scratch deletion is fallible. Do it before the atomic publication,
        # outside authorization/registries, retaining the validated in-memory
        # batch for retry if the collection revision later conflicts.
        with self._lock:
            if entry.job.state == 'ready':
                self._remove_scratch(entry)
        with self._lock, self.store.publication_guard(access.workspace_id), \
                series_registry.publication_guard(), view_registry.publication_guard():
            self._live(access.workspace_id, entry.epoch)
            if entry.job.state not in ('ready', 'applied'):
                raise HTTPException(409, 'job-not-ready')
            view, current, phase = _target(view_id, access.workspace_id)
            self._fresh(current)
            key = entry.job.source_key
            if current.series_id != key.series_id or phase != key.phase_id or expected_source_revision != key.data_revision:
                raise HTTPException(409, 'target-mismatch')
            if _ticket(current) != entry.ticket:
                self._cleanup(entry)
                self._set(entry, 'failed', error='source-not-current', expires_at=None)
                raise HTTPException(409, 'source-not-current')
            with local_ai_access_guard(self.app, access), local_ai_access_guard(self.app, entry.access):
                if entry.job.state == 'applied':
                    if command != entry.applied_command:
                        raise HTTPException(409, 'idempotency-conflict')
                    return entry.transaction
                if entry.cancel.is_set() or self.clock() >= entry.job.expires_at:
                    raise HTTPException(409, 'job-not-ready')
                transaction = self.store.publish(source, batch.masks,
                    expected_collection_revision=expected_collection_revision, idempotency_key=idempotency_key)
                entry.transaction, entry.applied_command = transaction, command
                self._set(entry, 'applied', expires_at=None)
        # No authorization lock while removing scratch or dropping strong leases.
        with self._lock:
            self._cleanup(entry)
        return transaction

    def release(self, workspace_id):
        """Invalidate and join; only coordinated successful teardown may reopen."""
        _, entries, preflights = self._begin_release(workspace_id)
        self._finish(entries, preflights)

    def _retire_registrations(self, workspace_id):
        refs = [ref for ref in self._retired.get(workspace_id, ()) if ref() is not None]
        refs.extend(weakref.ref(series) for series in series_registry.list_all(workspace_id=workspace_id)
                    if not any(ref() is series for ref in refs))
        self._retired[workspace_id] = tuple(refs)

    def _begin_release(self, workspace_id):
        with self._lock:
            self._released.add(workspace_id)
            epoch = self._epochs.get(workspace_id, 0) + 1
            self._epochs[workspace_id] = epoch
            self._submission_epochs.pop(workspace_id, None)
            self._submissions = {key: entry for key, entry in self._submissions.items() if key[0] != workspace_id}
            self._retire_registrations(workspace_id)
            entries = [entry for entry in self._jobs.values() if entry.job.workspace_id == workspace_id]
            for entry in entries:
                entry.cancel.set()
            preflights = tuple(done for done, workspace in self._preflights.items() if workspace == workspace_id)
        return epoch, entries, preflights

    def _complete_release(self, workspace_id, epoch):
        with self._lock, series_registry.publication_guard():
            if self._epochs.get(workspace_id) == epoch:
                # Registrations racing teardown are not a fresh post-release
                # lifetime either. Only subsequent registrations may be admitted.
                self._retire_registrations(workspace_id)
                self._released.discard(workspace_id)

    def _finish(self, entries, preflights):
        for entry in entries:
            entry.thread.join()
        for done in preflights:
            done.wait()
        failed = False
        with self._lock:
            for entry in entries:
                try:
                    self._cleanup(entry)
                except WorkerCleanupError:
                    failed = True
                    self._set(entry, 'failed', error='cleanup-failed', expires_at=None)
                else:
                    entry.transaction = None
                    self._set(entry, 'cancelled', expires_at=None)
        if failed:
            raise WorkerCleanupError('job_cleanup_unresolved')

    def shutdown(self):
        with self._lock:
            self._closed = True
            entries = tuple(self._jobs.values())
            for entry in entries:
                entry.cancel.set()
            preflights = tuple(self._preflights)
        try:
            self._finish(entries, preflights)
        finally:
            self._stop.set()
            self._reaper.join()
        if self._owns_root:
            shutil.rmtree(self.scratch_root, ignore_errors=False)
            self._owns_root = False
        with _SERVICES_LOCK:
            _SERVICES.discard(self)
