"""Original-HU statistics; no source pixels are changed for validity filtering."""
from dataclasses import dataclass
from collections import OrderedDict
from threading import Condition, Thread
from uuid import uuid4

import numpy as np
from isotome_ai.ct_pixels import unpack_padding_region

from app.models.segmentation import SegmentationValidationError, SourceKey
from app.services.segmentation.store import _validate_mask, segmentation_store

MAX_STATS_BYTES = 512 * 1024 * 1024
MAX_PENDING_STATS = 32
MAX_STATS_RESULTS = 256
STATS_CHUNK_VOXELS = 65_536
# Conservative reservation for selected HU, validity, float64 values and moments.
STATS_SCRATCH_BYTES_PER_VOXEL = 32


@dataclass(frozen=True)
class MaskStats:
    mask_revision: int
    voxel_count: int
    volume_cm3: float
    valid_sample_count: int
    mean: float | None
    minimum: float | None
    maximum: float | None
    population_sd: float | None


@dataclass(frozen=True)
class _StatsCrop:
    key: SourceKey
    hu_zyx: np.ndarray
    ijk_to_lps: np.ndarray
    padding_hu_ranges: tuple


def _stats_crop(source, mask, *, copy):
    slices = tuple(slice(start, start + size) for start, size in zip(mask.offset_zyx, mask.voxels_zyx.shape))
    hu = np.asarray(source.hu_zyx[slices])
    affine = np.asarray(source.ijk_to_lps)
    k = mask.offset_zyx[0]
    ranges = list(source.padding_hu_ranges[k:k + hu.shape[0]])
    overrides = [(i - k, data) for i, data in source.stored_padding_planes.items() if k <= i < k + hu.shape[0]]
    if copy or overrides:
        # Views keep the entire source backing buffer alive. Detach only after admission.
        hu = hu.copy()
        for local_k, data in overrides:
            invalid = unpack_padding_region(data, source.hu_zyx.shape[1:], *slices[1:])
            hu[local_k][invalid] = np.nan
            if ranges:
                ranges[local_k] = None
        hu.flags.writeable = False
    if copy:
        affine = affine.copy()
        affine.flags.writeable = False
    return _StatsCrop(source.key, hu, affine, tuple(ranges))


def compute_stats(source, mask):
    if not isinstance(source, _StatsCrop):
        _validate_mask(source, mask)
        source = _stats_crop(source, mask, copy=False)
    count, valid_count, mean, m2 = 0, 0, 0., 0.
    minimum, maximum = None, None
    for local_k, layer in enumerate(mask.voxels_zyx):
        padding = source.padding_hu_ranges[local_k] if source.padding_hu_ranges else None
        for first in range(0, layer.size, STATS_CHUNK_VOXELS):
            selected = layer.flat[first:first + STATS_CHUNK_VOXELS]
            count += int(np.count_nonzero(selected))
            values = source.hu_zyx[local_k].flat[first:first + STATS_CHUNK_VOXELS][selected]
            valid = np.isfinite(values)
            if padding is not None:
                valid &= (values < padding[0]) | (values > padding[1])
            values = values[valid].astype(np.float64)
            n = len(values)
            if not n:
                continue
            batch_mean = float(values.mean())
            delta = batch_mean - mean
            m2 += float(np.square(values - batch_mean).sum()) + delta * delta * valid_count * n / (valid_count + n)
            mean += delta * n / (valid_count + n)
            valid_count += n
            minimum = float(values.min()) if minimum is None else min(minimum, float(values.min()))
            maximum = float(values.max()) if maximum is None else max(maximum, float(values.max()))
    return MaskStats(mask.revision, count, count * abs(float(np.linalg.det(source.ijk_to_lps[:3, :3]))) / 1000,
        valid_count, mean if valid_count else None, minimum, maximum,
        float(np.sqrt(max(0., m2 / valid_count))) if valid_count else None)


@dataclass(frozen=True)
class StatsStatus:
    requested_revision: int
    busy: bool
    stats: MaskStats | None = None
    error: str | None = None


@dataclass(frozen=True)
class _Work:
    source: _StatsCrop
    mask: object
    token: str
    publish: object
    reserved_bytes: int


class StatisticsService:
    """Fixed workers and a coalesced bounded queue, not an executor backlog.

    Lock order is store -> condition. Workers take no store/authority lock while
    computing, and never acquire the store from inside the condition lock.
    """
    def __init__(self, store=segmentation_store, *, workers=2):
        if not 1 <= workers <= 2:
            raise ValueError('Statistics permits one or two workers')
        self.store = store
        self._condition = Condition()
        self._pending, self._states = OrderedDict(), OrderedDict()
        self._active = {}
        self._threads = []
        self._worker_count = workers
        self._closed = False
        store.on_release(self.release)

    @staticmethod
    def _bytes(jobs):
        return sum(job.reserved_bytes for job in jobs)

    def workspace_busy(self, workspace_id):
        with self._condition:
            return any(job.source.key.workspace_id == workspace_id
                       for job in (*self._pending.values(), *self._active.values()))

    def resource_info(self):
        with self._condition:
            return dict(active=len(self._active), pending=len(self._pending),
                        bytes=self._bytes((*self._active.values(), *self._pending.values())))

    def get(self, source_key, mask_id):
        with self._condition:
            value = self._states.get((source_key, mask_id))
            return None if value is None else value[1]

    def request(self, source, mask, *, publish=None):
        _validate_mask(source, mask)
        key = (source.key, mask.id)
        with self.store.publication_guard(source.key.workspace_id):
            if not any(m is mask for m in self.store.list(source.key).masks):
                raise SegmentationValidationError('mask-revision-conflict', 'Statistics mask is no longer current.')
            with self._condition:
                if self._closed:
                    raise SegmentationValidationError('statistics-closed', 'The statistics service is closed.')
                previous = self._states.get(key)
                if previous and previous[1].requested_revision == mask.revision and not previous[1].error:
                    return previous[1]
                scratch = min(mask.voxels_zyx[0].size, STATS_CHUNK_VOXELS) * STATS_SCRATCH_BYTES_PER_VOXEL
                reserved = (mask.voxels_zyx.size * source.hu_zyx.dtype.itemsize
                            + source.ijk_to_lps.nbytes + mask.voxels_zyx.nbytes + scratch)
                # Include a superseded pending crop until the replacement copy is ready.
                retained = self._bytes((*self._pending.values(), *self._active.values()))
                if (len(self._pending) + (key not in self._pending) > MAX_PENDING_STATS
                        or retained + reserved > MAX_STATS_BYTES):
                    raise SegmentationValidationError('statistics-limit', 'Bounded statistics work capacity is exhausted.')
                job = _Work(_stats_crop(source, mask, copy=True), mask, uuid4().hex, publish, reserved)
                pending = OrderedDict(self._pending)
                pending[key] = job
                status = StatsStatus(mask.revision, True, previous[1].stats if previous else None)
                self._states[key] = (job.token, status)
                self._states.move_to_end(key)
                while len(self._states) > MAX_STATS_RESULTS:
                    idle = next(k for k, (_, v) in self._states.items() if not v.busy)
                    self._states.pop(idle)
                self._pending = pending
                if not self._threads:
                    self._threads = [Thread(target=self._worker, name='mask-statistics', daemon=True)
                                     for _ in range(self._worker_count)]
                    for thread in self._threads:
                        thread.start()
                self._condition.notify_all()
                return status

    def _finish(self, key, job, result):
        with self.store.publication_guard(job.source.key.workspace_id):
            current = next((m for m in self.store.list(job.source.key).masks if m.id == job.mask.id), None)
            if current is not job.mask:
                raise SegmentationValidationError('mask-revision-conflict', 'Statistics result became stale.')
            with self._condition:
                old = self._states.get(key)
                if old and old[0] == job.token:
                    self._states[key] = (job.token, StatsStatus(job.mask.revision, False, result))

    def _worker(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending)
                if self._closed:
                    return
                key, job = self._pending.popitem(last=False)
                self._active[job.token] = job
            try:
                result = compute_stats(job.source, job.mask)
                commit = lambda: self._finish(key, job, result)
                if job.publish is None:
                    commit()
                else:
                    job.publish(commit)
            except Exception:
                with self._condition:
                    old = self._states.get(key)
                    if old and old[0] == job.token:
                        self._states[key] = (job.token, StatsStatus(job.mask.revision, False, old[1].stats, 'statistics-stale-or-failed'))
            finally:
                with self._condition:
                    self._active.pop(job.token)
                # Do not retain the last source/mask while this worker sleeps.
                job = result = commit = None

    def release(self, workspace_id):
        with self._condition:
            self._pending = OrderedDict((k, v) for k, v in self._pending.items() if k[0].workspace_id != workspace_id)
            self._states = OrderedDict((k, v) for k, v in self._states.items() if k[0].workspace_id != workspace_id)

    def close(self):
        with self._condition:
            self._closed = True
            self._pending.clear()
            self._states.clear()
            self._condition.notify_all()
        for thread in self._threads:
            thread.join()


mask_statistics = StatisticsService()
