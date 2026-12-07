"""Workspace-owned mask publication and bounded original-grid edit history.

This lock serializes masks and release, not source/view mutations. The job apply
transaction must supply its own source/view ownership guard before calling publish.
"""

from dataclasses import dataclass, field, replace
import hashlib
import json
from math import prod
from threading import RLock
from uuid import uuid4
import weakref

from fastapi import HTTPException
import numpy as np

from app.core.workspace import normalize_workspace_id
from app.models.segmentation import (
    MAX_MASK_BYTES, MaskChange, MaskCollection, MaskRecord, MaskTransaction, MaskMetadataReceipt,
    SegmentationValidationError, SourceKey, SourceSnapshot,
)
from app.services.segmentation import history


MAX_WORKSPACE_MASK_BYTES = MAX_MASK_BYTES
MAX_RESULT_STRUCTURES = 128


def _validate_mask(source: SourceSnapshot, mask: MaskRecord) -> None:
    if mask.source_key != source.key or mask.source_fingerprint != source.fingerprint:
        raise SegmentationValidationError("mask-source-mismatch", "Mask source identity does not match the publication target.")
    if any(start + size > full for start, size, full in zip(mask.offset_zyx, mask.voxels_zyx.shape, source.hu_zyx.shape)):
        raise SegmentationValidationError("mask-out-of-bounds", "Mask crop extends outside the original source grid.")


def reconstruct_mask(mask: MaskRecord, shape_zyx: tuple[int, int, int]) -> np.ndarray:
    """Explicit server-side full-grid reconstruction; never a browser transport."""
    from app.services.segmentation.source import MAX_SOURCE_VOXELS

    shape = tuple(shape_zyx)
    if len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape) or prod(shape) > MAX_SOURCE_VOXELS:
        raise SegmentationValidationError("invalid-mask-grid", "Reconstruction needs a bounded three-dimensional source grid.")
    if any(start + size > full for start, size, full in zip(mask.offset_zyx, mask.voxels_zyx.shape, shape)):
        raise SegmentationValidationError("mask-out-of-bounds", "Mask crop extends outside the reconstruction grid.")
    result = np.zeros(shape, dtype=np.bool_)
    result[tuple(slice(start, start + size) for start, size in zip(mask.offset_zyx, mask.voxels_zyx.shape))] = mask.voxels_zyx
    return result


def _request_digest(source: SourceSnapshot, masks: tuple[MaskRecord, ...], revision: int) -> str:
    records = []
    for mask in masks:
        provenance = mask.provenance
        records.append((mask.id, mask.organ_code, mask.label, mask.color, mask.visible, mask.revision,
                        mask.offset_zyx, mask.voxels_zyx.shape,
                        hashlib.sha256(memoryview(mask.voxels_zyx)).hexdigest(),
                        provenance.engine, provenance.model, dict(provenance.versions), provenance.device,
                        provenance.created_at, provenance.manually_edited))
    key = source.key
    request = ((key.workspace_id, key.series_id, key.phase_id, key.data_revision), source.fingerprint, revision, records)
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass
class _Workspace:
    lock: RLock = field(default_factory=RLock)
    collections: dict[SourceKey, MaskCollection] = field(default_factory=dict)
    requests: dict = field(default_factory=dict)
    undo: list = field(default_factory=list)
    redo: list = field(default_factory=list)
    byte_count: int = 0
    revision: int = 0
    released: bool = False
    ever_released: bool = False
    retired_series: tuple[weakref.ReferenceType, ...] = ()
    reloaded_series_ids: set[str] = field(default_factory=set)


def _check_reloaded_source(state: _Workspace, source: SourceSnapshot) -> None:
    from app.services.segmentation.source import assert_source_current
    from app.services.series_registry import series_registry

    try:
        series = series_registry.get(source.key.series_id, workspace_id=source.key.workspace_id)
        owner = (series_registry.get(series.source_series_id, workspace_id=source.key.workspace_id)
                 if series.is_virtual else series)
        if any(ref() is owner for ref in state.retired_series):
            raise SegmentationValidationError("workspace-released", "This source belongs to a released workspace lifetime.")
        assert_source_current(source, series)
    except (HTTPException, SegmentationValidationError) as exc:
        raise SegmentationValidationError("workspace-released", "A released workspace requires a freshly registered current source.") from exc


class SegmentationStore:
    def workspace_revision(self, workspace_id: str) -> int:
        """Monotonic metadata epoch for safe cached-overlay rebinding."""
        state = self._workspace(workspace_id)
        with state.lock:
            return state.revision

    def publication_guard(self, workspace_id: str):
        """Acquire before registry guards, matching release's store->series order."""
        return self._workspace(workspace_id).lock

    def __init__(self) -> None:
        self._workspaces: dict[str, _Workspace] = {}
        self._lock = RLock()
        self._release_callbacks = []

    def on_release(self, callback):
        self._release_callbacks.append(callback)

    def history_info(self, workspace_id):
        state = self._workspace(workspace_id)
        with state.lock:
            return dict(bytes=history.retained_bytes((state.undo, state.redo, state.requests)),
                        undo_count=len(state.undo), redo_count=len(state.redo), replay_count=len(state.requests))

    def history_availability(self, key: SourceKey) -> tuple[bool, bool]:
        state = self._workspace(key.workspace_id)
        with state.lock:
            return (any(e.source_key == key for e in reversed(state.undo)),
                    any(e.source_key == key for e in reversed(state.redo)))

    @staticmethod
    def _command(expected_collection_revision, idempotency_key):
        if (type(expected_collection_revision) is not int or expected_collection_revision < 0
                or not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 4096):
            raise SegmentationValidationError('invalid-mask-command', 'Command needs a nonnegative revision and bounded idempotency key.')

    def replay(self, source, idempotency_key, digest):
        state = self._workspace(source.key.workspace_id)
        with state.lock:
            if state.ever_released:
                _check_reloaded_source(state, source)
            elif source.key.series_id in state.reloaded_series_ids:
                from app.services.segmentation.source import assert_source_current
                from app.services.series_registry import series_registry

                try:
                    series = series_registry.get(source.key.series_id, workspace_id=source.key.workspace_id)
                except HTTPException as exc:
                    raise SegmentationValidationError('source-not-current', 'The source registration was replaced.') from exc
                assert_source_current(source, series)
            prior = state.requests.get(idempotency_key)
            if prior is None:
                return None
            if prior[0] != digest:
                raise SegmentationValidationError('idempotency-conflict', 'Idempotency key was used for a different command.')
            return prior[2]() or prior[1]

    def _record(self, state, source, changes, current, key, digest, *, moving=None):
        revision = max(state.revision + 1, *(m.revision for c in changes for m in (c.before, c.after) if m is not None)) if changes else state.revision
        changes = tuple(MaskChange(c.mask_id, c.before,
            c.after if c.after is None or c.after.revision == revision else replace(c.after, revision=revision)) for c in changes)
        records = list(current.masks)
        deltas = []
        for change in changes:
            position = next((i for i, m in enumerate(records) if m.id == change.mask_id), len(records))
            if moving is None:
                deltas.append(history.VoxelDelta(change.mask_id, history.metadata(change.before),
                                                history.metadata(change.after), position, b''))
            if position < len(records):
                records.pop(position)
            if change.after is not None:
                if moving is not None:
                    position = next(d.position for d in moving[1].deltas if d.mask_id == change.mask_id)
                records.insert(position, change.after)
        byte_count = state.byte_count - sum(m.voxels_zyx.nbytes for m in current.masks) + sum(m.voxels_zyx.nbytes for m in records)
        if byte_count > MAX_WORKSPACE_MASK_BYTES:
            raise SegmentationValidationError('mask-byte-limit', 'Workspace cropped mask storage exceeds 512 MiB.')
        summaries = tuple(MaskMetadataReceipt(m.id, m.organ_code, m.label, m.color, m.visible, m.revision, m.provenance)
                          for c in changes if (m := c.after) is not None)
        tx = MaskTransaction(uuid4().hex, source.key, changes, revision if changes else current.revision,
                             summaries, revision)
        # Replay retains a compact receipt, never historical arrays. A weak handle
        # preserves in-process identity while a caller still owns the full result.
        receipt = MaskTransaction(tx.id, tx.source_key, tuple(MaskChange(c.mask_id, None, None) for c in changes),
                                  tx.collection_revision, summaries, revision)
        request = (digest, receipt, weakref.ref(tx))
        undo, redo = list(state.undo), list(state.redo)
        entry = None
        if changes and moving is None:
            entry = history.HistoryEntry(source.key, tuple(deltas), revision)
            undo.append(entry)
            redo = [e for e in redo if e.source_key != source.key]
        elif moving is not None:
            direction, entry = moving
            origin, target = (undo, redo) if direction == 'undo' else (redo, undo)
            origin.remove(entry)
            target.append(entry)
        command_bytes = history.retained_bytes(([entry] if entry else [], [], {key: request}))
        if command_bytes > history.MAX_HISTORY_BYTES:
            raise SegmentationValidationError('history-byte-limit', 'Command cannot fit the workspace history budget.')
        if changes and moving is None:
            # Reserve every delta's metadata and the replay receipt before encoding.
            # Empty payloads share one bytes object; allow a header for each result.
            remaining = history.MAX_HISTORY_BYTES - command_bytes - len(deltas) * history.retained_bytes(b'')
            if remaining < 0:
                raise SegmentationValidationError('history-byte-limit', 'Command cannot fit the workspace history budget.')
            for index, change in enumerate(changes):
                delta = history.make_delta(change.before, change.after, source.hu_zyx.shape,
                                           deltas[index].position, max_bytes=remaining)
                remaining -= len(delta.runs)
                deltas[index] = delta
            entry = history.HistoryEntry(source.key, tuple(deltas), revision)
            undo[-1] = entry
        requests = {**state.requests, key: request}
        # Trim replay receipts and oldest history before publishing anything.
        while history.retained_bytes((undo, redo, requests)) > history.MAX_HISTORY_BYTES:
            if len(requests) > 1:
                requests.pop(next(iter(requests)))
                continue
            candidates = [(e.sequence, stack, e) for stack in (undo, redo) for e in stack if e is not entry]
            if not candidates:
                raise SegmentationValidationError('history-byte-limit', 'Command cannot fit the workspace history budget.')
            _, stack, oldest = min(candidates, key=lambda item: item[0])
            if stack is redo:
                # Later redo deltas require this baseline. Dropping only their
                # prerequisite could silently restore the wrong voxel values.
                redo[:] = [e for e in redo if e.source_key != oldest.source_key or e.sequence < oldest.sequence]
            else:
                stack.remove(oldest)
        if changes:
            state.collections = {**state.collections, source.key: MaskCollection(revision, tuple(records))}
            state.byte_count, state.revision, state.released = byte_count, revision, False
        state.undo, state.redo, state.requests = undo, redo, requests
        return tx

    def transact(self, source, changes, *, expected_collection_revision, idempotency_key, command_digest=None):
        self._command(expected_collection_revision, idempotency_key)
        changes = tuple(changes)
        if len({c.mask_id for c in changes}) != len(changes) or len(changes) > MAX_RESULT_STRUCTURES:
            raise SegmentationValidationError('invalid-mask-command', 'Command mask IDs must be unique and bounded.')
        digest = command_digest
        if digest is None:
            payload = [(c.mask_id, history.metadata(c.before), history.metadata(c.after),
                None if c.before is None else hashlib.sha256(memoryview(c.before.voxels_zyx)).hexdigest(),
                None if c.after is None else hashlib.sha256(memoryview(c.after.voxels_zyx)).hexdigest()) for c in changes]
            digest = hashlib.sha256(repr((source.key, source.fingerprint, expected_collection_revision, payload)).encode()).hexdigest()
        state = self._workspace(source.key.workspace_id)
        with state.lock:
            previous = self.replay(source, idempotency_key, digest)
            if previous is not None:
                return previous
            current = state.collections.get(source.key, MaskCollection(state.revision, ()))
            if current.revision != expected_collection_revision:
                raise SegmentationValidationError('collection-revision-conflict', 'Mask collection revision has changed.')
            by_id = {m.id: m for m in current.masks}
            effective = []
            for c in changes:
                old = by_id.get(c.mask_id)
                if old is not c.before or (c.after is not None and c.after.id != c.mask_id):
                    raise SegmentationValidationError('mask-revision-conflict', 'Mask revision has changed.')
                if c.after is not None:
                    _validate_mask(source, c.after)
                if c.before is c.after or (c.before is not None and c.after is not None
                        and history.metadata(c.before) == history.metadata(c.after)
                        and np.array_equal(c.before.voxels_zyx, c.after.voxels_zyx)):
                    continue
                effective.append(c)
            return self._record(state, source, tuple(effective), current, idempotency_key, digest)

    def history_move(self, source, direction, *, expected_collection_revision, idempotency_key, command_digest=None):
        self._command(expected_collection_revision, idempotency_key)
        if direction not in ('undo', 'redo'):
            raise SegmentationValidationError('invalid-mask-command', 'Expected undo or redo.')
        digest = command_digest or hashlib.sha256(repr((source.key, direction, expected_collection_revision)).encode()).hexdigest()
        state = self._workspace(source.key.workspace_id)
        with state.lock:
            previous = self.replay(source, idempotency_key, digest)
            if previous is not None:
                return previous
            current = state.collections.get(source.key, MaskCollection(state.revision, ()))
            if current.revision != expected_collection_revision:
                raise SegmentationValidationError('collection-revision-conflict', 'Mask collection revision has changed.')
            stack = state.undo if direction == 'undo' else state.redo
            entry = next((e for e in reversed(stack) if e.source_key == source.key), None)
            if entry is None:
                raise SegmentationValidationError('history-empty', 'No matching source history remains.')
            by_id = {m.id: m for m in current.masks}
            deltas = entry.deltas if direction == 'redo' else tuple(reversed(entry.deltas))
            changes = []
            for delta in deltas:
                old = by_id.get(delta.mask_id)
                restored = history.restore(delta, old, source.hu_zyx.shape, state.revision + 1, forward=direction == 'redo')
                if restored is not None:
                    _validate_mask(source, restored)
                changes.append(MaskChange(delta.mask_id, old, restored))
            return self._record(state, source, tuple(changes), current, idempotency_key, digest, moving=(direction, entry))

    def _workspace(self, workspace_id: str) -> _Workspace:
        normalized = normalize_workspace_id(workspace_id)
        if normalized != workspace_id:
            raise SegmentationValidationError("invalid-workspace", "Source workspace ID must already be normalized.")
        with self._lock:
            if workspace_id not in self._workspaces:
                self._workspaces[workspace_id] = _Workspace()
            return self._workspaces[workspace_id]

    def list(self, source_key: SourceKey) -> MaskCollection:
        state = self._workspace(source_key.workspace_id)
        with state.lock:
            return state.collections.get(source_key, MaskCollection(state.revision, ()))

    def publish(self, source: SourceSnapshot, masks: tuple[MaskRecord, ...], *,
                expected_collection_revision: int, idempotency_key: str) -> MaskTransaction:
        if (type(expected_collection_revision) is not int or expected_collection_revision < 0
                or not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 4096):
            raise SegmentationValidationError("invalid-mask-command", "Publication needs a nonnegative revision and bounded idempotency key.")
        if not isinstance(masks, tuple) or not masks or not all(isinstance(mask, MaskRecord) for mask in masks):
            raise SegmentationValidationError("invalid-mask-command", "Publication needs a nonempty tuple of mask records.")
        if len(masks) > MAX_RESULT_STRUCTURES:
            raise SegmentationValidationError("mask-count-limit", "A result may contain at most 128 structures.")
        state = self._workspace(source.key.workspace_id)
        with state.lock:
            # After any release, validate every source, even after another source reopened
            # the workspace: an unseen stale snapshot must not revive an old phase.
            if state.ever_released:
                _check_reloaded_source(state, source)
            for mask in masks:
                _validate_mask(source, mask)
                if mask.manual_empty or not mask.voxels_zyx.any():
                    raise SegmentationValidationError('empty-mask', 'Automatic result publication requires nonempty structures.')
            digest = _request_digest(source, masks, expected_collection_revision)
            previous = self.replay(source, idempotency_key, digest)
            if previous is not None:
                return previous
            current = state.collections.get(source.key, MaskCollection(state.revision, ()))
            if expected_collection_revision != current.revision:
                raise SegmentationValidationError("collection-revision-conflict", "Mask collection revision has changed.")
            if current.masks and current.masks[0].source_fingerprint != source.fingerprint:
                raise SegmentationValidationError("mask-source-mismatch", "An existing collection cannot change its source fingerprint.")
            ids = {mask.id for mask in current.masks}
            for mask in masks:
                if mask.id in ids:
                    raise SegmentationValidationError("duplicate-mask-id", "Mask IDs must be unique within their source collection.")
                ids.add(mask.id)
            byte_count = state.byte_count + sum(mask.voxels_zyx.nbytes for mask in masks)
            if byte_count > MAX_WORKSPACE_MASK_BYTES:
                raise SegmentationValidationError("mask-byte-limit", "Workspace cropped mask storage exceeds 512 MiB.")
            return self._record(state, source, tuple(MaskChange(mask.id, None, mask) for mask in masks),
                                current, idempotency_key, digest)

    def retire_series(self, workspace_id: str, series_ids: set[str]) -> None:
        """Retire replaced registrations under the store->registry publication guards."""
        state = self._workspace(workspace_id)
        with state.lock:
            collections = {key: value for key, value in state.collections.items() if key.series_id not in series_ids}
            state.byte_count = sum(m.voxels_zyx.nbytes for value in collections.values() for m in value.masks)
            state.collections = collections
            state.undo = [e for e in state.undo if e.source_key.series_id not in series_ids]
            state.redo = [e for e in state.redo if e.source_key.series_id not in series_ids]
            state.requests = {key: value for key, value in state.requests.items()
                              if value[1].source_key.series_id not in series_ids}
            state.reloaded_series_ids.update(series_ids)
            state.revision += 1

    def release(self, workspace_id: str) -> None:
        from app.services.series_registry import series_registry

        workspace_id = normalize_workspace_id(workspace_id)
        state = self._workspace(workspace_id)
        with state.lock:
            # Weak registration identities reject direct-release reuse without retaining
            # image data/leases. Virtual facades are guarded by their real parent.
            retired = [ref for ref in state.retired_series if ref() is not None]
            for series in series_registry.list_all(workspace_id=workspace_id):
                if not series.is_virtual and not any(ref() is series for ref in retired):
                    retired.append(weakref.ref(series))
            state.retired_series = tuple(retired)
            state.collections, state.requests = {}, {}
            state.reloaded_series_ids.clear()
            state.undo, state.redo = [], []
            state.byte_count = 0
            if not state.released:
                state.revision += 1
            state.released = state.ever_released = True
        for callback in self._release_callbacks:
            callback(workspace_id)


segmentation_store = SegmentationStore()
