"""Portable mask commands; codec work never owns a publication lock."""
from hashlib import sha256
import re

from app.models.segmentation import MaskChange
from app.services.four_d_service import four_d_service
from app.services.segmentation.mask_archive import encode_mask_archive, decode_mask_archive
from app.services.segmentation.editing import _digest, _guarded, _target
from app.services.segmentation.sampling import _conflict, mask_sampling
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry


def _binding(app, access, request):
    frame, source = _target(app, access, request)
    view = view_registry.get(request.view_id, access.workspace_id)
    series = series_registry.get(source.key.series_id, access.workspace_id)
    version, records = series_registry.registration_snapshot(access.workspace_id)
    bound_version, phase = view_registry.phase_key_for_sample(view, series)
    if phase is not None:
        if version is not bound_version or not re.fullmatch('[0-9a-f]{64}', phase):
            _conflict('source-not-current')
    elif (bound_version is not None or series.is_virtual or
          four_d_service.get_four_d_phases(series.series_id, records, workspace_id=access.workspace_id).is_four_d_series):
        # A member-relative manifest must never substitute for proof from the displayed view.
        _conflict('source-not-current')

    def guarded(action):
        def pinned():
            if version is not series_registry.registration_version(access.workspace_id):
                _conflict('source-not-current')
            mask_sampling._lookup(access, request.view_id, request.expected_geometry_revision, request.confirmation_id)
            return action()
        return _guarded(app, access, frame, source, pinned)
    return source, phase, guarded


def _collection(source, request):
    current = mask_sampling.store.list(source.key)
    if current.revision != request.expected_collection_revision:
        _conflict('collection-revision-conflict')
    return current


def export_archive(app, access, request):
    source, phase, guarded = _binding(app, access, request)
    collection = guarded(lambda: _collection(source, request))
    if not collection.masks:
        _conflict('mask-archive-empty')
    data = encode_mask_archive(source, collection.masks, phase, request.selected_mask_id)
    guarded(lambda: _collection(source, request))
    return data


def import_archive(app, access, request, data):
    source, phase, guarded = _binding(app, access, request)
    store = mask_sampling.store
    digest = _digest(request, f'archive-import:{phase}:{sha256(data).hexdigest()}')
    # Replays may legitimately precede subsequent edits. Check before enforcing revision.
    def admit():
        if store.replay(source, request.idempotency_key, digest) is None:
            _collection(source, request)
    guarded(admit)
    masks, selected = decode_mask_archive(data, source, phase)
    if not masks:
        _conflict('mask-archive-empty')
    selected_index = None if selected is None else next((i for i, m in enumerate(masks) if m.id == selected), None)
    if selected is not None and selected_index is None:
        _conflict('invalid-mask-archive')
    changes = tuple(MaskChange(mask.id, None, mask) for mask in masks)

    def publish():
        return store.transact(source, changes, expected_collection_revision=request.expected_collection_revision,
                              idempotency_key=request.idempotency_key, command_digest=digest)
    tx = guarded(publish)
    # Receipt order is stable even after undo or deletion. Do not return this decode's fresh IDs on replay.
    return tx, None if selected_index is None else tx.changes[selected_index].mask_id
