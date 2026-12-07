from dataclasses import replace
import importlib

import numpy as np
import pytest

from app.models.segmentation import MaskChange, SegmentationValidationError
from app.services.segmentation.store import SegmentationStore, reconstruct_mask
from tests.test_segmentation_store import _source, _mask, _publish


def edit(store, source, before, after, key):
    return store.transact(source, (MaskChange(before.id, before, after),),
        expected_collection_revision=store.list(source.key).revision, idempotency_key=key)


def move(store, source, direction, key):
    return store.history_move(source, direction, expected_collection_revision=store.list(source.key).revision,
                              idempotency_key=key)


def test_batch_style_delete_undo_redo_exact_and_fresh_tokens():
    store, source = SegmentationStore(), _source()
    _publish(store, source, _mask(source, 'a'), _mask(source, 'b'))
    original = store.list(source.key)
    move(store, source, 'undo', 'u1')
    assert not store.list(source.key).masks
    move(store, source, 'redo', 'r1')
    a, b = store.list(source.key).masks
    assert a.revision > original.masks[0].revision
    assert [m.id for m in store.list(source.key).masks] == ['a', 'b']
    styled = replace(a, label='Renamed', color='#aabbcc', visible=False)
    edit(store, source, a, styled, 'style')
    styled = store.list(source.key).masks[0]
    edit(store, source, styled, None, 'delete')
    assert store.list(source.key).masks == (b,)
    move(store, source, 'undo', 'u2')
    restored = store.list(source.key).masks[0]
    assert restored.id == 'a' and restored.label == 'Renamed' and not restored.visible
    assert restored.color == '#aabbcc' and restored.provenance == a.provenance
    assert restored.revision > styled.revision
    move(store, source, 'undo', 'u3')
    restored = store.list(source.key).masks[0]
    assert (restored.label, restored.visible, restored.color) == (a.label, a.visible, a.color)
    np.testing.assert_array_equal(reconstruct_mask(restored, source.hu_zyx.shape), reconstruct_mask(a, source.hu_zyx.shape))
    edit(store, source, restored, replace(restored, label='New branch'), 'new')
    with pytest.raises(SegmentationValidationError):
        move(store, source, 'redo', 'old-redo')


def test_new_command_only_discards_redo_for_its_own_source():
    store = SegmentationStore()
    a, b = _source(), _source(series='other', phase='b')
    _publish(store, a, _mask(a), key='import-a')
    _publish(store, b, _mask(b), revision=store.list(b.key).revision, key='import-b')
    move(store, a, 'undo', 'undo-a')
    mask = store.list(b.key).masks[0]
    edit(store, b, mask, replace(mask, label='B'), 'label-b')
    move(store, a, 'redo', 'redo-a')
    assert store.list(a.key).masks[0].label != 'B'
    assert store.list(b.key).masks[0].label == 'B'


def test_manual_empty_identity_roundtrip_and_strict_import():
    store, source = SegmentationStore(), _source()
    _publish(store, source, _mask(source))
    before = store.list(source.key).masks[0]
    empty = replace(before, voxels_zyx=np.zeros((1, 1, 1), bool), manual_empty=True,
                    provenance=replace(before.provenance, manually_edited=True))
    edit(store, source, before, empty, 'erase-all')
    assert not store.list(source.key).masks[0].voxels_zyx.any()
    move(store, source, 'undo', 'u')
    assert store.list(source.key).masks[0].provenance == before.provenance
    move(store, source, 'redo', 'r')
    assert store.list(source.key).masks[0].manual_empty
    with pytest.raises(SegmentationValidationError):
        _publish(store, source, replace(empty, id='empty-import'), revision=store.list(source.key).revision, key='empty')


def test_history_budget_eviction_noop_replay_and_refusal(monkeypatch):
    history = importlib.import_module('app.services.segmentation.history')
    store, source = SegmentationStore(), _source()
    _publish(store, source, _mask(source))
    before = store.list(source.key)
    info = store.history_info(source.key.workspace_id)
    same = edit(store, source, before.masks[0], before.masks[0], 'noop')
    assert same.changes == () and store.list(source.key) is before
    assert store.history_info(source.key.workspace_id)['undo_count'] == info['undo_count']
    monkeypatch.setattr(history, 'MAX_HISTORY_BYTES', 16000)
    for n in range(35):
        mask = store.list(source.key).masks[0]
        edit(store, source, mask, replace(mask, label=f'Label-{n}'), f'e{n}')
    info = store.history_info(source.key.workspace_id)
    assert info['bytes'] <= 16000 and info['undo_count'] < 35
    assert store.list(source.key).masks[0].label == 'Label-34'
    move(store, source, 'undo', 'last-undo')
    assert store.history_info(source.key.workspace_id)['bytes'] <= 16000
    before = store.list(source.key)
    monkeypatch.setattr(history, 'MAX_HISTORY_BYTES', 1)
    with pytest.raises(SegmentationValidationError):
        edit(store, source, before.masks[0], replace(before.masks[0], label='Rejected'), 'too-big')
    assert store.list(source.key) is before


def test_voxel_history_uses_changed_runs_not_full_arrays():
    store = SegmentationStore()
    source = replace(_source(), hu_zyx=np.zeros((32, 64, 64)))
    mask = _mask(source, voxels_zyx=np.ones(source.hu_zyx.shape, bool))
    _publish(store, source, mask)
    baseline = store.history_info(source.key.workspace_id)['bytes']
    data = np.array(mask.voxels_zyx)
    data[10, 20, 30:35] = False
    edit(store, source, mask, replace(mask, voxels_zyx=data), 'five-voxels')
    assert store.history_info(source.key.workspace_id)['bytes'] - baseline < 10000
    move(store, source, 'undo', 'u')
    assert store.list(source.key).masks[0].voxels_zyx.all()
    move(store, source, 'redo', 'r')
    np.testing.assert_array_equal(store.list(source.key).masks[0].voxels_zyx, data)


def test_replay_receipts_do_not_keep_full_arrays_alive():
    import gc
    import weakref
    store, source = SegmentationStore(), _source()
    mask = _mask(source)
    reference = weakref.ref(mask)
    _publish(store, source, mask)
    edit(store, source, mask, None, 'delete')
    del mask
    gc.collect()
    assert reference() is None
    move(store, source, 'undo', 'restore')
    assert store.list(source.key).masks[0].voxels_zyx.all()


def test_source_scoped_history_and_stale_commands_are_atomic():
    store, source, other = SegmentationStore(), _source(), _source(series='phase', phase='phase')
    _publish(store, source, _mask(source))
    _publish(store, other, _mask(other), revision=1, key='phase')
    other_collection = store.list(other.key)
    first = store.list(source.key).masks[0]
    edit(store, source, first, replace(first, visible=False), 'hide')
    current = store.list(source.key)
    with pytest.raises(SegmentationValidationError):
        store.transact(source, (MaskChange(first.id, first, None),), expected_collection_revision=current.revision,
                       idempotency_key='stale-mask')
    assert store.list(source.key) is current
    move(store, source, 'undo', 'u')
    assert store.list(other.key) is other_collection
    assert store.list(source.key).masks[0].visible
    before = store.list(source.key)
    with pytest.raises(SegmentationValidationError):
        store.history_move(source, 'undo', expected_collection_revision=current.revision, idempotency_key='stale-undo')
    assert store.list(source.key) is before


def test_eviction_cannot_leave_redo_without_its_voxel_prerequisite(monkeypatch):
    history = importlib.import_module('app.services.segmentation.history')
    store, source = SegmentationStore(), _source()
    first = _mask(source, voxels_zyx=np.ones((1, 1, 1), bool))
    _publish(store, source, first)
    second = replace(first, voxels_zyx=np.ones((1, 1, 2), bool))
    edit(store, source, first, second, 'extend')
    second = store.list(source.key).masks[0]
    third = replace(second, voxels_zyx=np.ones((1, 1, 3), bool))
    edit(store, source, second, third, 'extend-again')
    move(store, source, 'undo', 'u3')
    move(store, source, 'undo', 'u2')
    mask = store.list(source.key).masks[0]
    edit(store, source, mask, mask, 'probe')
    state = store._workspace(source.key.workspace_id)
    # Allow just the farthest-future delta plus one receipt, forcing eviction of
    # the oldest import and then the prerequisite redo entry under pressure.
    budget = history.retained_bytes(([], [state.redo[0]], {'pressure': state.requests['probe']})) + 256
    monkeypatch.setattr(history, 'MAX_HISTORY_BYTES', budget)
    before = store.list(source.key)
    mask = before.masks[0]
    edit(store, source, mask, mask, 'pressure')
    assert store.list(source.key) is before
    assert store.history_info(source.key.workspace_id)['bytes'] <= budget
    assert store.history_info(source.key.workspace_id)['redo_count'] == 0


@pytest.mark.parametrize('budget', [16384, 32768])
def test_batch_history_budget_stops_delta_allocation_early_and_is_atomic(monkeypatch, budget):
    history = importlib.import_module('app.services.segmentation.history')
    source = replace(_source(), hu_zyx=np.zeros((1, 1, 1024)))
    bits = np.zeros((1, 1, 1024), bool)
    bits[:, :, ::2] = True
    masks = tuple(_mask(source, str(i), voxels_zyx=bits) for i in range(8))
    store = SegmentationStore()
    publish_delta = history.make_delta
    allocations = []

    def observed(*args, **kwargs):
        result = publish_delta(*args, **kwargs)
        allocations.append(len(result.runs))
        return result

    monkeypatch.setattr(history, 'make_delta', observed)
    monkeypatch.setattr(history, 'MAX_HISTORY_BYTES', budget)
    before = store.history_info(source.key.workspace_id)
    with pytest.raises(SegmentationValidationError) as caught:
        _publish(store, source, *masks, key='batch')
    assert caught.value.code == 'history-byte-limit'
    assert sum(allocations) <= budget
    assert len(allocations) < len(masks)
    if budget == 32768:
        assert allocations
    assert store.list(source.key).masks == ()
    assert store.list(source.key).revision == 0
    assert store._workspace(source.key.workspace_id).byte_count == 0
    assert store.history_info(source.key.workspace_id) == before
    monkeypatch.setattr(history, 'MAX_HISTORY_BYTES', 128 * 1024 * 1024)
    _publish(store, source, *masks, key='batch')
    move(store, source, 'undo', 'undo-batch')
    assert not store.list(source.key).masks
    move(store, source, 'redo', 'redo-batch')
    for mask in store.list(source.key).masks:
        np.testing.assert_array_equal(reconstruct_mask(mask, source.hu_zyx.shape), bits)


@pytest.mark.parametrize('budget, chunk', [(16, 65536), (400, 20)])
def test_delta_refuses_oversized_chunk_before_allocating_run_pairs(monkeypatch, budget, chunk):
    history = importlib.import_module('app.services.segmentation.history')
    source = _source()
    bits = np.indices(source.hu_zyx.shape).sum(axis=0) % 2 == 0
    mask = _mask(source, voxels_zyx=bits)
    original = np.column_stack
    pair_allocations = []

    def observed(arrays):
        result = original(arrays)
        if result.shape[1] == 2:
            pair_allocations.append(result.nbytes)
        return result

    monkeypatch.setattr(history.np, 'column_stack', observed)
    monkeypatch.setattr(history, 'MAX_HISTORY_BYTES', budget)
    monkeypatch.setattr(history, 'CHUNK_VOXELS', chunk)
    with pytest.raises(SegmentationValidationError) as caught:
        history.make_delta(None, mask, source.hu_zyx.shape, 0)
    assert caught.value.code == 'history-byte-limit'
    assert sum(pair_allocations) <= budget
    if budget == 16:
        assert pair_allocations == []
    else:
        assert pair_allocations

