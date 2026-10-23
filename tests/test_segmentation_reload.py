from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import Event

import numpy as np
import pytest
from pydicom.uid import generate_uid

from app.models.segmentation import SegmentationValidationError
from app.schemas.dicom import LoadFolderRequest
from app.services.segmentation import store as store_module
from app.services.segmentation.source import capture_source
from app.services.series_registry import series_registry
from tests.support.dicom_phantoms import write_ct_series
from tests.test_segmentation_store import _mask, _publish
from tests.test_segmentation_history import move


@pytest.fixture
def reload_store(monkeypatch):
    store = store_module.SegmentationStore()
    monkeypatch.setattr(store_module, 'segmentation_store', store)
    yield store
    for workspace in ('reload-a', 'reload-b'):
        store.release(workspace)
        series_registry.clear(workspace)


def load(folder, workspace='reload-a'):
    result = series_registry.load_folder(LoadFolderRequest(folderPath=str(folder)), workspace_id=workspace)
    return series_registry.get(result.series_id, workspace_id=workspace)


def publish(store, source, key):
    return _publish(store, source, _mask(source), revision=store.list(source.key).revision, key=key)


@pytest.mark.parametrize('undo_old', [False, True])
def test_reload_reclaims_only_replaced_source_masks_history_and_replays(reload_store, tmp_path, monkeypatch, undo_old):
    store = reload_store
    for name in ('target', 'other'):
        write_ct_series(tmp_path / name, np.arange(120).reshape(4, 5, 6))
    old = capture_source(load(tmp_path / 'target'), phase_id=None)
    other = capture_source(load(tmp_path / 'other'), phase_id=None)
    foreign = capture_source(load(tmp_path / 'target', 'reload-b'), phase_id=None)
    for source, key in ((other, 'other'), (foreign, 'foreign'), (old, 'old')):
        publish(store, source, key)
    if undo_old:
        move(store, old, 'undo', 'old-undo')
    move(store, other, 'undo', 'other-undo')
    other_collection = store.list(other.key)
    foreign_collection = store.list(foreign.key)
    fresh = capture_source(load(tmp_path / 'target'), phase_id=None)
    state = store._workspace('reload-a')
    assert fresh.key != old.key
    assert store.list(old.key).masks == ()
    assert state.byte_count == 0
    assert all(e.source_key != old.key for e in (*state.undo, *state.redo))
    assert set(state.requests) == {'other', 'other-undo'}
    assert store.list(other.key) is other_collection
    assert store.list(foreign.key) is foreign_collection
    move(store, other, 'redo', 'other-redo')
    monkeypatch.setattr(store_module, 'MAX_WORKSPACE_MASK_BYTES', 12)
    publish(store, fresh, 'fresh')
    assert state.byte_count == 12
    assert not state.ever_released


@pytest.mark.parametrize('command', ['publish', 'replay', 'transact', 'undo'])
def test_reload_rejects_late_old_source_commands(reload_store, tmp_path, command):
    store = reload_store
    write_ct_series(tmp_path, np.arange(120).reshape(4, 5, 6))
    old = capture_source(load(tmp_path), phase_id=None)
    mask = _mask(old)
    _publish(store, old, mask, key='initial')
    fresh = capture_source(load(tmp_path), phase_id=None)
    before = store.history_info('reload-a')
    with pytest.raises(SegmentationValidationError) as caught:
        if command == 'publish':
            publish(store, old, 'late')
        elif command == 'replay':
            _publish(store, old, mask, key='initial')
        elif command == 'transact':
            store.transact(old, (), expected_collection_revision=store.list(old.key).revision, idempotency_key='late')
        else:
            move(store, old, 'undo', 'late')
    assert caught.value.code == 'source-not-current'
    assert store.history_info('reload-a') == before
    assert store.list(old.key).masks == ()
    publish(store, fresh, 'fresh')


def test_reload_reclaims_every_virtual_phase_but_not_manifest_refresh(reload_store, tmp_path):
    store = reload_store
    uid, study, frame = generate_uid(), generate_uid(), generate_uid()
    for phase in (1, 2):
        phantom = write_ct_series(tmp_path / f'time-{phase}', np.arange(60).reshape(3, 4, 5),
                                  series_uid=uid, study_uid=study, frame_of_reference_uid=frame,
                                  temporal_position_identifier=phase)
        for path in phantom.paths:
            path.rename(tmp_path / f'temporal-{phase}-{path.name}')
    parent = load(tmp_path)
    phases = [s for s in series_registry.list_all(workspace_id='reload-a') if s.is_virtual]
    assert len(phases) == 2
    sources = [capture_source(p, phase_id=p.series_id) for p in phases]
    for n, source in enumerate(sources):
        publish(store, source, f'phase-{n}')
    series_registry.ensure_four_d_phase_series(parent.series_id, workspace_id='reload-a')
    assert all(store.list(s.key).masks for s in sources)
    load(tmp_path)
    assert all(not store.list(s.key).masks for s in sources)
    state = store._workspace('reload-a')
    assert state.byte_count == 0
    assert not state.undo and not state.redo and not state.requests


def test_reload_waits_for_store_guard_before_taking_registry_guard(reload_store, tmp_path):
    store = reload_store
    write_ct_series(tmp_path, np.arange(120).reshape(4, 5, 6))
    old = capture_source(load(tmp_path), phase_id=None)
    publish(store, old, 'old')
    started = Event()

    def reload():
        started.set()
        return load(tmp_path)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with store.publication_guard('reload-a'):
            pending = pool.submit(reload)
            assert started.wait(5)
            with pytest.raises(TimeoutError):
                pending.result(timeout=.05)
            assert series_registry.publication_guard().acquire(timeout=1)
            series_registry.publication_guard().release()
        pending.result(timeout=5)
    assert not store.list(old.key).masks


def test_statistics_finishing_after_reload_cannot_publish_old_result(reload_store, tmp_path, monkeypatch):
    from app.services.segmentation import statistics
    from tests.test_segmentation_statistics import wait_until

    store = reload_store
    write_ct_series(tmp_path, np.arange(120).reshape(4, 5, 6))
    old = capture_source(load(tmp_path), phase_id=None)
    publish(store, old, 'old')
    service = statistics.StatisticsService(store, workers=1)
    entered, resume = Event(), Event()
    compute = statistics.compute_stats

    def paused(*args):
        entered.set()
        assert resume.wait(5)
        return compute(*args)

    monkeypatch.setattr(statistics, 'compute_stats', paused)
    try:
        service.request(old, store.list(old.key).masks[0])
        assert entered.wait(5)
        fresh = capture_source(load(tmp_path), phase_id=None)
        publish(store, fresh, 'fresh')
        fresh_collection = store.list(fresh.key)
        resume.set()
        wait_until(lambda: service.resource_info()['active'] == 0)
        status = service.get(old.key, 'liver')
        assert status.stats is None and status.error
        assert store.list(fresh.key) is fresh_collection
        assert not store.list(old.key).masks
    finally:
        resume.set()
        service.close()
