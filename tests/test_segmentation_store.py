from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
import importlib
from threading import Event

import numpy as np
import pytest

from app.models.segmentation import SegmentationValidationError, SourceKey, SourceSnapshot


def _api():
    return importlib.import_module("app.services.segmentation.store")


def _source(workspace="mask-test", series="ct", phase=None, revision="process-1"):
    return SourceSnapshot(SourceKey(workspace, series, phase, revision), "stable-fingerprint",
                          np.zeros((4, 5, 6)), np.eye(4), "1.2.3", (), ())


def _mask(source, name="liver", **kwargs):
    from app.models.segmentation import MaskProvenance, MaskRecord
    fields = dict(id=name, organ_code="liver", label="Liver", color="#12abEF", visible=True,
                  revision=1, source_key=source.key, source_fingerprint=source.fingerprint,
                  offset_zyx=(0, 0, 0), voxels_zyx=np.ones((1, 2, 3), dtype=bool),
                  provenance=MaskProvenance("TotalSegmentator", "297", {"engine": "2.18.0"},
                                            "mps", "2026-10-13T00:00:00Z", False))
    fields.update(kwargs)
    return MaskRecord(**fields)


def _publish(store, source, *masks, revision=0, key="apply"):
    return store.publish(source, tuple(masks), expected_collection_revision=revision, idempotency_key=key)


@contextmanager
def _error(code):
    with pytest.raises(SegmentationValidationError, match=".") as caught:
        yield
    assert caught.value.code == code


def test_cropped_overlapping_masks_roundtrip():
    api = _api()
    source = _source()
    a, b = np.zeros((4, 5, 6), dtype=bool), np.zeros((4, 5, 6), dtype=bool)
    a[1:3, 1:4, 2:5] = True
    a[1, 2, 3] = False
    b[2:4, 2:5, 3:6] = True
    masks = (_mask(source, "a", voxels_zyx=a), _mask(source, "b", voxels_zyx=b))
    assert masks[0].offset_zyx == (1, 1, 2)
    assert masks[0].voxels_zyx.shape == (2, 3, 3)
    store = api.SegmentationStore()
    tx = _publish(store, source, *masks)
    for record, full in zip(store.list(source.key).masks, (a, b)):
        np.testing.assert_array_equal(api.reconstruct_mask(record, source.hu_zyx.shape), full)
        assert record.source_key == source.key
        assert record.source_fingerprint == source.fingerprint
    assert all(record.voxels_zyx[tuple(np.array((2, 3, 4)) - record.offset_zyx)] for record in masks)
    assert [c.mask_id for c in tx.changes] == ["a", "b"]
    assert all(c.before is None and c.after is m for c, m in zip(tx.changes, masks))
    shifted = _mask(source, "shifted", offset_zyx=(1, 1, 1), voxels_zyx=a[:3, :4, :5])
    assert shifted.offset_zyx == (2, 2, 3)
    with _error("mask-out-of-bounds"):
        api.reconstruct_mask(masks[0], (1, 1, 1))


def test_publication_is_atomic_bounded_and_workspace_scoped(monkeypatch):
    api = _api()
    assert api.MAX_WORKSPACE_MASK_BYTES == 512 * 1024 * 1024
    monkeypatch.setattr(api, "MAX_WORKSPACE_MASK_BYTES", 12)
    store, source = api.SegmentationStore(), _source()
    first = _mask(source)
    _publish(store, source, first)
    before = store.list(source.key)
    with _error("mask-out-of-bounds"):
        _publish(store, source, _mask(source, "valid"), _mask(source, "bad", offset_zyx=(4, 0, 0)), revision=1)
    assert store.list(source.key) is before
    with _error("mask-byte-limit"):
        _publish(store, source, _mask(source, "a"), _mask(source, "b"), revision=1, key="budget")
    assert store.list(source.key) is before
    other_phase = _source(series="phase-2", phase="phase-2")
    _publish(store, other_phase, _mask(other_phase), revision=1, key="phase")
    with _error("mask-byte-limit"):
        _publish(store, source, _mask(source, "a"), revision=1, key="full")
    other = _source(workspace="independent")
    _publish(store, other, _mask(other))
    assert len(store.list(other.key).masks) == 1
    assert store.list(source.key) is before


def test_structure_limit_is_per_result_not_collection():
    api = _api()
    store, source = api.SegmentationStore(), _source()
    batch = tuple(_mask(source, str(i)) for i in range(129))
    with _error("mask-count-limit"):
        _publish(store, source, *batch)
    assert store.list(source.key).masks == ()
    assert store.list(source.key).revision == 0
    _publish(store, source, *batch[:128])
    _publish(store, source, batch[128], revision=1, key="append")
    assert len(store.list(source.key).masks) == 129
    assert store.list(source.key).revision == 2


def test_idempotent_publish_and_release():
    api = _api()
    store, source, other = api.SegmentationStore(), _source(), _source(workspace="other")
    mask = _mask(source)
    tx = _publish(store, source, mask)
    _publish(store, other, _mask(other))
    assert _publish(store, source, replace(mask)) is tx
    _publish(store, source, _mask(source, "second"), revision=1, key="second")
    assert _publish(store, source, mask) is tx
    before = store.list(source.key)
    with _error("collection-revision-conflict"):
        _publish(store, source, _mask(source, "third"), key="stale")
    with _error("idempotency-conflict"):
        _publish(store, source, replace(mask, label="changed"))
    different_voxels = np.ones((1, 2, 3), dtype=bool)
    different_voxels[0, 0, 0] = False
    with _error("idempotency-conflict"):
        _publish(store, source, replace(mask, voxels_zyx=different_voxels))
    with _error("idempotency-conflict"):
        _publish(store, source, mask, revision=2)
    assert store.list(source.key) is before
    store.release(source.key.workspace_id)
    released = store.list(source.key)
    assert released.masks == () and released.revision > before.revision
    store.release(source.key.workspace_id)
    assert store.list(source.key) == released
    with _error("workspace-released"):
        _publish(store, source, mask)
    with _error("workspace-released"):
        _publish(store, _source(revision="unseen-stale"), _mask(_source(revision="unseen-stale")),
                 revision=released.revision, key="late")
    assert len(store.list(other.key).masks) == 1


@pytest.mark.parametrize("change", [
    {"source_key": SourceKey("foreign", "ct", None, "process-1")},
    {"source_key": SourceKey("mask-test", "ct", "other-phase", "process-1")},
    {"source_key": SourceKey("mask-test", "ct", None, "stale")},
    {"source_fingerprint": "different"},
])
def test_source_binding_failure_leaves_batch_unchanged(change):
    api = _api()
    store, source = api.SegmentationStore(), _source()
    with _error("mask-source-mismatch"):
        _publish(store, source, _mask(source, "good"), _mask(source, "bad", **change))
    assert store.list(source.key).masks == ()
    assert store.list(source.key).revision == 0


def test_duplicate_ids_and_failed_request_retry():
    api = _api()
    store, source = api.SegmentationStore(), _source()
    mask = _mask(source)
    with _error("duplicate-mask-id"):
        _publish(store, source, mask, mask)
    _publish(store, source, mask)
    before = store.list(source.key)
    with _error("duplicate-mask-id"):
        _publish(store, source, mask, revision=1, key="new")
    assert store.list(source.key) is before


def test_existing_collection_cannot_rebind_source_fingerprint():
    api = _api()
    store, source = api.SegmentationStore(), _source()
    _publish(store, source, _mask(source))
    before = store.list(source.key)
    changed = replace(source, fingerprint="foreign-grid-or-content")
    with _error("mask-source-mismatch"):
        _publish(store, changed, _mask(changed, "second"), revision=1, key="second")
    assert store.list(source.key) is before


def test_allocation_failure_does_not_consume_revision_budget_or_replay_key(monkeypatch):
    api = _api()
    store, source = api.SegmentationStore(), _source()
    _publish(store, source, _mask(source))
    before = store.list(source.key)
    transaction = api.MaskTransaction
    def fail_allocation(*args, **kwargs):
        raise MemoryError("synthetic transaction allocation failure")
    monkeypatch.setattr(api, "MaskTransaction", fail_allocation)
    second = _mask(source, "second")
    with pytest.raises(MemoryError):
        _publish(store, source, second, revision=1, key="second")
    assert store.list(source.key) is before
    monkeypatch.setattr(api, "MaskTransaction", transaction)
    _publish(store, source, second, revision=1, key="second")
    assert store.list(source.key).revision == 2
    assert len(store.list(source.key).masks) == 2


def test_concurrent_identical_replays_publish_only_once():
    api = _api()
    store, source = api.SegmentationStore(), _source()
    mask = _mask(source)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: _publish(store, source, mask), range(8)))
    assert all(result is results[0] for result in results)
    assert store.list(source.key).revision == 1
    assert len(store.list(source.key).masks) == 1


def test_mask_buffers_and_metadata_are_owned_and_immutable():
    api = _api()
    from app.models.segmentation import MaskProvenance
    source, raw, versions = _source(), np.ones((2, 3, 4), dtype=bool), {"engine": "1"}
    provenance = MaskProvenance("engine", "model", versions, "cpu", "now", False)
    offset = [0, 0, 0]
    mask = _mask(source, voxels_zyx=raw, provenance=provenance, offset_zyx=offset)
    store = api.SegmentationStore()
    tx = _publish(store, source, mask)
    raw[:] = False
    versions["engine"] = "changed"
    offset[0] = 20
    listed = store.list(source.key).masks[0]
    assert listed.voxels_zyx.all() and listed.offset_zyx == (0, 0, 0)
    assert listed.provenance.versions["engine"] == "1"
    with pytest.raises(TypeError):
        listed.provenance.versions["engine"] = "bad"
    with pytest.raises(FrozenInstanceError):
        listed.label = "bad"
    for array in (listed.voxels_zyx, tx.changes[0].after.voxels_zyx, np.asarray(listed.voxels_zyx)):
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(ValueError):
            array.flat[0] = False
    with pytest.raises(ValueError):
        listed.voxels_zyx.shape = (24,)
    with pytest.raises(ValueError):
        listed.voxels_zyx.dtype = np.uint8
    full = api.reconstruct_mask(listed, (4, 5, 6))
    full[:] = False
    assert listed.voxels_zyx.all()


@pytest.mark.parametrize("change", [
    {"voxels_zyx": np.ones((2, 3), dtype=bool)},
    {"voxels_zyx": np.ones((1, 2, 3), dtype=np.uint8)},
    {"voxels_zyx": np.zeros((1, 2, 3), dtype=bool)},
    {"voxels_zyx": np.empty((0, 2, 3), dtype=bool)},
    {"offset_zyx": (-1, 0, 0)}, {"offset_zyx": (0.5, 0, 0)},
    {"offset_zyx": (0, 0)}, {"revision": 0}, {"visible": "yes"},
    {"label": []}, {"color": []}, {"provenance": {}},
])
def test_invalid_masks_rejected(change):
    _api()
    with pytest.raises(SegmentationValidationError):
        _mask(_source(), **change)


def test_oversized_mask_rejected_without_materializing_input():
    _api()
    huge = np.broadcast_to(np.array(True), (1024, 1024, 513))
    with _error("mask-byte-limit"):
        _mask(_source(), voxels_zyx=huge)


@pytest.mark.parametrize("revision,key,batch", [(-1, "x", True), (True, "x", True),
                                               (0, "", True), (0, "x", False)])
def test_invalid_commands_do_not_mutate(revision, key, batch):
    api = _api()
    store, source = api.SegmentationStore(), _source()
    with pytest.raises(SegmentationValidationError):
        _publish(store, source, *([_mask(source)] if batch else []), revision=revision, key=key)
    assert store.list(source.key).revision == 0


def test_competing_publications_have_one_winner():
    api = _api()
    store, source = api.SegmentationStore(), _source()
    def publish(index):
        try:
            return _publish(store, source, _mask(source, str(index)), key=str(index))
        except SegmentationValidationError as exc:
            return exc.code
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(publish, range(8)))
    assert results.count("collection-revision-conflict") == 7
    assert len(store.list(source.key).masks) == 1
    assert store.list(source.key).revision == 1


def test_release_waits_for_publication_without_blocking_other_workspaces(monkeypatch):
    api = _api()
    store, source, other = api.SegmentationStore(), _source(), _source(workspace="other")
    entered, resume, releasing = Event(), Event(), Event()
    validate = api._validate_mask
    def blocked_validate(snapshot, mask):
        if snapshot.key == source.key:
            entered.set()
            assert resume.wait(5)
        return validate(snapshot, mask)
    def release():
        releasing.set()
        store.release(source.key.workspace_id)
    monkeypatch.setattr(api, "_validate_mask", blocked_validate)
    with ThreadPoolExecutor(max_workers=3) as pool:
        publishing = pool.submit(_publish, store, source, _mask(source))
        try:
            assert entered.wait(5)
            closing = pool.submit(release)
            assert releasing.wait(5)
            with pytest.raises(TimeoutError):
                closing.result(timeout=0.05)
            pool.submit(_publish, store, other, _mask(other)).result(timeout=5)
        finally:
            resume.set()
        publishing.result(timeout=5)
        closing.result(timeout=5)
    assert store.list(source.key).masks == ()
    assert len(store.list(other.key).masks) == 1


def test_release_hook_preserves_views_and_allows_fresh_workspace_lifetime(tmp_path, monkeypatch):
    api = _api()
    from app.models.viewer import ViewRecord
    from app.schemas.dicom import LoadFolderRequest
    from app.services.segmentation.source import capture_source
    from app.services.series_registry import series_registry
    from app.services.view_registry import view_registry
    from app.services.workspace_activity import workspace_activity_service
    from app.sockets.runtime import view_socket_hub
    from tests.support.dicom_phantoms import write_ct_series
    store = api.SegmentationStore()
    monkeypatch.setattr(api, "segmentation_store", store)
    workspace = "mask-reload-integration"
    write_ct_series(tmp_path, np.arange(120).reshape(4, 5, 6))
    def load():
        response = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), workspace_id=workspace)
        return capture_source(series_registry.get(response.series_id, workspace_id=workspace), phase_id=None)
    try:
        old = load()
        # An unpublished snapshot must be invalidated too.
        view = ViewRecord(view_id="mask-release-view", series_id=old.key.series_id,
                          workspace_id=workspace, view_type="Stack", width=64, height=64)
        view_registry._view_by_id[view.view_id] = view
        view_socket_hub.bind_view("mask-release-sid", view.view_id)
        result = workspace_activity_service.release(workspace)
        assert result == {"workspaceId": workspace, "releasedViewCount": 1}
        assert series_registry.list_all(workspace_id=workspace) == []
        assert view_registry.list_all(workspace_id=workspace) == []
        assert view_socket_hub.is_view_closed(view.view_id)
        rev = store.list(old.key).revision
        with _error("workspace-released"):
            _publish(store, old, _mask(old), revision=rev)
        fresh = load()
        assert fresh.fingerprint == old.fingerprint
        assert fresh.key.data_revision != old.key.data_revision
        _publish(store, fresh, _mask(fresh), revision=rev)
        assert len(store.list(fresh.key).masks) == 1
        with _error("workspace-released"):
            _publish(store, old, _mask(old), revision=store.list(old.key).revision, key="late")
        workspace_activity_service.release(workspace)
        assert store.list(fresh.key).masks == ()
        next_lifetime = load()
        _publish(store, next_lifetime, _mask(next_lifetime), revision=store.list(next_lifetime.key).revision)
        # Direct store release must also bar the still-registered old source.
        store.release(workspace)
        with _error("workspace-released"):
            _publish(store, next_lifetime, _mask(next_lifetime), revision=store.list(next_lifetime.key).revision)
    finally:
        workspace_activity_service.release(workspace)
