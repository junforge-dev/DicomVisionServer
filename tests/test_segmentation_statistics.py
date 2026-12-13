from dataclasses import replace
import importlib
from threading import Event

import numpy as np
import pydicom
import pytest

from app.services.segmentation.store import SegmentationStore
from tests.test_segmentation_store import _source, _mask, _publish


def api():
    return importlib.import_module('app.services.segmentation.statistics')


def test_counts_volume_population_sd_and_nonfinite_exclusion():
    source = replace(_source(), hu_zyx=np.array([[[1., 3., np.nan], [5., np.inf, 7.]]]),
                     ijk_to_lps=np.diag([.5, 2., 3., 1.]))
    stats = api().compute_stats(source, _mask(source))
    assert stats.voxel_count == 6 and stats.valid_sample_count == 4
    assert stats.volume_cm3 == pytest.approx(.018)
    assert (stats.mean, stats.minimum, stats.maximum) == (4., 1., 7.)
    assert stats.population_sd == pytest.approx(np.sqrt(5))


def test_padding_ranges_bound_to_snapshot_per_frame_fractional_negative_slope(tmp_path):
    from tests.support.dicom_phantoms import write_ct_series
    from tests.test_segmentation_source import _load
    from app.services.segmentation.source import capture_source, assert_source_current
    phantom = write_ct_series(tmp_path, np.arange(12).reshape(2, 2, 3))
    for index, path in enumerate(phantom.paths):
        ds = pydicom.dcmread(path)
        ds.PixelPaddingValue = 1 if index == 0 else 7
        ds.PixelPaddingRangeLimit = 2 if index == 0 else 8
        ds['PixelPaddingValue'].VR = ds['PixelPaddingRangeLimit'].VR = 'SS'
        ds.RescaleSlope = .5 if index == 0 else -2
        ds.RescaleIntercept = .25 if index == 0 else 100
        ds.save_as(path, enforce_file_format=True)
    series = _load(tmp_path)
    source = capture_source(series, phase_id=None)
    mask = _mask(source, voxels_zyx=np.ones((2, 2, 3), bool))
    stats = api().compute_stats(source, mask)
    assert stats.voxel_count == 12 and stats.valid_sample_count == 8
    expected = [.25, 1.75, 2.25, 2.75, 88., 82., 80., 78.]
    assert stats.mean == pytest.approx(sum(expected) / 8)
    assert stats.population_sd == pytest.approx(np.std(expected))
    np.testing.assert_array_equal(source.hu_zyx[0], np.arange(6).reshape(2, 3) * .5 + .25)
    ds = pydicom.dcmread(phantom.paths[0]); ds.PixelPaddingValue = 0
    ds.save_as(phantom.paths[0], enforce_file_format=True)
    assert api().compute_stats(source, mask) == stats
    with pytest.raises(Exception):
        assert_source_current(source, series)


def _capture_decimal_padding(tmp_path, stored, slope, intercept, range_end):
    from tests.support.dicom_phantoms import write_ct_series
    from tests.test_segmentation_source import _load
    from app.services.segmentation.source import capture_source

    phantom = write_ct_series(tmp_path, stored)
    for path in phantom.paths:
        dataset = pydicom.dcmread(path)
        dataset.RescaleSlope = slope
        dataset.RescaleIntercept = intercept
        dataset.add_new((0x0028, 0x0120), 'SS', 11)
        if range_end is not None:
            dataset.add_new((0x0028, 0x0121), 'SS', range_end)
        dataset.save_as(path, enforce_file_format=True)
    return capture_source(_load(tmp_path), phase_id=None)


def test_padding_that_rounds_to_valid_hu_in_statistics_inference_and_radiomics(tmp_path):
    from app.models.segmentation import SegmentationValidationError
    from app.services.local_ai.ct_pixels import inference_hu
    from app.services.segmentation.radiomics import prepare

    stored = np.full((3, 4, 12), 12, dtype=np.int16)
    stored[1, 2, 9] = 11
    source = _capture_decimal_padding(tmp_path, stored, 1e-7, -1000, None)
    np.testing.assert_array_equal(source.hu_zyx, np.full(stored.shape, -1000, np.float32))
    # Cross a packed-byte boundary inside a crop that starts away from the origin.
    selected = np.ones((2, 3, 4), bool)
    def crop():
        return _mask(source, offset_zyx=(1, 1, 7), voxels_zyx=selected)

    stats = api().compute_stats(source, crop())
    assert (stats.voxel_count, stats.valid_sample_count, stats.mean) == (24, 23, -1000)
    np.testing.assert_array_equal(inference_hu(source), np.where(stored == 11, -1024, -1000))
    with pytest.raises(SegmentationValidationError, match='radiomics-invalid-hu'):
        prepare(tmp_path, source, crop())
    selected[0, 1, 2] = False
    assert prepare(tmp_path, source, crop())['voxel_count'] == 23
    assert np.all(source.hu_zyx == -1000)


def test_padding_placement_is_part_of_the_source_fingerprint_when_hu_alias(tmp_path):
    from app.services.segmentation.source import capture_source
    from tests.test_segmentation_source import _load

    stored = np.full((2, 2, 3), 12, np.int16)
    stored[:, 0, 0] = 11
    original = _capture_decimal_padding(tmp_path, stored, 1e-7, -1000, None)
    for path in tmp_path.glob("*.dcm"):
        dataset = pydicom.dcmread(path)
        pixels = dataset.pixel_array.copy()
        pixels[0, 0], pixels[0, 1] = 12, 11
        dataset.PixelData = pixels.tobytes()
        dataset.save_as(path, enforce_file_format=True)
    shifted = capture_source(_load(tmp_path, workspace="shifted-padding"), phase_id=None)
    np.testing.assert_array_equal(shifted.hu_zyx, original.hu_zyx)
    assert shifted.padding_hu_ranges == original.padding_hu_ranges
    assert shifted.fingerprint != original.fingerprint


@pytest.mark.parametrize('slope,intercept', [(.1, .2), (-.1, .2), (1e-7, 2e-7), (-1e-7, 2e-7)])
@pytest.mark.parametrize('range_end', [None, 13], ids=['single', 'range'])
def test_decimal_padding_capture_excludes_endpoints_not_nearby_valid_hu(tmp_path, slope, intercept, range_end):
    stored = np.tile(np.array([[10, 11, 12], [13, 14, 11]], dtype=np.int16), (2, 1, 1))
    source = _capture_decimal_padding(tmp_path, stored, slope, intercept, range_end)
    before = source.hu_zyx.tobytes()
    # Calibrate in double precision before rounding to the stored float32 volume.
    expected_hu = (stored.astype(np.float64) * slope + intercept).astype(np.float32)
    np.testing.assert_array_equal(source.hu_zyx, expected_hu)
    padding = stored == 11 if range_end is None else (stored >= 11) & (stored <= 13)
    stats = api().compute_stats(source, _mask(source, voxels_zyx=np.ones(stored.shape, bool)))
    assert stats.voxel_count == 12 and stats.volume_cm3 == pytest.approx(.015)
    assert stats.valid_sample_count == (8 if range_end is None else 4)
    valid_hu = expected_hu[~padding].astype(np.float64)
    assert stats.mean == pytest.approx(float(valid_hu.mean()), rel=1e-12, abs=1e-20)
    assert stats.minimum == float(valid_hu.min())
    assert stats.maximum == float(valid_hu.max())
    assert stats.population_sd == pytest.approx(float(valid_hu.std()), rel=1e-12, abs=1e-20)
    padding_stats = api().compute_stats(source, _mask(source, voxels_zyx=padding))
    assert padding_stats.voxel_count == (4 if range_end is None else 8)
    assert padding_stats.valid_sample_count == 0
    assert (padding_stats.mean, padding_stats.minimum, padding_stats.maximum, padding_stats.population_sd) == (None,) * 4
    endpoint_hu = [float(expected_hu[0, 0, 1]), float(expected_hu[0, 1, 0] if range_end else expected_hu[0, 0, 1])]
    assert source.padding_hu_ranges == (tuple(sorted(endpoint_hu)),) * 2
    assert source.hu_zyx.tobytes() == before and not source.hu_zyx.flags.writeable


@pytest.mark.parametrize('slope', [.1, -.1])
def test_decimal_all_padding_capture_has_null_hu_stats(tmp_path, slope):
    source = _capture_decimal_padding(tmp_path, np.full((2, 2, 3), 11, dtype=np.int16), slope, .2, None)
    stats = api().compute_stats(source, _mask(source, voxels_zyx=np.ones((2, 2, 3), bool)))
    assert stats.voxel_count == 12 and stats.volume_cm3 == pytest.approx(.015)
    assert stats.valid_sample_count == 0
    assert (stats.mean, stats.minimum, stats.maximum, stats.population_sd) == (None,) * 4


def test_empty_manual_stats_have_no_invented_hu():
    source = _source()
    mask = _mask(source, voxels_zyx=np.zeros((1, 1, 1), bool), manual_empty=True,
                 provenance=replace(_mask(source).provenance, manually_edited=True))
    stats = api().compute_stats(source, mask)
    assert (stats.voxel_count, stats.volume_cm3, stats.valid_sample_count) == (0, 0, 0)
    assert (stats.mean, stats.minimum, stats.maximum, stats.population_sd) == (None,) * 4


def test_statistics_temporary_values_are_chunk_bounded(monkeypatch):
    mod = api()
    source = replace(_source(), hu_zyx=np.array([[[1., 3., np.nan], [5., np.inf, 7.]]]))
    mask = _mask(source)
    monkeypatch.setattr(mod, 'STATS_CHUNK_VOXELS', 2, raising=False)
    original = np.isfinite
    def bounded_isfinite(values, *args, **kwargs):
        assert np.size(values) <= 2, 'Statistics allocated a full layer of selected values'
        return original(values, *args, **kwargs)
    monkeypatch.setattr(np, 'isfinite', bounded_isfinite)
    stats = mod.compute_stats(source, mask)
    assert stats.voxel_count == 6 and stats.valid_sample_count == 4
    assert stats.mean == 4. and stats.population_sd == pytest.approx(np.sqrt(5))


def wait_until(predicate):
    import time
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.005)
    pytest.fail('Statistics worker did not finish')


def test_async_retains_prior_and_coalesces_latest_outside_store_lock(monkeypatch):
    from tests.test_segmentation_history import edit
    mod = api()
    store, source = SegmentationStore(), _source()
    _publish(store, source, _mask(source))
    service = mod.StatisticsService(store, workers=1)
    entered, resume = Event(), Event()
    original = mod.compute_stats
    try:
        first = store.list(source.key).masks[0]
        service.request(source, first)
        wait_until(lambda: not service.get(source.key, first.id).busy)
        prior = service.get(source.key, first.id).stats
        def paused(source, mask):
            entered.set()
            assert resume.wait(5)
            return original(source, mask)
        monkeypatch.setattr(mod, 'compute_stats', paused)
        edit(store, source, first, replace(first, label='revision2'), 's2')
        service.request(source, store.list(source.key).masks[0])
        assert entered.wait(5)
        for n in range(12):
            mask = store.list(source.key).masks[0]
            edit(store, source, mask, replace(mask, label=f'rev{n}'), f's{n+3}')
            service.request(source, store.list(source.key).masks[0])
        assert service.resource_info()['active'] == 1
        assert service.resource_info()['pending'] == 1
        status = service.get(source.key, first.id)
        assert status.busy and status.stats == prior
        latest = store.list(source.key).masks[0]
        resume.set()
        wait_until(lambda: not service.get(source.key, first.id).busy)
        assert service.get(source.key, first.id).stats.mask_revision == latest.revision
    finally:
        resume.set()
        service.close()


def test_async_release_clears_pending_and_cannot_resurrect(monkeypatch):
    mod = api()
    store, source = SegmentationStore(), _source()
    _publish(store, source, _mask(source), _mask(source, 'other'))
    service = mod.StatisticsService(store, workers=1)
    entered, resume = Event(), Event()
    original = mod.compute_stats
    def paused(*args):
        entered.set()
        assert resume.wait(5)
        return original(*args)
    monkeypatch.setattr(mod, 'compute_stats', paused)
    try:
        first, other = store.list(source.key).masks
        service.request(source, first)
        assert entered.wait(5)
        service.request(source, other)
        store.release(source.key.workspace_id)
        assert service.resource_info()['pending'] == 0
        assert service.get(source.key, first.id) is None
        resume.set()
        wait_until(lambda: service.resource_info()['active'] == 0)
        assert service.get(source.key, first.id) is None
        assert service.get(source.key, other.id) is None
    finally:
        resume.set()
        service.close()


def test_async_budget_refusal_does_not_queue_retain_or_mutate(monkeypatch):
    mod = api()
    store, source = SegmentationStore(), _source()
    _publish(store, source, _mask(source))
    service = mod.StatisticsService(store)
    monkeypatch.setattr(mod, 'MAX_STATS_BYTES', 1)
    try:
        with pytest.raises(Exception, match='statistics'):
            service.request(source, store.list(source.key).masks[0])
        assert service.resource_info()['pending'] == service.resource_info()['active'] == 0
        assert service.get(source.key, 'liver') is None
    finally:
        service.close()


def test_async_large_source_owns_only_crop_and_preserves_values(monkeypatch):
    import weakref
    import gc
    mod = api()
    hu = np.zeros((16, 16, 16), np.float32)
    hu[7:9, 5:7, 4:7] = [[[1., 3., np.nan], [5., np.inf, 7.]],
                          [[10., 12., 14.], [16., 18., 20.]]]
    padding = (None,) * 7 + ((3., 5.), (12., 16.)) + (None,) * 7
    source = replace(_source(), hu_zyx=hu, ijk_to_lps=np.diag([.5, 2., 3., 1.]),
                     padding_hu_ranges=padding)
    store = SegmentationStore()
    _publish(store, source, _mask(source, offset_zyx=(7, 5, 4), voxels_zyx=np.ones((2, 2, 3), bool)))
    mask = store.list(source.key).masks[0]
    service = mod.StatisticsService(store, workers=1)
    entered, resume = Event(), Event()
    original = mod.compute_stats
    def paused(crop, current):
        entered.set()
        assert resume.wait(5)
        return original(crop, current)
    monkeypatch.setattr(mod, 'compute_stats', paused)
    monkeypatch.setattr(mod, 'MAX_STATS_BYTES', 1024)
    reference, array_reference, key = weakref.ref(source), weakref.ref(source.hu_zyx), source.key
    try:
        assert service.request(source, mask).busy
        assert entered.wait(5)
        del source
        gc.collect()
        assert reference() is None and array_reference() is None
        assert 0 < service.resource_info()['bytes'] <= 1024
        resume.set()
        wait_until(lambda: not service.get(key, mask.id).busy)
        stats = service.get(key, mask.id).stats
        assert stats.voxel_count == 12 and stats.valid_sample_count == 5
        assert stats.volume_cm3 == pytest.approx(.036)
        assert (stats.mean, stats.minimum, stats.maximum) == (11.2, 1., 20.)
        assert stats.population_sd == pytest.approx(np.std([1., 7., 10., 18., 20.]))
    finally:
        resume.set()
        service.close()


def test_async_reserves_scratch_before_copying_crop(monkeypatch):
    from app.models.segmentation import SegmentationValidationError
    mod = api()
    store, source = SegmentationStore(), _source()
    _publish(store, source, _mask(source))
    mask = store.list(source.key).masks[0]
    # Six float32 HU, six bool mask voxels, and a 4x4 float64 affine fit;
    # the computation's scratch arrays do not.
    monkeypatch.setattr(mod, 'MAX_STATS_BYTES', 158)
    def no_copy(*args, **kwargs):
        pytest.fail('Statistics copied the crop before reserving scratch space')
    monkeypatch.setattr(mod, '_stats_crop', no_copy)
    service = mod.StatisticsService(store)
    try:
        with pytest.raises(SegmentationValidationError) as caught:
            service.request(source, mask)
        assert caught.value.code == 'statistics-limit'
        assert service.resource_info() == dict(active=0, pending=0, bytes=0)
        assert service.get(source.key, mask.id) is None
    finally:
        service.close()


def test_async_crop_budget_includes_active_and_pending_work(monkeypatch):
    from app.models.segmentation import SegmentationValidationError
    mod = api()
    store, source = SegmentationStore(), _source()
    _publish(store, source, *(_mask(source, name) for name in ('a', 'b', 'c')))
    first, second, third = store.list(source.key).masks
    service = mod.StatisticsService(store, workers=1)
    entered, resume = Event(), Event()
    original = mod.compute_stats
    def paused(*args):
        entered.set()
        assert resume.wait(5)
        return original(*args)
    monkeypatch.setattr(mod, 'compute_stats', paused)
    try:
        service.request(source, first)
        assert entered.wait(5)
        per_job = service.resource_info()['bytes']
        monkeypatch.setattr(mod, 'MAX_STATS_BYTES', 2 * per_job)
        service.request(source, second)
        before = service.resource_info()
        assert before == dict(active=1, pending=1, bytes=2 * per_job)
        def no_copy(*args, **kwargs):
            pytest.fail('Statistics copied an over-budget queued crop')
        monkeypatch.setattr(mod, '_stats_crop', no_copy)
        with pytest.raises(SegmentationValidationError) as caught:
            service.request(source, third)
        assert caught.value.code == 'statistics-limit'
        assert service.resource_info() == before
        assert service.get(source.key, third.id) is None
        resume.set()
        wait_until(lambda: not service.get(source.key, second.id).busy)
        assert service.get(source.key, second.id).stats.voxel_count == 6
    finally:
        resume.set()
        service.close()


def test_async_stale_mask_completion_is_not_published(monkeypatch):
    from tests.test_segmentation_history import edit
    mod = api()
    store, source = SegmentationStore(), _source()
    _publish(store, source, _mask(source))
    service = mod.StatisticsService(store, workers=1)
    entered, resume = Event(), Event()
    original = mod.compute_stats
    def paused(*args):
        entered.set()
        assert resume.wait(5)
        return original(*args)
    monkeypatch.setattr(mod, 'compute_stats', paused)
    try:
        mask = store.list(source.key).masks[0]
        service.request(source, mask)
        assert entered.wait(5)
        edit(store, source, mask, replace(mask, label='new'), 'edit')
        resume.set()
        wait_until(lambda: service.resource_info()['active'] == 0)
        status = service.get(source.key, mask.id)
        assert status.stats is None and status.error and not status.busy
    finally:
        resume.set()
        service.close()

