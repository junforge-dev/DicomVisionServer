from dataclasses import replace

import numpy as np
import pytest

from app.models.segmentation import MaskProvenance, MaskRecord, SegmentationValidationError, SourceKey, SourceSnapshot
from app.services.local_ai.results import LIMITS, ValidatedResults, validate_results
from app.services.segmentation.nrrd import NrrdVolume, write_nrrd
from tests.test_local_ai_results import outputs


ORGANS = ('kidney_cyst_left', 'kidney_cyst_right')


def source(shape=(8, 9, 10)):
    affine = np.diag([.8, .7, 2.5, 1.])
    affine[:3, 3] = [-20, 12, 31]
    return SourceSnapshot(SourceKey('ws', 'series', '2', 'rev'), 'ct', np.zeros(shape),
                          affine, '1.2.3', (), ())


def mask(ct, organ, points):
    data = np.zeros(ct.hu_zyx.shape, bool)
    for point in points:
        data[point] = True
    provenance = MaskProvenance('TotalSegmentator', 'total-fast-297', {'TotalSegmentator': '2.18.0'},
                                'cpu', '2026-11-24T00:00:00Z', False)
    return MaskRecord(organ, organ, organ, '#123456', True, 1, ct.key, ct.fingerprint,
                      (0, 0, 0), data, provenance)


def split(ct, masks=(), empty=(), cancelled=lambda: False):
    from app.services.local_ai.renal_cysts import split_renal_cysts
    return split_renal_cysts(ct, ValidatedResults(masks, empty), cancelled=cancelled)


def test_split_matches_voxplane_native_renal_fixture():
    from app.services.local_ai.renal_cysts import ORGANS as supported
    assert supported == ORGANS
    ct = source()
    left = mask(ct, ORGANS[0], [(0, 0, 0), (1, 1, 1), (4, 3, 2)])
    right = mask(ct, ORGANS[1], [(4, 3, 3)])
    batch, lesions = split(ct, (right, left))
    assert not batch.empty_organs
    assert [(l['side'], l['number'], l['voxel_count']) for l in lesions] == [
        ('left', 1, 2), ('left', 2, 1), ('right', 1, 1)]
    # VoxPlane read_renal_cysts on its original synthetic bilateral fixture.
    np.testing.assert_allclose([l['center_lps_mm'] for l in lesions],
                               [[-19.6, 12.35, 32.25], [-18.4, 14.1, 41], [-17.6, 14.1, 41]])
    np.testing.assert_allclose([l['volume_ml'] for l in lesions], [.0028, .0014, .0014])
    assert [m.id for m in batch.masks] == [l['mask_id'] for l in lesions]
    assert len({m.id for m in (*batch.masks, left, right)}) == 5
    assert [m.offset_zyx for m in batch.masks] == [(0, 0, 0), (4, 3, 2), (4, 3, 3)]
    expected = np.zeros((2, 2, 2), bool)
    expected[0, 0, 0] = expected[1, 1, 1] = True
    np.testing.assert_array_equal(batch.masks[0].voxels_zyx, expected)
    for m in batch.masks:
        assert m.provenance == left.provenance and m.source_key == ct.key and m.source_fingerprint == ct.fingerprint


def test_scan_order_is_first_occupied_kji_not_bounding_box_origin():
    ct = source()
    m = mask(ct, ORGANS[1], [(2, 3, 1), (2, 4, 6), (3, 3, 6), (4, 2, 6)])
    batch, rows = split(ct, (m,), (ORGANS[0],))
    assert batch.empty_organs == (ORGANS[0],)
    assert [(r['number'], r['voxel_count']) for r in rows] == [(1, 1), (2, 3)]


@pytest.mark.parametrize('organs,opt_in,valid', [
    (ORGANS, True, True), (ORGANS, False, False), (('liver', 'spleen'), True, False)])
def test_empty_worker_outputs_require_explicit_renal_opt_in(tmp_path, organs, opt_in, valid):
    ct = source()
    outputs(tmp_path, ct, organs)
    for name in organs:
        write_nrrd(tmp_path / (name + '.nrrd'), NrrdVolume(np.zeros(ct.hu_zyx.shape, np.uint8), ct.ijk_to_lps, {}),
                   limits=LIMITS)
    def read():
        return validate_results(tmp_path, ct, organs=organs, config_generation=7, device='cpu',
                                engine_version='2.18.0', **({'allow_empty': True} if opt_in else {}))
    if valid:
        batch = read()
        assert split(ct, batch.masks, batch.empty_organs) == (ValidatedResults((), ORGANS), [])
    else:
        with pytest.raises(SegmentationValidationError):
            read()


@pytest.mark.parametrize('reason', ['missing', 'duplicate', 'unknown', 'empty-duplicate', 'overlap', 'bounds',
                                    'key', 'fingerprint', 'singular', 'nonhomogeneous', 'shape'])
def test_rejects_invalid_batch_or_source(reason):
    ct = source()
    left = mask(ct, ORGANS[0], [(2, 1, 3), (4, 3, 5)])
    right = mask(ct, ORGANS[1], [(4, 3, 5) if reason == 'overlap' else (3, 2, 4)])
    masks, empty = (left, right), ()
    if reason == 'missing': masks = (left,)
    if reason == 'duplicate': masks = (left, left)
    if reason == 'unknown': masks = (replace(left, organ_code='kidney_left'), right)
    if reason == 'empty-duplicate': empty = (ORGANS[0],)
    if reason == 'bounds': masks = (replace(left, offset_zyx=(6, 0, 0)), right)
    if reason == 'key': ct = replace(ct, key=replace(ct.key, phase_id='3'))
    if reason == 'fingerprint': ct = replace(ct, fingerprint='other')
    if reason == 'singular': ct = replace(ct, ijk_to_lps=np.diag([0, 1, 1, 1]))
    if reason == 'nonhomogeneous': ct = replace(ct, ijk_to_lps=np.diag([1, 1, 1, 2]))
    if reason == 'shape': ct = replace(ct, hu_zyx=np.zeros((8, 9)))
    with pytest.raises(SegmentationValidationError):
        split(ct, masks, empty)


def test_global_component_limit():
    ct = source((1, 1, 260))
    left = mask(ct, ORGANS[0], [(0, 0, i * 2) for i in range(127)])
    right = mask(ct, ORGANS[1], [(0, 0, 255)])
    assert len(split(ct, (left, right))[1]) == 128
    right = mask(ct, ORGANS[1], [(0, 0, 255), (0, 0, 259)])
    with pytest.raises(SegmentationValidationError) as exc:
        split(ct, (left, right))
    assert exc.value.code == 'mask-count-limit'


def test_cancel_before_empty_success_and_during_split():
    ct = source()
    with pytest.raises(InterruptedError):
        split(ct, empty=ORGANS, cancelled=lambda: True)
    calls = iter([False, False, True])
    left = mask(ct, ORGANS[0], [(0, 0, 0), (7, 8, 9)])
    with pytest.raises(InterruptedError):
        split(ct, (left,), (ORGANS[1],), lambda: next(calls, True))


def test_label_budget_checked_before_allocation(monkeypatch):
    from app.services.local_ai import renal_cysts
    ct = source()
    m = mask(ct, ORGANS[1], [(0, 0, 0), (7, 8, 9)])
    monkeypatch.setattr(renal_cysts, 'MAX_MASK_BYTES', 4 * m.voxels_zyx.size - 1)
    monkeypatch.setattr('radforge_core.connected_components.label_components_3d', lambda *a, **kw: pytest.fail('allocated label grid'))
    with pytest.raises(SegmentationValidationError) as exc:
        split(ct, (m,), (ORGANS[0],))
    assert exc.value.code == 'mask-byte-limit'


def test_nested_lesion_storage_budget_precedes_record_construction(monkeypatch):
    from app.services.local_ai import renal_cysts
    ct = source((1, 60, 60))
    ys, xs = np.indices((60, 60))
    border_distance = np.minimum.reduce([xs, ys, 59-xs, 59-ys])
    rings = np.argwhere(border_distance % 2 == 0)
    m = mask(ct, ORGANS[0], [(0, y, x) for y, x in rings])
    monkeypatch.setattr(renal_cysts, 'MAX_MASK_BYTES', 4 * m.voxels_zyx.size)
    monkeypatch.setattr(renal_cysts, 'replace', lambda *a, **kw: pytest.fail('materialized over-budget side'))
    with pytest.raises(SegmentationValidationError) as exc:
        split(ct, (m,), (ORGANS[1],))
    assert exc.value.code == 'mask-byte-limit'


def test_reflected_oblique_grid_uses_ijk_centroid_and_unsigned_voxel_volume():
    affine = np.array([[-.6, -.8, 0, 11], [-.8, .6, 0, 12], [0, 0, 2, 13], [0, 0, 0, 1]])
    ct = replace(source(), ijk_to_lps=affine)
    m = mask(ct, ORGANS[1], [(1, 3, 5), (2, 4, 6)])
    _, (lesion,) = split(ct, (m,), (ORGANS[0],))
    np.testing.assert_allclose(lesion['center_lps_mm'], [4.9, 9.7, 16.])
    assert lesion['volume_ml'] == pytest.approx(.004)
