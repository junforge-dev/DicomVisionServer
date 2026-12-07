import csv
import os
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from app.models.segmentation import SegmentationValidationError
from app.services.segmentation import radiomics
from app.services.segmentation.nrrd import ExchangeLimits, read_nrrd
from tests.test_segmentation_store import _mask, _source


def test_runtime_self_test_does_not_mark_incorrect_texture_engine_ready(monkeypatch):
    values = dict(VoxelVolume=50.4, Mean=-12.5, Variance=156.25, Entropy=1., Contrast=0.)
    monkeypatch.setattr(radiomics, 'calculate', lambda *args, **kwargs: {
        'features': [dict(name=k, value=v) for k, v in values.items()]})
    with pytest.raises(SegmentationValidationError, match='radiomics-self-test-failed'):
        radiomics.probe_runtime(cancel=Event(), admission=None)


def test_padded_crop_preserves_native_lps_and_zyx_order(tmp_path):
    affine = np.array([[0, -2., 0, 11], [.75, 0, 0, -7], [0, 0, 3, 22], [0, 0, 0, 1]])
    source = replace(_source(), hu_zyx=np.arange(120).reshape(4, 5, 6), ijk_to_lps=affine)
    mask = _mask(source, offset_zyx=(1, 2, 3), voxels_zyx=np.ones((2, 2, 3), bool))
    provenance = radiomics.prepare(tmp_path, source, mask)
    image, label = [read_nrrd(tmp_path / name, limits=radiomics.LIMITS) for name in ('source.nrrd', 'mask.nrrd')]
    np.testing.assert_array_equal(image.data[1:-1, 1:-1, 1:-1], source.hu_zyx[1:3, 2:4, 3:6])
    np.testing.assert_array_equal(image.ijk_to_lps @ [1, 1, 1, 1], affine @ [3, 2, 1, 1])
    np.testing.assert_array_equal(image.ijk_to_lps, label.ijk_to_lps)
    assert label.data.sum() == provenance['voxel_count'] == 12
    assert not image.data[label.data == 0].any()


@pytest.mark.parametrize('issue', ['source', 'flat', 'padding', 'nonfinite', 'bins', 'shear', 'bounds'])
def test_unsuitable_input_is_rejected(tmp_path, issue):
    source = _source()
    mask = _mask(source, voxels_zyx=np.ones((2, 2, 3), bool))
    if issue == 'source':
        mask = replace(mask, source_fingerprint='obsolete')
    elif issue == 'flat':
        mask = _mask(source)
    elif issue == 'padding':
        source = replace(source, padding_hu_ranges=(None, (0., 1.), None, None))
    elif issue == 'bounds':
        mask = replace(mask, offset_zyx=(3, 0, 0))
    elif issue == 'shear':
        matrix = np.eye(4); matrix[0, 1] = .2
        source = replace(source, ijk_to_lps=matrix)
    else:
        pixels = np.array(source.hu_zyx); pixels[1, 1, 1] = np.nan if issue == 'nonfinite' else 12_800
        source = replace(source, hu_zyx=pixels)
    with pytest.raises(SegmentationValidationError):
        radiomics.prepare(tmp_path, source, mask)


@pytest.mark.parametrize('case', ['lung1', 'lung2'])
def test_upstream_lung_features(case):
    folder = os.environ.get('DICOMVISION_RADIOMICS_REFERENCE_DATA')
    if not folder or not os.environ.get('DICOMVISION_RADIOMICS_PYTHON'):
        pytest.skip('Requires local PyRadiomics interpreter and upstream reference fixtures')
    folder = Path(folder)
    limits = ExchangeLimits(128**3 * 32, 256 << 20, 65536)
    image, label = [read_nrrd(folder / f'{case}_{suffix}.nrrd', limits=limits) for suffix in ('image', 'label')]
    np.testing.assert_allclose(image.ijk_to_lps, label.ijk_to_lps)
    source = replace(_source(), hu_zyx=image.data, ijk_to_lps=image.ijk_to_lps)
    mask = _mask(source, voxels_zyx=label.data == 1)
    report = radiomics.calculate(source, mask, cancel=Event())
    assert len(report['features']) == 14
    for group in ('shape', 'firstorder', 'glcm'):
        with (folder / 'baseline' / f'baseline_{group}.csv').open() as stream:
            expected = {r['featureName']: r[case] for r in csv.DictReader(stream)}
        for row in report['features']:
            if row['group'] == group:
                key = f"original_{group}_{row['name']}"
                assert row['value'] == pytest.approx(float(expected[key]), rel=1e-6), key
