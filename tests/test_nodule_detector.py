import json
import os
from pathlib import Path
import subprocess
from threading import Event

import numpy as np
import pytest

from app.models.segmentation import SegmentationValidationError, SourceKey, SourceSnapshot
from app.services.local_ai import nodules
from app.services.segmentation.nrrd import NrrdVolume, write_nrrd
from tests.support.worker_slot import isolated_worker_slot


def snapshot(data, affine=None, padding=()):
    return SourceSnapshot(SourceKey('qa', 'ct', None, 'rev'), 'test-source', data,
                          np.eye(4) if affine is None else affine, '', (), (), padding)


def test_clip_in_ijk_before_projecting_all_eight_corners():
    c = np.sqrt(.5)
    affine = np.array([[c,-c,0,-41],[c,c,0,22],[0,0,-2,55],[0,0,0,1]])
    source = snapshot(np.zeros((7, 9, 15)), affine)
    candidate, = nodules.candidates([[-1,2,3,20,6,5,.81]], source)
    np.testing.assert_allclose(candidate['box_lps_mm'], [-41-6.5*c,22+1.5*c,45,-41+12.5*c,22+20.5*c,49])
    np.testing.assert_allclose(candidate['corners_lps_mm'][4], (affine @ [14.5,2,3,1])[:3])
    assert nodules.candidates([[15,2,3,20,6,5,.2]], source) == []


@pytest.mark.parametrize('predictions', [[[0,0,0,1,1,1,True]], [[0,0,0,1,1,1,'0.5']],
    [[0,0,0,1,1,1,float('nan')]], [[1,0,0,0,1,1,.5]], [[0,0,0,1,1,1,2]], [[]] * 301])
def test_reject_malformed_predictions(predictions):
    with pytest.raises(SegmentationValidationError):
        nodules.candidates(predictions, snapshot(np.zeros((2,2,2))))


def test_fill_padding_only_on_exchange_copy():
    source = snapshot([[[float('nan'), 4]], [[-3000, -500]]], padding=(None, (-3100,-2900)))
    clean = nodules.exchange_pixels(source)
    np.testing.assert_array_equal(clean, [[[-1024,4]],[[-1024,-500]]])
    assert np.isnan(source.hu_zyx[0,0,0]) and source.hu_zyx[1,0,0] == -3000
    for data in ([[[np.inf, 1]]], [[[np.nan]]]):
        with pytest.raises(SegmentationValidationError):
            nodules.exchange_pixels(snapshot(data))


@pytest.mark.parametrize('position', [None,[0,0,0],[45,22,43]])
def test_nodule_probe_requires_a_localized_phantom_detection(monkeypatch,position,isolated_worker_slot):
    def fake(source, **kw):
        assert source.hu_zyx[43,22,45] == 50 and source.hu_zyx[0,0,0] == -850
        assert kw['python']==Path('/staged/python') and kw['bundle']==Path('/staged/models')
        assert kw['timeout']<=180 and kw['slot'] is not None
        return dict(candidates=[] if position is None else [dict(center_lps_mm=position,score=.7)],
            device='cpu',model=nodules.nodule_worker.MODEL,bundle_version='0.6.10',
            monai_version='1.5.1',torch_version='2.15.0')
    monkeypatch.setattr(nodules,'detect',fake)
    def run(): return nodules.probe_runtime(python=Path('/staged/python'),bundle=Path('/staged/models'),cancel=Event(),admission=None)
    if position == [45,22,43]:
        assert run()['devices']==['cpu']
    else:
        with pytest.raises(SegmentationValidationError) as exc: run()
        assert exc.value.code=='nodule-self-test-failed'


@pytest.mark.skipif(not os.environ.get('DICOMVISION_NODULE_PYTHON'), reason='requires local MONAI interpreter')
def test_rejects_unrecognized_bundle_before_its_expressions_are_evaluated(tmp_path, monkeypatch):
    config = tmp_path/'configs/inference.json'
    config.parent.mkdir()
    config.write_text('{"preprocessing": "unrecognized"}')
    monkeypatch.setenv('DICOMVISION_NODULE_BUNDLE', str(tmp_path))
    with pytest.raises(SegmentationValidationError) as caught:
        nodules.detect(snapshot(np.zeros((4,4,4))),cancel=Event())
    assert caught.value.code == 'model_unavailable'


@pytest.mark.skipif(not os.environ.get('DICOMVISION_TEST_VOXPLANE_NODULE_BRIDGE'),
                    reason='requires local pinned MONAI environment, bundle and VoxPlane reference')
def test_oblique_sliding_window_matches_voxplane(tmp_path):
    k,j,i = np.ogrid[:103,:51,:60]
    center = np.array([21,29,79])
    spacing = np.array([.9,1.,1.4])
    radius2 = sum(((axis-pos)*step)**2 for axis,pos,step in zip((i,j,k),center,spacing))
    c,s = np.cos(.37),np.sin(.37)
    affine = np.eye(4)
    affine[:3,:3] = np.array([[c,-s,0],[s,c,0],[0,0,-1]]) * spacing
    affine[:3,3] = [-80,-100,18]
    source = snapshot(np.where(radius2 < 36,50,-850),affine)
    write_nrrd(tmp_path/'source.nrrd', NrrdVolume(source.hu_zyx,affine,{}), limits=nodules.LIMITS)
    (tmp_path/'request.json').write_text(json.dumps(dict(bundle=os.environ['DICOMVISION_NODULE_BUNDLE'],device='cpu')))
    subprocess.run([os.environ['DICOMVISION_NODULE_PYTHON'],'-I','-B',
                    os.environ['DICOMVISION_TEST_VOXPLANE_NODULE_BRIDGE'],'run',str(tmp_path)],check=True,timeout=180)
    baseline = json.loads((tmp_path/'result.json').read_text())
    report = nodules.detect(source, cancel=Event(), device='cpu')
    assert report['sliding_window'] and report['infer_patch_size_voxels'] == baseline['infer_patch_size_voxels']
    assert report['source_key']['data_revision'] == 'rev' and report['source_fingerprint'] == source.fingerprint
    assert len(report['candidates']) == len(baseline['candidates']) > 0
    best = report['candidates'][0]
    assert best['score'] > .2 and np.linalg.norm(best['center_lps_mm']-(affine @ [*center,1])[:3]) < 2.
    for actual,expected in zip(report['candidates'],baseline['candidates'],strict=True):
        for field in ('score','corners_lps_mm','box_lps_mm','center_lps_mm'):
            np.testing.assert_allclose(actual[field],expected[field],rtol=0,atol=1e-5)
