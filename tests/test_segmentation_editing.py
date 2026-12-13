"""Literal shared LPS fixtures and real protected command boundaries."""
from dataclasses import asdict, replace
import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.models.segmentation import SourceKey, SourceSnapshot, SegmentationValidationError
from app.services.segmentation.sampling import ConfirmedMaskPlane
from tests.support.worker_slot import isolated_worker_slot
from tests.test_segmentation_sampling import confirmed, volume_series, payload_for
from tests.test_segmentation_store import _mask


def api():
    return importlib.import_module('app.services.segmentation.editing')


CASES = json.loads((Path(__file__).parent / 'fixtures/segmentation_brush.json').read_text())['cases']


@pytest.mark.parametrize('operation', ['erase', 'paint'])
def test_tiny_stroke_on_mask_larger_than_candidate_budget(monkeypatch, operation):
    source = SourceSnapshot(SourceKey('large-brush', 'ct', None, 'r'), 'fp',
        np.zeros((6, 6, 6)), np.eye(4), '1.2', (), ())
    bits = np.ones((6, 6, 6), bool)
    bits[3, 3, 3] = operation == 'erase'
    mask = _mask(source, voxels_zyx=bits)
    matrix = np.eye(4)
    matrix[2, 3] = 3
    plane = ConfirmedMaskPlane('v', source.key, 'f', 1, 6, 6, matrix, 1.)
    monkeypatch.setattr(api(), 'MAX_EDIT_VOXELS', 128)
    result = api().brush_mask(source, mask, plane, [[3., 3., 3.]], .5, operation)
    expected = bits.copy()
    expected[3, 3, 3] = operation == 'paint'
    np.testing.assert_array_equal(result.voxels_zyx, expected)
    np.testing.assert_array_equal(mask.voxels_zyx, bits)
    assert result.offset_zyx == (0, 0, 0)
    assert result.provenance.manually_edited and not result.voxels_zyx.flags.writeable
    assert api().brush_mask(source, result, plane, [[3., 3., 3.]], .5, operation) is result


@pytest.mark.parametrize('axis', range(3))
@pytest.mark.parametrize('sign', [-1,1])
def test_half_layer_brush_paints_the_displayed_native_voxel_with_either_normal(axis, sign):
    from app.services.segmentation.sampling import sample_masks
    affine = np.array([[0.,-2.,0.,16.],[.5,0.,0.,-3.],[0.,0.,-3.,20.],[0.,0.,0.,1.]])
    source = SourceSnapshot(SourceKey('test','ct',None,'r'),'rev',np.zeros((4,4,4)),affine,'1',(),())
    other = [(axis+1)%3,(axis+2)%3]
    ijk = np.full(3,1.); ijk[axis] = 1.5
    origin = (affine @ [*ijk,1])[:3]
    matrix = np.eye(4)
    matrix[:3,0] = affine[:3,other[0]]; matrix[:3,1] = affine[:3,other[1]]*sign
    normal = np.cross(matrix[:3,0],matrix[:3,1])
    matrix[:3,2] = normal/np.linalg.norm(normal); matrix[:3,3] = origin
    plane = ConfirmedMaskPlane('v',source.key,'f',1,1,1,matrix,np.linalg.norm(affine[:3,axis]))
    mask = _mask(source, voxels_zyx=np.zeros((1,1,1),bool), manual_empty=True,
                 provenance=replace(_mask(source).provenance, manually_edited=True))
    painted = api().brush_mask(source,mask,plane,[origin],.1,'paint')
    expected = np.floor(ijk+.5).astype(int)[::-1]
    np.testing.assert_array_equal(painted.offset_zyx, expected)
    assert sample_masks(source,(painted,),plane).layers[0].data == bytes([1])
    assert api().brush_mask(source,painted,plane,[origin],.1,'erase').manual_empty


def test_swept_sphere_uses_physical_radius_across_slices_with_confirmed_centers():
    affine = np.array([[0.,-1.5,0.,12.],[.75,0.,0.,-8.],[0.,0.,-2.,20.],[0.,0.,0.,1.]])
    shape = (6,7,8)
    source = SourceSnapshot(SourceKey('sphere','ct',None,'r'),'rev',np.zeros(shape),affine,'1',(),())
    path = np.array([[4.5,-6.5,14.], [7.5,-4.25,14.]])
    plane_matrix = np.eye(4); plane_matrix[:3,3] = path[0]
    plane = ConfirmedMaskPlane('v',source.key,'f',1,5,5,plane_matrix,2.)
    blank = _mask(source, voxels_zyx=np.zeros((1,1,1),bool), manual_empty=True,
                  provenance=replace(_mask(source).provenance, manually_edited=True))
    actual = api().brush_mask(source,blank,plane,path,5.,'paint',brush_shape='sphere')
    voxels = {tuple(row) for row in np.argwhere(actual.voxels_zyx) + actual.offset_zyx}
    expected = set()
    for k,j,i in np.ndindex(shape):
        point = (affine @ [i,j,k,1.])[:3]
        segment = path[1] - path[0]
        position = np.clip(np.dot(point-path[0],segment) / np.dot(segment,segment),0,1)
        if np.linalg.norm(point-(path[0]+position*segment)) <= 2.5:
            expected.add((k,j,i))
    assert voxels == expected and {row[0] for row in voxels} == {2,3,4}
    flat = api().brush_mask(source,blank,plane,path,5.,'paint')
    assert flat.voxels_zyx.shape[0] == 1
    assert api().brush_mask(source,actual,plane,path,5.,'erase',brush_shape='sphere').manual_empty
    with pytest.raises(SegmentationValidationError, match='confirmed plane'):
        api().brush_mask(source,blank,plane,path+[0,0,.1],5.,'paint',brush_shape='sphere')


def test_brush_output_limit_checked_before_allocating_union(monkeypatch):
    import app.models.segmentation as models
    source = SourceSnapshot(SourceKey('large-brush', 'ct', None, 'r'), 'fp',
        np.zeros((6, 6, 6)), np.eye(4), '1.2', (), ())
    mask = _mask(source, voxels_zyx=np.ones((1, 1, 1), bool))
    matrix = np.eye(4)
    matrix[2, 3] = 5
    plane = ConfirmedMaskPlane('v', source.key, 'f', 1, 6, 6, matrix, 1.)
    monkeypatch.setattr(models, 'MAX_MASK_BYTES', 128)
    original = np.zeros
    def bounded_zeros(shape, *args, **kwargs):
        assert np.prod(shape) <= 128, 'Oversized result allocated before rejection'
        return original(shape, *args, **kwargs)
    monkeypatch.setattr(np, 'zeros', bounded_zeros)
    with pytest.raises(SegmentationValidationError) as caught:
        api().brush_mask(source, mask, plane, [[5., 5., 5.]], .5, 'paint')
    assert caught.value.code == 'mask-byte-limit'
    assert mask.voxels_zyx.item()


@pytest.mark.parametrize('case', CASES, ids=lambda c: c['name'])
@pytest.mark.parametrize('normal_sign', [-1, 1])
def test_oblique_swept_disk_edits_voxel_centers(case, normal_sign):
    source = SourceSnapshot(SourceKey('brush', 'ct', None, 'r'), 'fp',
        np.zeros(case['shape_kji']), np.array(case['ijk_to_lps']), '1.2', (), ())
    normal = normal_sign * np.array(case['normal_lps'])
    u = np.cross(normal, [0, 1, 0]); u /= np.linalg.norm(u)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((u, np.cross(normal, u), normal))
    matrix[:3, 3] = case['plane_origin_lps']
    plane = ConfirmedMaskPlane('v', source.key, 'f', 1, 10, 10, matrix, case['thickness_mm'])
    mask = _mask(source, voxels_zyx=np.zeros((1, 1, 1), bool), manual_empty=True,
                 provenance=replace(_mask(source).provenance, manually_edited=True))
    result = api().brush_mask(source, mask, plane, case['points_lps'], case['diameter_mm'], 'paint')
    actual = np.argwhere(result.voxels_zyx) + result.offset_zyx
    assert actual.tolist() == case['expected_selected_kji']
    assert result.provenance.manually_edited
    assert api().brush_mask(source, result, plane, case['points_lps'], case['diameter_mm'], 'paint') is result
    empty = api().brush_mask(source, result, plane, case['points_lps'], case['diameter_mm'], 'erase')
    assert empty.id == result.id and empty.manual_empty
    assert empty.voxels_zyx.shape == (1, 1, 1) and not empty.voxels_zyx.any()
    assert api().brush_mask(source, result, plane, [], case['diameter_mm'], 'paint') is result
    outside = np.array(case['points_lps']) + u * 10000
    assert api().brush_mask(source, result, plane, outside, case['diameter_mm'], 'erase') is result
    with pytest.raises(SegmentationValidationError, match='plane'):
        api().brush_mask(source, result, plane, np.array(case['points_lps']) + normal * .01,
                         case['diameter_mm'], 'paint')


def command(confirmed, **updates):
    mod, _, source, _, frame, _, _ = confirmed
    matrix = np.asarray(frame.header.geometry.pixel_to_patient)
    point = (matrix @ [2, 2, 0, 1])[:3].tolist()
    payload = {**payload_for(confirmed), 'source_key': asdict(source.key), 'mask_id': 'liver',
        'expected_mask_revision': mod.mask_sampling.store.list(source.key).masks[0].revision,
        'idempotency_key': 'stroke', 'operation': 'paint', 'diameter_mm': 3., 'points_lps': [point]}
    payload.update(updates)
    return payload


def send(confirmed, payload, route='stroke', extra_headers=None):
    _, view, _, _, _, _, app = confirmed
    return TestClient(app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1)).post(
        '/api/v1/segmentation/' + route, json=payload, headers={
            'Origin': 'http://localhost:5173', 'X-DicomVision-AI-Capability': 'ab' * 32,
            'X-DicomVision-Workspace-Id': view.workspace_id, **(extra_headers or {})})


def test_stroke_atomic_idempotent_and_other_organ_untouched(confirmed):
    mod, _, source, _, _, _, _ = confirmed
    store = mod.mask_sampling.store
    store.publish(source, (_mask(source, 'other'),), expected_collection_revision=store.list(source.key).revision,
                  idempotency_key='other')
    other = store.list(source.key).masks[1]
    payload = command(confirmed)
    before = store.list(source.key)
    response = send(confirmed, payload)
    assert response.status_code == 200, response.text
    after = store.list(source.key)
    assert after.revision > before.revision and after.masks[1] is other
    assert after.masks[0].revision > before.masks[0].revision
    assert send(confirmed, payload).json() == response.json()
    assert store.list(source.key) is after
    assert response.headers['cache-control'] == 'no-store'
    assert 'voxels' not in response.text
    assert send(confirmed, {**payload, 'diameter_mm': 4.}).status_code == 409


@pytest.mark.parametrize('field,value', [('confirmation_id', 'bad'), ('frame_id', 'bad'),
    ('expected_geometry_revision', 999), ('expected_source_revision', 'bad'),
    ('expected_collection_revision', 999), ('expected_mask_revision', 999), ('mask_id', 'bad')])
def test_stale_command_changes_nothing(confirmed, field, value):
    store, source = confirmed[0].mask_sampling.store, confirmed[2]
    before = store.list(source.key)
    response = send(confirmed, command(confirmed, **{field: value}))
    assert response.status_code == 409, response.text
    assert store.list(source.key) is before


@pytest.mark.parametrize('event', ['plane', 'source', 'release', 'mask', 'revoke', 'config'])
def test_final_publication_rechecks_original_authority(confirmed, monkeypatch, event):
    mod, view, source, _, _, access, app = confirmed
    editing = api()
    original = editing.brush_mask
    store = mod.mask_sampling.store
    before = store.list(source.key)
    def race(*args, **kwargs):
        result = original(*args, **kwargs)
        if event == 'plane':
            view.view_group.mpr_sampling_revision += 1
        elif event == 'source':
            from app.services.series_registry import series_registry
            series_registry.clear(workspace_id=view.workspace_id)
        elif event == 'release':
            store.release(view.workspace_id)
        elif event == 'mask':
            store.publish(source, (_mask(source, 'other'),), expected_collection_revision=before.revision,
                          idempotency_key='race')
        elif event == 'config':
            access._state.config = replace(access._config)
        else:
            from app.api.local_ai_access import revoke_local_ai
            revoke_local_ai(app)
        return result
    monkeypatch.setattr(editing, 'brush_mask', race)
    response = send(confirmed, command(confirmed))
    assert response.status_code in (403, 409), response.text
    if event not in ('release', 'mask'):
        assert store.list(source.key) is before
    elif event == 'release':
        assert not store.list(source.key).masks
    else:
        assert store.list(source.key).masks[0] is before.masks[0]


def test_forbidden_geometry_and_workspace_and_point_depth(confirmed):
    payload = command(confirmed)
    assert send(confirmed, {**payload, 'pixel_to_lps': np.eye(4).tolist()}).status_code == 422
    assert send(confirmed, payload, extra_headers={'X-DicomVision-AI-Capability': 'bad'}).status_code == 403
    payload['source_key']['phase_id'] = 'other'
    assert send(confirmed, payload).status_code == 409
    payload = command(confirmed)
    payload['points_lps'][0][2] += .01
    assert send(confirmed, payload).status_code == 409


def metadata_command(confirmed, key='metadata', **updates):
    payload = command(confirmed, idempotency_key=key)
    for field in ('operation', 'diameter_mm', 'points_lps'):
        payload.pop(field)
    payload.update(updates)
    return payload


def history_command(confirmed, key):
    payload = metadata_command(confirmed, key)
    payload.pop('mask_id')
    payload.pop('expected_mask_revision')
    return payload


def test_style_delete_history_routes_and_stale_stroke_aba(confirmed):
    mod, _, source, _, _, _, _ = confirmed
    store = mod.mask_sampling.store
    old_stroke = command(confirmed)
    original = store.list(source.key).masks[0]
    response = send(confirmed, metadata_command(confirmed, label='Renamed', visible=False, color='#abcd12'), 'style')
    assert response.status_code == 200, response.text
    assert store.list(source.key).masks[0].label == 'Renamed'
    assert send(confirmed, metadata_command(confirmed, 'delete'), 'delete').status_code == 200
    empty_collection_revision = store.list(source.key).revision
    payload = {**payload_for(confirmed), 'source_key': asdict(source.key), 'idempotency_key': 'undo-delete'}
    response = send(confirmed, payload, 'undo')
    assert response.status_code == 200, response.text
    restored = store.list(source.key).masks[0]
    assert restored.id == original.id and restored.revision > empty_collection_revision
    old_stroke['expected_collection_revision'] = store.list(source.key).revision
    assert send(confirmed, old_stroke).status_code == 409
    assert send(confirmed, history_command(confirmed, 'undo-style'), 'undo').status_code == 200
    assert store.list(source.key).masks[0].label == original.label
    response = send(confirmed, history_command(confirmed, 'redo-style'), 'redo')
    assert response.status_code == 200, response.text
    assert store.list(source.key).masks[0].label == 'Renamed'


@pytest.mark.parametrize('route', ['style', 'delete', 'undo', 'redo', 'statistics', 'radiomics'])
def test_all_new_routes_require_original_access_and_explicit_source(confirmed, route):
    payload = history_command(confirmed, 'guard') if route in ('undo', 'redo') else metadata_command(confirmed)
    assert send(confirmed, payload, route, {'Forwarded': 'for=127.0.0.1'}).status_code == 403
    payload['source_key']['workspace_id'] = 'other'
    assert send(confirmed, payload, route).status_code == 409


@pytest.mark.skipif(not os.environ.get('DICOMVISION_RADIOMICS_PYTHON'), reason='Local PyRadiomics not configured')
def test_radiomics_protected_ct_report(confirmed):
    _, _, source, full, *_ = confirmed
    result = send(confirmed, metadata_command(confirmed), 'radiomics')
    assert result.status_code == 200, result.text
    report = result.json()
    assert result.headers['cache-control'] == 'no-store'
    assert report['source_key'] == asdict(source.key)
    assert report['source_fingerprint'] == source.fingerprint
    assert report['voxel_count'] == int(full.sum())
    features = {row['name']: row['value'] for row in report['features']}
    assert len(features) == 14
    assert features['Mean'] == pytest.approx(np.mean(source.hu_zyx[full], dtype=np.float64))


def test_radiomics_rechecks_mask_after_worker_returns(confirmed, monkeypatch, isolated_worker_slot):
    from app.services.segmentation import radiomics
    def change_during_run(*args, **kwargs):
        assert send(confirmed, metadata_command(confirmed, label='changed'), 'style').status_code == 200
        return {}
    monkeypatch.setattr(radiomics, 'calculate_reserved', change_during_run)
    result = send(confirmed, metadata_command(confirmed), 'radiomics')
    assert result.status_code == 409
    assert result.json()['detail'] == 'collection-revision-conflict'


def test_noop_preserves_geometry_history_and_redo(confirmed):
    store, source = confirmed[0].mask_sampling.store, confirmed[2]
    assert send(confirmed, metadata_command(confirmed, label='Change'), 'style').status_code == 200
    assert send(confirmed, history_command(confirmed, 'u'), 'undo').status_code == 200
    before = store.list(source.key)
    history = store.history_info(source.key.workspace_id)
    response = send(confirmed, command(confirmed, points_lps=[]))
    assert response.status_code == 200 and response.json()['mask_ids'] == []
    assert store.list(source.key) is before
    assert send(confirmed, metadata_command(confirmed, 'noop'), 'style').status_code == 200
    now = store.history_info(source.key.workspace_id)
    assert (now['undo_count'], now['redo_count']) == (history['undo_count'], history['redo_count'])


def test_candidate_edit_starts_empty_and_reopens_painted_mask_without_a_new_revision(confirmed):
    from app.services.segmentation.nodule_masks import candidate_ref
    mod, _, source, _, _, _, _ = confirmed
    store = mod.mask_sampling.store
    ref = candidate_ref(source, [0., 0., 0., 3., 3., 3.])
    payload = dict(history_command(confirmed, 'open'), edit_ref=ref, label='Lesion 1')
    post = lambda data: send(confirmed, data, 'nodules/mask')
    assert send(confirmed,payload,'nodules/mask',{'Forwarded':'for=127.0.0.1'}).status_code == 403
    foreign = replace(source, key=replace(source.key, phase_id='other'))
    assert post(dict(payload,edit_ref=candidate_ref(foreign,[0.,0.,0.,3.,3.,3.]))).status_code == 409
    assert post(dict(payload,frame_id='other')).status_code == 409
    reply = post(payload)
    assert reply.status_code == 200, reply.text
    receipt = reply.json()
    assert post(payload).json() == receipt
    mask = store.list(source.key).masks[-1]
    assert mask.id == receipt['mask_id'] and mask.manual_empty and not mask.voxels_zyx.any()
    assert mask.provenance.manually_edited and mask.label == 'Lesion 1'
    stroke = command(confirmed,mask_id=mask.id,expected_mask_revision=mask.revision,
                     expected_collection_revision=receipt['collection_revision'])
    assert send(confirmed, stroke).status_code == 200
    collection = store.list(source.key)
    assert collection.masks[-1].voxels_zyx.any()
    n = store.history_info(source.key.workspace_id)['undo_count']
    reopen = dict(payload,idempotency_key='reopen',expected_collection_revision=collection.revision,label='Renamed by caller')
    assert post(reopen).json() == dict(receipt,collection_revision=collection.revision)
    assert store.list(source.key) is collection and collection.masks[-1].label == 'Lesion 1'
    assert store.history_info(source.key.workspace_id)['undo_count'] == n
    hide = metadata_command(confirmed, 'hide', mask_id=mask.id,
        expected_collection_revision=collection.revision, expected_mask_revision=collection.masks[-1].revision,
        visible=False)
    assert send(confirmed, hide, 'style').status_code == 200
    hidden = store.list(source.key)
    assert not hidden.masks[-1].visible
    reopen.update(expected_collection_revision=hidden.revision,idempotency_key='reopen-hidden')
    shown = post(reopen)
    assert shown.status_code == 200 and shown.json()['mask_id'] == mask.id
    visible = store.list(source.key).masks[-1]
    assert visible.visible and visible.label == mask.label
    np.testing.assert_array_equal(visible.voxels_zyx, hidden.masks[-1].voxels_zyx)
    reopen['expected_collection_revision'] = shown.json()['collection_revision']
    assert post(dict(reopen,idempotency_key='second',edit_ref=candidate_ref(source,[0.,0.,0.,4.,3.,3.]))).json()['mask_id'] != mask.id


def test_nodule_detection_is_frame_bound_and_cannot_select_an_executable(confirmed, monkeypatch, isolated_worker_slot):
    from app.services.local_ai import nodules
    payload = {k:v for k,v in history_command(confirmed,'test').items()
               if k in ('view_id','confirmation_id','frame_id','source_key','expected_source_revision','expected_geometry_revision')}
    assert send(confirmed, payload, 'nodules', {'Forwarded':'for=127.0.0.1'}).status_code == 403
    assert send(confirmed, dict(payload,python='/tmp/other'), 'nodules').status_code == 422
    monkeypatch.delenv('DICOMVISION_NODULE_PYTHON', raising=False)
    assert send(confirmed, payload, 'nodules').json()['detail'] == 'nodule-runtime-unavailable'
    stale = dict(payload, expected_source_revision='stale')
    assert send(confirmed, stale, 'nodules').json()['detail'] == 'source-not-current'
    def switch_view(*args, **kwargs):
        confirmed[1].series_id = 'another-ct'
        return {}
    monkeypatch.setattr(nodules,'detect',switch_view)
    assert send(confirmed, payload, 'nodules').status_code == 409


@pytest.mark.parametrize('change', [dict(diameter_mm=0.), dict(diameter_mm=201.),
    dict(points_lps=[[0., 0.]]), dict(points_lps=[[0., 0., 0.]] * 2049),
    dict(operation='select'), dict(brush_shape='cube')])
def test_stroke_shape_limits_before_publication(confirmed, change):
    before = confirmed[0].mask_sampling.store.list(confirmed[2].key)
    assert send(confirmed, command(confirmed, **change)).status_code == 422
    assert confirmed[0].mask_sampling.store.list(confirmed[2].key) is before


def test_thin_plane_allocation_and_path_limits(monkeypatch):
    from tests.test_segmentation_store import _source
    source = replace(_source(), ijk_to_lps=np.diag([2., 3., .2, 1.]))
    mask = _mask(source)
    matrix = np.eye(4); matrix[2, 3] = .2
    plane = ConfirmedMaskPlane('v', source.key, 'f', 1, 6, 5, matrix, .2)
    result = api().brush_mask(source, mask, plane, [[4., 6., .2]], .1, 'paint')
    assert (np.argwhere(result.voxels_zyx) + result.offset_zyx).tolist() == [
        [0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 0], [0, 1, 1], [0, 1, 2], [1, 2, 2]]
    with pytest.raises(SegmentationValidationError, match='length'):
        api().brush_mask(source, mask, plane, [[0., 0., .2], [10001., 0., .2]], 1., 'paint')
    monkeypatch.setattr(api(), 'MAX_EDIT_VOXELS', 1)
    with pytest.raises(SegmentationValidationError, match='allocation'):
        api().brush_mask(source, mask, plane, [[4., 6., .2]], 20., 'paint')


def test_replay_after_plane_change_rejected(confirmed):
    payload = command(confirmed)
    assert send(confirmed, payload).status_code == 200
    confirmed[1].view_group.mpr_sampling_revision += 1
    assert send(confirmed, payload).status_code == 409


def test_exact_style_metadata_receipt_survives_later_voxel_edit(confirmed):
    store, source = confirmed[0].mask_sampling.store, confirmed[2]
    payload = metadata_command(confirmed, label='Exact acknowledged style', visible=False)
    before = store.list(source.key).masks[0]
    response = send(confirmed, payload, 'style')
    assert response.status_code == 200, response.text
    receipt = response.json()
    mask = store.list(source.key).masks[0]
    assert receipt['masks'][0]['revision'] == mask.revision
    assert receipt['mask_epoch'] == store.workspace_revision(source.key.workspace_id)
    assert receipt['masks'][0]['provenance']['manually_edited'] == before.provenance.manually_edited
    assert send(confirmed, command(confirmed, idempotency_key='later-voxel-edit')).status_code == 200
    assert store.list(source.key).masks[0].revision > receipt['masks'][0]['revision']
    assert send(confirmed, payload, 'style').json() == receipt


@pytest.mark.parametrize('event', ['none', 'source', 'revoke'])
def test_async_stats_route_revalidates_source_and_issuing_access(confirmed, monkeypatch, event):
    from threading import Event
    from tests.test_segmentation_statistics import wait_until
    from app.services.segmentation import statistics
    service = statistics.StatisticsService(confirmed[0].mask_sampling.store, workers=1)
    monkeypatch.setattr(statistics, 'mask_statistics', service)
    entered, resume = Event(), Event()
    compute = statistics.compute_stats
    import weakref
    import gc
    references = []
    original_target = api()._target
    def fresh_target(*args):
        frame, source = original_target(*args)
        source = replace(source)
        references.append(weakref.ref(source))
        return frame, source
    monkeypatch.setattr(api(), '_target', fresh_target)
    def paused(*args):
        entered.set()
        assert resume.wait(5)
        return compute(*args)
    monkeypatch.setattr(statistics, 'compute_stats', paused)
    source = confirmed[2]
    try:
        response = send(confirmed, metadata_command(confirmed), 'statistics')
        assert response.status_code == 200, response.text
        assert response.json()['busy'] and response.json()['stats'] is None
        assert entered.wait(5)
        gc.collect()
        assert references[0]() is None, 'Statistics publication callback retained the full CT snapshot'
        if event == 'source':
            from app.services.series_registry import series_registry
            series_registry.clear(workspace_id=source.key.workspace_id)
        elif event == 'revoke':
            from app.api.local_ai_access import revoke_local_ai
            revoke_local_ai(confirmed[6])
        resume.set()
        wait_until(lambda: service.resource_info()['active'] == 0)
        status = service.get(source.key, 'liver')
        if event == 'none':
            assert status.stats and status.stats.voxel_count == int(confirmed[3].sum())
            result = send(confirmed, metadata_command(confirmed), 'statistics')
            assert not result.json()['busy'] and result.json()['stats']['mask_revision'] == status.stats.mask_revision
        else:
            assert status.stats is None and status.error
    finally:
        resume.set()
        service.close()

