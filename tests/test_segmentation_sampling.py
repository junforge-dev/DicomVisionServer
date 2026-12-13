"""Independent original-LPS oracle and confirmed base-frame boundary tests."""
from dataclasses import replace
import importlib

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.models.segmentation import SourceKey, SourceSnapshot, SegmentationValidationError
from app.schemas.slice import SliceRequest
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from app.services.slice_service import request_slice
from tests.test_numeric_slice import volume_series, create_view
from tests.test_segmentation_store import _mask


def api():
    return importlib.import_module('app.services.segmentation.sampling')


def oracle(source, full, matrix, width, height):
    result = np.zeros((height, width), np.uint8)
    for y in range(height):
        for x in range(width):
            lps = matrix @ [x, y, 0, 1]
            ijk = np.linalg.solve(source.ijk_to_lps, lps)[:3]
            # Nearest centers, half ties towards the positive source index.
            index = np.floor(ijk + .5).astype(int)[::-1]
            if all(0 <= n < size for n, size in zip(index, full.shape)):
                result[y, x] = full[tuple(index)]
    return result


@pytest.mark.parametrize('axes', ['axial', 'coronal', 'sagittal', 'oblique', 'rotated'])
def test_independent_original_lps_nearest_neighbor(axes):
    mod = api()
    affine = np.array([[0, -2, 0, 18], [.7, 0, 0, -9], [0, 0, -3, 42], [0, 0, 0, 1.]])
    source = SourceSnapshot(SourceKey('sampling', 'ct', None, 'r1'), 'fp',
                            np.zeros((5, 7, 9)), affine, '1.2.3', (), ())
    k, j, i = np.indices(source.hu_zyx.shape)
    full = ((i * 3 + j * 5 + k * 7) % 11 < 4)
    matrix = np.eye(4)
    if axes == 'axial':
        matrix[:3, :2] = affine[:3, :2]
    elif axes == 'coronal':
        matrix[:3, :2] = affine[:3, [0, 2]]
    elif axes == 'sagittal':
        matrix[:3, :2] = affine[:3, [1, 2]]
    else:
        angle = .39 if axes == 'oblique' else -.73
        matrix[:3, 0] = [np.cos(angle), np.sin(angle), .2]
        matrix[:3, 1] = [-np.sin(angle), np.cos(angle), .7]
    normal = np.cross(matrix[:3, 0], matrix[:3, 1])
    matrix[:3, 2] = normal / np.linalg.norm(normal)
    matrix[:3, 3] = (affine @ [1.2, 1.1, 1.3, 1])[:3]
    plane = mod.ConfirmedMaskPlane('view', source.key, 'frame', 3, 12, 10, matrix,
                                    mod.sampling_thickness(source, matrix), sample_id='sample')
    result = mod.sample_masks(source, (_mask(source, voxels_zyx=full),), plane)
    np.testing.assert_array_equal(np.frombuffer(result.layers[0].data, np.uint8).reshape(10, 12),
                                  oracle(source, full, matrix, 12, 10))
    assert result.source_key == source.key and result.frame_id == 'frame'
    assert result.geometry_revision == 3 and result.layers[0].mask_revision == 1
    expected = 1 / np.linalg.norm(np.linalg.solve(affine[:3, :3], matrix[:3, 2]))
    assert result.thickness_mm == pytest.approx(expected)
    with pytest.raises(SegmentationValidationError):
        mod.sample_masks(source, (_mask(source),), replace(plane, source_key=replace(source.key, phase_id='other')))
    with pytest.raises(SegmentationValidationError):
        mod.sampling_thickness(source, np.zeros((4, 4)))


@pytest.fixture
def confirmed(volume_series):
    from app.main import fastapi_app
    from app.api.local_ai_access import start_local_ai, revoke_local_ai, LocalAiAccess
    from app.core.config import Settings
    from app.services.segmentation.source import capture_source
    mod = api()
    mod.mask_sampling.clear()
    series_id, _ = volume_series
    view = create_view(series_id, 'AX')
    state = start_local_ai(fastapi_app, Settings(LOCAL_AI_CAPABILITY='ab' * 32,
                                               LOCAL_AI_ALLOWED_ORIGINS=['http://localhost:5173']))
    access = LocalAiAccess(view.workspace_id, state, state.config, state._revision)
    source = capture_source(series_registry.get(series_id), phase_id=None)
    full = np.indices(source.hu_zyx.shape).sum(axis=0) % 3 == 0
    store = mod.mask_sampling.store
    store.publish(source, (_mask(source, voxels_zyx=full),),
                  expected_collection_revision=store.list(source.key).revision, idempotency_key=view.view_id)
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    yield mod, view, source, full, frame, access, fastapi_app
    mod.mask_sampling.clear()
    store.release(view.workspace_id)
    revoke_local_ai(fastapi_app)


def payload_for(confirmed, frame=None):
    mod, view, source, _, original, _, _ = confirmed
    ref = (frame or original).header.metadata['maskPlane']
    return dict(view_id=view.view_id, confirmation_id=ref['confirmationId'], frame_id=ref['frameId'],
                expected_geometry_revision=ref['geometryRevision'], expected_source_revision=source.key.data_revision,
                expected_collection_revision=mod.mask_sampling.store.list(source.key).revision)


def request(confirmed, payload=None, headers=None):
    _, view, _, _, _, _, app = confirmed
    client = TestClient(app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    return client.post('/api/v1/segmentation/slice', json=payload or payload_for(confirmed), headers=headers or {
        'Origin': 'http://localhost:5173', 'X-DicomVision-AI-Capability': 'ab' * 32,
        'X-DicomVision-Workspace-Id': view.workspace_id})


def test_numeric_confirmed_pairing_and_cache(confirmed, monkeypatch):
    import base64
    mod, view, source, full, frame, _, _ = confirmed
    ref = frame.header.metadata['maskPlane']
    assert ref['dataVersion'] == frame.header.data_version
    assert ref['frameId'] == frame.header.frame_id
    first = request(confirmed)
    assert first.status_code == 200, first.text
    body = first.json()
    data = np.frombuffer(base64.b64decode(body['layers'][0]['data_base64']), np.uint8)
    np.testing.assert_array_equal(data.reshape(body['height'], body['width']),
        oracle(source, full, np.asarray(frame.header.geometry.pixel_to_patient), body['width'], body['height']))
    monkeypatch.setattr(mod, 'sample_masks', lambda *_a, **_k: pytest.fail('unchanged masks resampled'))
    monkeypatch.setattr('app.services.slice_service.reslice_plane', lambda *_a, **_k: pytest.fail('base resampled'))
    assert request(confirmed).status_code == 200
    assert first.headers['cache-control'] == 'no-store'


@pytest.mark.parametrize('field,value', [('frame_id', 'invented'), ('confirmation_id', 'invented'),
    ('expected_geometry_revision', 999), ('expected_source_revision', 'invented'),
    ('expected_collection_revision', 999)])
def test_stale_requests_publish_nothing(confirmed, field, value):
    mod = confirmed[0]
    payload = {**payload_for(confirmed), field: value}
    before = mod.mask_sampling.cache_info()
    assert request(confirmed, payload).status_code == 409
    assert mod.mask_sampling.cache_info() == before


@pytest.mark.parametrize('event', ['geometry', 'release', 'source', 'collection', 'revoke', 'config'])
def test_final_checks_after_sampling(confirmed, monkeypatch, event):
    from app.api.local_ai_access import revoke_local_ai
    mod, view, source, _, _, access, app = confirmed
    original = mod.sample_masks
    def race(*args, **kwargs):
        result = original(*args, **kwargs)
        if event == 'geometry':
            view.view_group.mpr_sampling_revision += 1
        elif event == 'release':
            from app.services.workspace_activity import workspace_activity_service
            workspace_activity_service.release(view.workspace_id)
        elif event == 'source':
            series_registry.clear(workspace_id=view.workspace_id)
        elif event == 'collection':
            mod.mask_sampling.store.publish(source, (_mask(source, 'extra'),),
                expected_collection_revision=mod.mask_sampling.store.list(source.key).revision, idempotency_key='extra')
        elif event == 'config':
            access._state.config = replace(access._config)
        else:
            revoke_local_ai(app)
        return result
    monkeypatch.setattr(mod, 'sample_masks', race)
    response = request(confirmed)
    assert response.status_code in (403, 409), response.text
    assert mod.mask_sampling.cache_info()['layer_bytes'] == 0


def test_legacy_display_changes_keep_sample_identity(confirmed):
    mod, view, _, _, numeric, _, _ = confirmed
    first = viewer_service.render_view_snapshot(viewer_service.snapshot_view_by_id_for_render(view.view_id))
    a = first.meta.model_dump(by_alias=True)['maskPlane']
    assert a['sampleId'] == numeric.header.metadata['maskPlane']['sampleId']
    view.window_center += 17
    view.offset_x += 9
    view.zoom *= 1.2
    second = viewer_service.render_view_snapshot(viewer_service.snapshot_view_by_id_for_render(view.view_id))
    b = second.meta.model_dump(by_alias=True)['maskPlane']
    assert a['sampleId'] == b['sampleId']
    assert a['frameId'] != b['frameId'] and a['confirmationId'] != b['confirmationId']
    payload = {**payload_for(confirmed), 'confirmation_id': b['confirmationId'], 'frame_id': b['frameId']}
    assert request(confirmed, payload).status_code == 200
    view.mpr_mip.enabled = True
    projected = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    assert projected.header.metadata.get('maskPlane') is None
    assert projected.header.metadata['maskPlaneUnavailable'] == 'projection-unsupported'
    assert request(confirmed, payload).status_code == 409


def test_routes_protected_and_client_geometry_forbidden(confirmed):
    assert request(confirmed, headers={'Origin': 'http://localhost:5173'}).status_code == 403
    assert request(confirmed, {**payload_for(confirmed), 'pixel_to_lps': np.eye(4).tolist()}).status_code == 422
    assert request(confirmed, headers={'Origin': 'http://localhost:5173',
        'X-DicomVision-AI-Capability': 'ab' * 32, 'X-DicomVision-Workspace-Id': 'foreign'}).status_code in (404, 409)


def test_operation_in_flight_cannot_publish_samples(confirmed, monkeypatch):
    from app.services import viewer_operation_handlers as operations
    from app.schemas.view import ViewOperationRequest
    original = operations._get_operation_handler
    observed = []
    def handler(payload):
        actual = original(payload)
        def during(*args):
            observed.append(request(confirmed).status_code)
            return actual(*args)
        return during
    monkeypatch.setattr(operations, '_get_operation_handler', handler)
    viewer_service.handle_view_operation(ViewOperationRequest(viewId=confirmed[1].view_id, opType='scroll', delta=1),
                                        defer_render=True)
    assert observed == [409]
    assert confirmed[0].mask_sampling.cache_info()['layer_bytes'] == 0


def test_public_resolver_revalidates_original_access(confirmed):
    from app.api.local_ai_access import revoke_local_ai
    mod, view, _, _, frame, access, app = confirmed
    ref = frame.header.metadata['maskPlane']
    revoke_local_ai(app)
    with pytest.raises(HTTPException) as caught:
        mod.resolve_mask_plane(access, view.view_id, ref['geometryRevision'], confirmation_id=ref['confirmationId'])
    assert caught.value.status_code == 403


def test_bounded_eviction_and_unrelated_mask_reuse(confirmed, monkeypatch):
    mod, view, source, _, frame, _, _ = confirmed
    pixels = frame.header.geometry.width * frame.header.geometry.height
    monkeypatch.setattr(mod, 'MAX_CACHE_BYTES', pixels * 2)
    monkeypatch.setattr(mod, 'MAX_FRAMES', 2)
    monkeypatch.setattr(mod, 'MAX_SOURCE_CACHE_BYTES', source.hu_zyx.nbytes)
    assert request(confirmed).status_code == 200
    sampled = []
    original = mod.sample_masks
    def record(source, masks, plane):
        sampled.extend(m.id for m in masks)
        return original(source, masks, plane)
    monkeypatch.setattr(mod, 'sample_masks', record)
    store = mod.mask_sampling.store
    store.publish(source, (_mask(source, 'second'), _mask(source, 'third')),
        expected_collection_revision=store.list(source.key).revision, idempotency_key='append')
    assert request(confirmed).status_code == 200
    assert sampled == ['second', 'third']
    assert mod.mask_sampling.cache_info()['layer_bytes'] <= pixels * 2
    for center in (3, 9, 17):
        view.window_center = center
        viewer_service.render_view_snapshot(viewer_service.snapshot_view_by_id_for_render(view.view_id))
    assert mod.mask_sampling.cache_info()['frames'] == 2
    assert request(confirmed).status_code == 409
    with mod.mask_sampling.release(view.workspace_id):
        assert mod.mask_sampling.cache_info() == dict(frames=0, sources=0, layers=0, source_bytes=0, layer_bytes=0)


def test_display_rebinding_uses_same_cached_layers(confirmed, monkeypatch):
    mod, view, _, _, frame, _, _ = confirmed
    assert request(confirmed).status_code == 200
    ref = frame.header.metadata['maskPlane']
    view.window_center += 200
    view.offset_y += 14
    view.zoom *= 1.3
    view.view_group.mpr_revision += 1  # Threshold-only change, not sampling.
    legacy = viewer_service.render_view_snapshot(viewer_service.snapshot_view_by_id_for_render(view.view_id))
    current = legacy.meta.mask_plane
    assert current.sample_id == ref['sampleId']
    monkeypatch.setattr(mod, 'sample_masks', lambda *_a, **_k: pytest.fail('display-only resampling'))
    payload = {**payload_for(confirmed), 'confirmation_id': current.confirmation_id, 'frame_id': current.frame_id}
    assert request(confirmed, payload).status_code == 200
    preview = viewer_service.render_view_snapshot(viewer_service.snapshot_view_by_id_for_render(view.view_id), fast_preview=True)
    assert preview.meta.mask_plane is None and preview.meta.mask_plane_unavailable == 'preview-unconfirmed'
    state = viewer_service._build_mpr_state_update_payload_from_context(view, volume_shape=(5, 6, 8),
        pose_context=viewer_service._build_mpr_pose_context(view, (5, 6, 8), series=series_registry.get(view.series_id)))
    assert 'maskPlane' not in state


@pytest.mark.parametrize('kind', ['AX', 'COR', 'SAG', 'oblique', 'model-rotated'])
def test_real_render_plane_original_lps(confirmed, kind):
    import base64
    mod, original_view, source, full, _, _, _ = confirmed
    view = create_view(source.key.series_id, kind if kind in ('AX', 'COR', 'SAG') else 'AX')
    request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    angle = .43
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    if kind == 'model-rotated':
        viewer_service._set_mpr_model_rotation_matrix(view.view_group, rotation)
    elif kind == 'oblique':
        view.view_group.mpr_crosshair_mode = 'double-oblique'
        view.view_group.mpr_independent_plane_normals['mpr-ax'] = (.3, .4, np.sqrt(.75))
    snapshot = viewer_service.snapshot_view_by_id_for_render(view.view_id)
    context = viewer_service._build_mpr_pose_context(snapshot, (5, 6, 8), series=series_registry.get(view.series_id))
    pose = context.poses[viewer_service._resolve_mpr_viewport(snapshot)]
    # Independent construction: top-left center, then undo model rotation once.
    matrix = np.eye(4)
    matrix[:3, 0] = pose.col_world * pose.pixel_spacing_col_mm
    matrix[:3, 1] = pose.row_world * pose.pixel_spacing_row_mm
    matrix[:3, 2] = pose.normal_world
    matrix[:3, 3] = pose.center_world - matrix[:3, 0] * (pose.output_shape[1] - 1) / 2 - matrix[:3, 1] * (pose.output_shape[0] - 1) / 2
    if kind == 'model-rotated':
        pivot = np.asarray(view.view_group.mpr_model_rotation_pivot_world or context.cursor.center_world)
        matrix[:3, 3] = pivot + rotation.T @ (matrix[:3, 3] - pivot)
        matrix[:3, :3] = rotation.T @ matrix[:3, :3]
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    ref = frame.header.metadata['maskPlane']
    payload = {**payload_for(confirmed), 'view_id': view.view_id, 'confirmation_id': ref['confirmationId'],
               'frame_id': ref['frameId'], 'expected_geometry_revision': ref['geometryRevision']}
    response = request(confirmed, payload)
    assert response.status_code == 200, response.text
    body = response.json()
    np.testing.assert_allclose(body['pixel_to_lps'], matrix, atol=1e-9)
    np.testing.assert_array_equal(np.frombuffer(base64.b64decode(body['layers'][0]['data_base64']), np.uint8)
        .reshape(body['height'], body['width']), oracle(source, full, matrix, body['width'], body['height']))


def test_data_mutation_after_sampling_never_cached(confirmed, monkeypatch):
    mod, view, _, _, _, _, _ = confirmed
    original = mod.sample_masks
    def mutate(*args):
        result = original(*args)
        path = series_registry.get(view.series_id).instances[0].path
        with path.open('ab') as stream:
            stream.write(b'changed')
        return result
    monkeypatch.setattr(mod, 'sample_masks', mutate)
    assert request(confirmed).status_code == 409
    assert mod.mask_sampling.cache_info()['layer_bytes'] == 0


def test_metadata_list_and_access_boundary(confirmed):
    _, view, source, _, _, _, app = confirmed
    client = TestClient(app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    url = f'/api/v1/segmentation/masks/{view.view_id}'
    headers = {'Origin': 'http://localhost:5173', 'X-DicomVision-AI-Capability': 'ab' * 32,
               'X-DicomVision-Workspace-Id': view.workspace_id}
    response = client.get(url, params={'expected_source_revision': source.key.data_revision}, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()['masks'][0]['id'] == 'liver'
    assert not any(word in response.text for word in ('voxels', 'hu_zyx', 'source_leases', 'data_base64'))
    assert response.headers['cache-control'] == 'no-store'
    for extra in ({'Forwarded': 'for=127.0.0.1'}, {'X-Forwarded-Host': 'localhost'}, {'Origin': 'http://evil.test'},
                  {'X-DicomVision-AI-Capability': 'invalid'}):
        assert client.get(url, params={'expected_source_revision': source.key.data_revision}, headers={**headers, **extra}).status_code == 403
        assert request(confirmed, headers={**headers, **extra}).status_code == 403


def test_registered_four_d_phase_and_foreign_source(confirmed, tmp_path):
    import pydicom
    from pydicom.uid import generate_uid
    from app.schemas.dicom import LoadFolderRequest
    from app.schemas.view import ViewCreateRequest
    from app.services.segmentation.source import capture_source
    from tests.support.dicom_phantoms import write_ct_series
    mod, view, _, _, _, _, _ = confirmed
    root = tmp_path / '4d'
    phantom = write_ct_series(root, np.arange(60).reshape(3, 4, 5))
    for path in phantom.paths:
        ds = pydicom.dcmread(path)
        ds.TemporalPositionIdentifier = 1
        ds.save_as(path, enforce_file_format=True)
        ds.TemporalPositionIdentifier = 2
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        ds.save_as(root / ('second-' + path.name), enforce_file_format=True)
    registered = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)), workspace_id=view.workspace_id)
    phases = [s for s in series_registry.list_all(workspace_id=view.workspace_id)
              if s.is_virtual and s.source_series_id == registered.series_id]
    assert len(phases) == 2
    phase_views = [view_registry.get(view_registry.create(ViewCreateRequest(seriesId=s.series_id, viewType='AX'),
                    workspace_id=view.workspace_id).view_id) for s in phases]
    sources = [capture_source(s, phase_id=s.series_id) for s in phases]
    phase_view = phase_views[0]
    phase_view.width, phase_view.height = 320, 240
    source = sources[0]
    store = mod.mask_sampling.store
    store.publish(source, (_mask(source),), expected_collection_revision=store.list(source.key).revision,
                  idempotency_key='phase-masks')
    frame = request_slice(viewer_service, SliceRequest(viewId=phase_view.view_id), view.workspace_id)
    ref = frame.header.metadata['maskPlane']
    payload = dict(view_id=phase_view.view_id, confirmation_id=ref['confirmationId'], frame_id=ref['frameId'],
                   expected_geometry_revision=ref['geometryRevision'], expected_source_revision=source.key.data_revision,
                   expected_collection_revision=store.list(source.key).revision)
    good = request(confirmed, payload)
    assert good.status_code == 200, good.text
    assert good.json()['source_fingerprint'] == source.fingerprint
    assert good.json()['source_key']['phase_id'] == phases[0].series_id
    assert request(confirmed, {**payload, 'view_id': phase_views[1].view_id}).status_code == 409
    assert request(confirmed, {**payload, 'expected_source_revision': sources[1].key.data_revision}).status_code == 409
    assert request(confirmed, {**payload, 'view_id': view.view_id}).status_code == 409
    phase_view.series_id = phases[1].series_id
    assert request(confirmed, payload).status_code == 409


@pytest.mark.parametrize('transport', ['numeric', 'legacy'])
def test_stale_render_does_not_issue_confirmation(confirmed, monkeypatch, transport):
    mod, view, _, _, _, _, _ = confirmed
    before = mod.mask_sampling.cache_info()['frames']
    if transport == 'numeric':
        from app.services import slice_service
        original = slice_service.reslice_plane
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            view.view_group.mpr_sampling_revision += 1
            return result
        monkeypatch.setattr(slice_service, 'reslice_plane', changed)
        result = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        assert result.header.metadata['maskPlane'] is None
    else:
        original = viewer_service._encode_image
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            view.view_group.mpr_sampling_revision += 1
            return result
        monkeypatch.setattr(viewer_service, '_encode_image', changed)
        result = viewer_service.render_view_snapshot(viewer_service.snapshot_view_by_id_for_render(view.view_id))
        assert result.meta.mask_plane is None
    assert mod.mask_sampling.cache_info()['frames'] == before


def test_release_during_sampling_cannot_repopulate_cache(confirmed, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from app.services.workspace_activity import workspace_activity_service
    mod, view, _, _, _, _, _ = confirmed
    entered, resume = Event(), Event()
    original = mod.sample_masks
    def paused(*args):
        result = original(*args)
        entered.set()
        assert resume.wait(5)
        return result
    monkeypatch.setattr(mod, 'sample_masks', paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(request, confirmed)
        try:
            assert entered.wait(5)
            workspace_activity_service.release(view.workspace_id)
            assert mod.mask_sampling.cache_info()['source_bytes'] == 0
        finally:
            resume.set()
        assert pending.result(5).status_code == 409
    assert mod.mask_sampling.cache_info()['layer_bytes'] == 0


def test_same_id_view_replacement_and_same_bytes_series_replacement(confirmed):
    _, view, _, _, _, _, _ = confirmed
    original_view = view_registry._view_by_id[view.view_id]
    view_registry._view_by_id[view.view_id] = replace(view)
    assert request(confirmed).status_code == 409
    view_registry._view_by_id[view.view_id] = original_view
    series = series_registry.get(view.series_id)
    # Use the registry's actual replacement map, preserving IDs/content.
    series_registry._series_by_id[view.series_id] = replace(series)
    assert request(confirmed).status_code == 409


def test_empty_outside_and_response_limits(confirmed, monkeypatch):
    mod, _, source, _, _, _, _ = confirmed
    matrix = np.eye(4)
    matrix[:3, 3] = 10000
    plane = mod.ConfirmedMaskPlane('view', source.key, 'frame', 0, 5, 4, matrix, 1.)
    result = mod.sample_masks(source, (_mask(source),), plane)
    assert result.layers[0].data == bytes(20)
    assert mod.sample_masks(source, (), plane).layers == ()
    monkeypatch.setattr(mod, 'MAX_SLICE_BYTES', 19)
    with pytest.raises(SegmentationValidationError, match='bounded'):
        mod.sample_masks(source, (_mask(source),), plane)
    assert request(confirmed).status_code == 409


@pytest.mark.parametrize('normal', [[0, 0, 0], [0, 0, 2], [0, 0, np.nan], [0, 0, np.inf]])
def test_thickness_rejects_nonunit_or_nonfinite_normal(confirmed, normal):
    mod, _, source, _, _, _, _ = confirmed
    matrix = np.eye(4)
    matrix[:3, 2] = normal
    with pytest.raises(SegmentationValidationError):
        mod.sampling_thickness(source, matrix)


def test_base_pairing_epoch_prevents_rebinding_changed_masks(confirmed):
    mod, view, source, _, frame, _, _ = confirmed
    initial = request(confirmed).json()
    first = frame.header.metadata['maskPlane']
    assert first['maskEpoch'] == initial['mask_epoch']
    store = mod.mask_sampling.store
    store.publish(source, (_mask(source, 'new'),), expected_collection_revision=store.list(source.key).revision,
                  idempotency_key='new-mask')
    repeated = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    second = repeated.header.metadata['maskPlane']
    assert second['sampleId'] == first['sampleId']
    assert second['maskEpoch'] != first['maskEpoch']
    assert request(confirmed, payload_for(confirmed, repeated)).json()['mask_epoch'] == second['maskEpoch']


def test_issuance_never_captures_hu_and_protected_requests_reuse_source(confirmed, monkeypatch):
    mod, view, source, _, _, _, _ = confirmed
    original = mod.capture_source
    calls = []
    def capture(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(mod, 'capture_source', capture)
    for center in (10, 20, 30):
        view.window_center = center
        request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        viewer_service.render_view_snapshot(viewer_service.snapshot_view_by_id_for_render(view.view_id))
    assert calls == []
    assert mod.mask_sampling.cache_info()['source_bytes'] == 0
    for mask_ids in ([], None):
        response = request(confirmed, {**payload_for(confirmed), 'mask_ids': mask_ids})
        assert response.status_code == 200, response.text
        assert response.json()['source_fingerprint'] == source.fingerprint
    assert calls == [True]
    assert mod.mask_sampling.cache_info()['source_bytes'] == source.hu_zyx.nbytes
    series_registry.clear(workspace_id=view.workspace_id)
    assert mod.mask_sampling.cache_info()['source_bytes'] == 0
    assert mod.mask_sampling.cache_info()['layer_bytes'] == 0


def test_oversized_source_not_retained(confirmed, monkeypatch):
    mod, view, source, _, _, _, _ = confirmed
    monkeypatch.setattr(mod, 'MAX_SOURCE_CACHE_BYTES', source.hu_zyx.nbytes - 1)
    assert request(confirmed).status_code == 200
    assert mod.mask_sampling.cache_info()['source_bytes'] == 0
    series_registry.clear(workspace_id=view.workspace_id)
    assert mod.mask_sampling.cache_info()['layer_bytes'] == 0


@pytest.mark.parametrize('transport', ['legacy', 'numeric'])
@pytest.mark.parametrize('change', ['replacement', 'data', 'removal', 'phase'])
def test_source_change_during_base_volume_retrieval_cannot_confirm(confirmed, monkeypatch, tmp_path, transport, change):
    from app.schemas.dicom import LoadFolderRequest
    from app.services import slice_service
    from app.services.segmentation.source import capture_source
    from tests.support.dicom_phantoms import write_ct_series

    mod, view, old_source, _, _, _, _ = confirmed
    snapshot = viewer_service.snapshot_view_by_id_for_render(view.view_id)
    baseline = viewer_service.render_view_snapshot(snapshot)
    replacement_dir = tmp_path / 'different-hu'
    write_ct_series(replacement_dir, volume_hu=np.full((5, 6, 8), 900, np.int16), spacing_zyx_mm=(3, 2, .5))
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(replacement_dir)))
    parent = series_registry.get(loaded.series_list[0].series_id)
    replacement = replace(parent, series_id=view.series_id)
    if change == 'phase':
        replacement = replace(replacement, is_virtual=True, source_series_id=parent.series_id,
                              four_d_phase_sort_value=2.)
    original = viewer_service._get_series_volume
    changed = []

    def change_after_read(*args, **kwargs):
        volume = original(*args, **kwargs)
        if not changed:
            if change in ('replacement', 'phase'):
                with series_registry.publication_guard(), series_registry._lock:
                    series_registry._series_by_id[view.series_id] = replacement
            elif change == 'data':
                import pydicom
                path = series_registry.get(view.series_id).instances[0].path
                dataset = pydicom.dcmread(path)
                dataset.PixelData = np.full(dataset.pixel_array.shape, 900, np.int16).tobytes()
                dataset.save_as(path, enforce_file_format=True)
            else:
                series_registry.clear(workspace_id=view.workspace_id)
            changed.append(True)
        return volume

    monkeypatch.setattr(viewer_service, '_get_series_volume', change_after_read)
    before = mod.mask_sampling.cache_info()['frames']
    if change == 'data':
        # Reference headers must not come from a later file than the sampled base volume.
        with pytest.raises(HTTPException) as error:
            if transport == 'legacy':
                viewer_service.render_view_snapshot(snapshot)
            else:
                slice_service.sample_view(viewer_service, snapshot)
        assert error.value.status_code == 409
        assert changed == [True] and mod.mask_sampling.cache_info()['frames'] <= before
        assert request(confirmed).status_code == 409
        return
    if transport == 'legacy':
        rendered = viewer_service.render_view_snapshot(snapshot)
        ref = rendered.meta.mask_plane
        assert rendered.image_bytes == baseline.image_bytes
        reason = rendered.meta.mask_plane_unavailable
    else:
        rendered = slice_service.sample_view(viewer_service, snapshot)
        value = rendered.header.metadata.get('maskPlane')
        ref = None if value is None else mod.MaskPlaneReference.model_validate(value)
        reason = rendered.header.metadata['maskPlaneUnavailable']
    assert changed == [True]
    if change in ('replacement', 'phase'):
        source = capture_source(replacement, phase_id=replacement.series_id if replacement.is_virtual else None)
        assert source.key != old_source.key
        store = mod.mask_sampling.store
        store.publish(source, (_mask(source),), expected_collection_revision=store.list(source.key).revision,
                      idempotency_key='replacement-during-load')
        # Exercise the reviewer's HTTP200 reproduction before asserting absent authority.
        if ref is not None:
            payload = dict(view_id=view.view_id, confirmation_id=ref.confirmation_id, frame_id=ref.frame_id,
                           expected_geometry_revision=ref.geometry_revision,
                           expected_source_revision=source.key.data_revision,
                           expected_collection_revision=store.list(source.key).revision)
            assert request(confirmed, payload).status_code == 409
    assert ref is None and reason
    assert mod.mask_sampling.cache_info()['frames'] <= before
    assert request(confirmed).status_code == 409
