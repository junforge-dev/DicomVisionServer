from dataclasses import asdict, replace

import pytest
from fastapi.testclient import TestClient

from tests.test_segmentation_sampling import confirmed, volume_series, payload_for


def descriptor(fixture, **changes):
    _, view, _, _, _, _, app = fixture
    params = {k: v for k, v in payload_for(fixture).items()
              if k in ('confirmation_id', 'frame_id', 'expected_geometry_revision')}
    params.update(changes)
    client = TestClient(app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    return client.get(f'/api/v1/segmentation/descriptor/{view.view_id}', params=params, headers={
            'Origin': 'http://localhost:5173', 'X-DicomVision-AI-Capability': 'ab' * 32,
            'X-DicomVision-Workspace-Id': view.workspace_id})


def test_descriptor_identity_without_hu_or_inference(confirmed, monkeypatch):
    mod, _, source, _, frame, _, _ = confirmed
    def forbidden(*args, **kwargs):
        pytest.fail('descriptor must not capture HU or reserve inference')
    monkeypatch.setattr(mod, 'capture_source', forbidden)
    monkeypatch.setattr('app.services.local_ai.jobs.capture_source', forbidden)
    monkeypatch.setattr('app.services.local_ai.jobs.reserve_worker', forbidden)
    monkeypatch.setattr('app.services.dicom_cache.dicom_cache.get', forbidden)
    response = descriptor(confirmed)
    assert response.status_code == 200, response.text
    assert response.headers['cache-control'] == 'no-store'
    body = response.json()
    assert body['source_key'] == asdict(source.key)
    assert body['frame_id'] == frame.header.frame_id
    assert body['sample_id'] == frame.header.metadata['maskPlane']['sampleId']
    assert len(body['masks']) == 1
    assert body['can_undo'] is True and body['can_redo'] is False


def test_descriptor_tracks_history_even_after_removing_last_mask(confirmed):
    from tests.test_segmentation_editing import history_command, send
    undo = history_command(confirmed, 'undo-last')
    receipt = send(confirmed, undo, 'undo')
    assert receipt.status_code == 200
    empty = descriptor(confirmed).json()
    assert empty['masks'] == [] and not empty['can_undo'] and empty['can_redo']
    redo = dict(undo, idempotency_key='redo-last', expected_collection_revision=empty['collection_revision'])
    assert send(confirmed, redo, 'redo').status_code == 200
    restored = descriptor(confirmed).json()
    assert len(restored['masks']) == 1 and restored['can_undo'] and not restored['can_redo']


@pytest.mark.parametrize('field,value', [('confirmation_id', 'wrong'), ('frame_id', 'wrong'),
                                       ('expected_geometry_revision', 999)])
def test_descriptor_rejects_stale_frame(confirmed, field, value):
    assert descriptor(confirmed, **{field: value}).status_code == 409


@pytest.mark.parametrize('event', ['geometry', 'release', 'registration', 'content', 'revoke', 'config'])
def test_descriptor_revalidates_after_identity_read(confirmed, monkeypatch, event):
    from app.services.series_registry import series_registry
    from app.api.local_ai_access import revoke_local_ai
    mod, view, _, _, _, access, app = confirmed
    original = getattr(mod, 'read_source_key', None)
    assert original is not None
    def race(*args, **kwargs):
        key = original(*args, **kwargs)
        if event == 'geometry':
            view.view_group.mpr_sampling_revision += 1
        elif event == 'release':
            with mod.mask_sampling.release(view.workspace_id):
                pass
        elif event == 'registration':
            series_registry.clear(workspace_id=view.workspace_id)
        elif event == 'content':
            instance = series_registry.get(view.series_id).instances[0]
            with instance.path.open('ab') as stream:
                stream.write(b'changed')
        elif event == 'revoke':
            revoke_local_ai(app)
        else:
            access._state.config = replace(access._config)
        return key
    monkeypatch.setattr(mod, 'read_source_key', race)
    assert descriptor(confirmed).status_code in (403, 409)
