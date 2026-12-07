"""Protected archive transport and publication against real workspace/frame state."""
from dataclasses import asdict
import asyncio
import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewCreateRequest
from app.services.series_registry import series_registry
from app.services.segmentation.source import capture_source
from app.services.slice_service import request_slice
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.test_segmentation_sampling import confirmed, volume_series, payload_for
from tests.test_segmentation_store import _mask

ROOT = '/api/v1/segmentation/'


def client(f):
    return TestClient(f[-1], base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1)), {
        'Origin':'http://localhost:5173', 'X-DicomVision-AI-Capability':'ab' * 32,
        'X-DicomVision-Workspace-Id':f[1].workspace_id}


def target(f, key):
    return dict(payload_for(f), source_key=asdict(f[2].key), idempotency_key=key)


def export(f, **changes):
    http, headers = client(f)
    return http.post(ROOT + 'archive/export', json={**target(f,'export'), **changes}, headers=headers)


def upload(f, payload, data, **overrides):
    http, headers = client(f)
    return http.post(ROOT + 'archive/import', params={'target':json.dumps(payload)}, content=data,
                     headers={**headers, 'Content-Type':'application/octet-stream', **overrides})


def test_portable_append_replay_edit_and_undo(confirmed):
    mod, _, source, *_ = confirmed
    store = mod.mask_sampling.store
    store.publish(source, (_mask(source,'second'),), expected_collection_revision=store.list(source.key).revision,
                  idempotency_key='second')
    saved = export(confirmed, selected_mask_id='second')
    assert saved.status_code == 200, saved.text
    assert saved.headers['content-type'] == 'application/octet-stream'
    assert saved.headers['cache-control'] == 'no-store'
    other_file = export(confirmed, selected_mask_id='liver').content
    folder = series_registry.get(source.key.series_id).folder_path
    workspace = 'archive-destination'
    record_id = series_registry.load_folder(LoadFolderRequest(folderPath=folder), workspace).series_id
    destination = capture_source(series_registry.get(record_id, workspace), phase_id=None)
    view = view_registry.get(view_registry.create(ViewCreateRequest(seriesId=record_id,viewType='AX'), workspace).view_id)
    view.width, view.height = 320, 240
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), workspace)
    f = (mod, view, destination, None, frame, None, confirmed[-1])
    try:
        store.publish(destination, (_mask(destination,'liver'),), expected_collection_revision=store.list(destination.key).revision,
                      idempotency_key='existing')
        payload = target(f,'import')
        response = upload(f,payload,saved.content)
        assert response.status_code == 200, response.text
        assert response.headers['cache-control'] == 'no-store'
        tx = response.json()
        assert tx['source_key'] == asdict(destination.key)
        assert len(set(tx['mask_ids'])) == 2 and not {'second','liver'}.intersection(tx['mask_ids'])
        selected = tx['selected_mask_id']
        assert selected == tx['mask_ids'][1]
        http, headers = client(f)
        def edit(action, **fields):
            return http.post(ROOT + action, json={**target(f,action + str(store.list(destination.key).revision)), **fields}, headers=headers)
        edited = edit('style', mask_id=selected, expected_mask_revision=tx['masks'][1]['revision'], label='Edited')
        assert edited.status_code == 200
        assert 'selected_mask_id' not in edited.json()
        assert upload(f,payload,saved.content).json() == tx
        assert upload(f,payload,other_file).status_code == 409
        assert edit('undo').status_code == 200
        assert edit('undo').status_code == 200
        assert [m.id for m in store.list(destination.key).masks] == ['liver']
        assert upload(f,payload,saved.content).json() == tx
        assert [m.id for m in store.list(destination.key).masks] == ['liver']
    finally:
        store.release(workspace)
        series_registry.clear(workspace_id=workspace)


@pytest.mark.parametrize('field,value', [('expected_source_revision','wrong'),('expected_collection_revision',12345),
                                        ('expected_geometry_revision',12345),('confirmation_id','wrong')])
def test_stale_target(confirmed, field, value):
    data = export(confirmed).content
    assert export(confirmed, **{field:value}).status_code == 409
    assert upload(confirmed,{**target(confirmed,'import'),field:value},data).status_code == 409


def test_rejects_unauthorized_malformed_and_oversized(confirmed):
    http, headers = client(confirmed)
    payload = target(confirmed,'bad')
    assert http.post(ROOT+'archive/export',json=payload).status_code == 403
    assert upload(confirmed,payload,b'x', **{'X-DicomVision-AI-Capability':'wrong'}).status_code == 403
    assert upload(confirmed,payload,b'not an archive').status_code == 409
    assert upload(confirmed,payload,b'x', **{'Content-Encoding':'gzip'}).status_code == 415
    assert upload(confirmed,payload,b'x', **{'Content-Length':str(66*1024**2 + 1)}).status_code == 413
    assert http.post(ROOT+'archive/import',params={'target':'{}'},content=b'x',
                     headers={**headers,'Content-Type':'application/octet-stream'}).status_code == 422
    assert target(confirmed,'bad') == payload


def test_chunked_overflow_rejects_without_reading_remainder(confirmed, monkeypatch):
    monkeypatch.setattr('app.api.routes.segmentation.MAX_ARCHIVE_BYTES', 10)
    async def chunks():
        yield b'123456789'
        yield b'12'
        pytest.fail('reader continued after crossing byte limit')

    async def post():
        _, headers = client(confirmed)
        transport = httpx.ASGITransport(app=confirmed[-1], client=('127.0.0.1',1))
        async with httpx.AsyncClient(transport=transport, base_url='http://127.0.0.1:8000') as http:
            return await http.post(ROOT+'archive/import', params={'target': json.dumps(target(confirmed,'chunks'))},
                                   headers={**headers,'Content-Type':'application/octet-stream'}, content=chunks())
    assert asyncio.run(post()).status_code == 413


def test_empty_archive_cannot_write_or_export(confirmed):
    from app.services.segmentation.mask_archive import encode_mask_archive
    payload = target(confirmed, 'empty')
    data = encode_mask_archive(confirmed[2], (), None)
    assert upload(confirmed,payload,data).status_code == 409
    assert target(confirmed,'empty') == payload
    http, headers = client(confirmed)
    assert http.post(ROOT+'undo',json=target(confirmed,'clear'),headers=headers).status_code == 200
    assert export(confirmed).status_code == 409


@pytest.mark.parametrize('holding', ['upload', 'export', 'cancelled-export'])
def test_busy_archive_neither_waits_nor_reads_another_upload(confirmed, monkeypatch, holding):
    from app.services.segmentation import archive
    packing = threading.Event()
    finish = threading.Event()
    original = archive.encode_mask_archive
    def slow_encode(*args):
        packing.set()
        assert finish.wait(5)
        return original(*args)
    monkeypatch.setattr(archive,'encode_mask_archive',slow_encode)

    async def exercise():
        receiving, release_body = asyncio.Event(), asyncio.Event()
        async def slow_upload():
            receiving.set()
            await release_body.wait()
            yield b'invalid archive'
        async def unread():
            pytest.fail('busy route read the body')
            yield b''
        _, headers = client(confirmed)
        transport = httpx.ASGITransport(app=confirmed[-1],client=('127.0.0.1',1))
        async with httpx.AsyncClient(transport=transport,base_url='http://127.0.0.1:8000',headers=headers) as http:
            def send_file(stream):
                return http.post(ROOT+'archive/import',params={'target':json.dumps(target(confirmed,'load'))},
                                 content=stream,headers={'Content-Type':'application/octet-stream'})
            def save():
                return http.post(ROOT+'archive/export',json=target(confirmed,'save'))
            first = asyncio.create_task(send_file(slow_upload()) if holding == 'upload' else save())
            try:
                if holding == 'upload':
                    await asyncio.wait_for(receiving.wait(), 3)
                else:
                    assert await asyncio.to_thread(packing.wait,3)
                if holding == 'cancelled-export':
                    first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await first
                def blocked_export():
                    return http.post(ROOT+'archive/export',content=unread(),headers={'Content-Type':'application/json'})
                for request in (lambda: send_file(unread()), blocked_export):
                    busy = await asyncio.wait_for(request(),2)
                    assert busy.status_code == 409 and busy.json()['detail'] == 'mask-archive-busy'
            finally:
                release_body.set()
                finish.set()
                if not first.cancelled():
                    response = await first
                    assert response.status_code == (409 if holding == 'upload' else 200)
            if holding == 'cancelled-export':
                # The HTTP task is already gone; wait for the worker's completion callback.
                for _ in range(100):
                    if (await save()).status_code == 200:
                        break
                    await asyncio.sleep(.01)
            assert (await save()).status_code == 200
    asyncio.run(exercise())


@pytest.mark.parametrize('event', ['edit','geometry','revoke'])
def test_revalidates_after_decode(confirmed, monkeypatch, event):
    from app.api.local_ai_access import revoke_local_ai
    from app.services.segmentation import archive
    data = export(confirmed).content
    store = confirmed[0].mask_sampling.store
    source = confirmed[2]
    original = archive.decode_mask_archive
    def race(*args):
        decoded = original(*args)
        if event == 'edit':
            store.publish(source, (_mask(source,'concurrent'),), expected_collection_revision=store.list(source.key).revision,
                          idempotency_key='concurrent-edit')
        elif event == 'geometry':
            confirmed[1].view_group.mpr_sampling_revision += 1
        else:
            revoke_local_ai(confirmed[-1])
        return decoded
    monkeypatch.setattr(archive, 'decode_mask_archive', race)
    response = upload(confirmed, target(confirmed,'race'), data)
    assert response.status_code == (403 if event == 'revoke' else 409)
    assert [m.id for m in store.list(source.key).masks] == (['liver','concurrent'] if event == 'edit' else ['liver'])


def test_4d_requires_presented_binding_and_rejects_replay_after_group_changes(confirmed, tmp_path):
    import numpy as np
    from pydicom.uid import generate_uid
    from app.services.four_d_service import four_d_service
    from tests.support.dicom_phantoms import write_ct_series
    workspace = confirmed[1].workspace_id
    study, reference = generate_uid(), generate_uid()

    def register(phase):
        folder = tmp_path / 'phases' / str(phase)
        write_ct_series(folder, np.full((3,4,5), phase), study_uid=study, frame_of_reference_uid=reference,
                        series_description=f'Lung Phase {phase}')
        return series_registry.load_folder(LoadFolderRequest(folderPath=str(folder)),workspace).series_id

    root = register(0)
    register(1)
    def phase_item():
        return four_d_service.get_four_d_phases(root,series_registry.list_all(workspace)).four_d_phases[0]
    item = phase_item()
    def fixture_for(**binding):
        created = view_registry.create(ViewCreateRequest(seriesId=item.series_id,viewType='AX',**binding),workspace)
        view = view_registry.get(created.view_id,workspace)
        view.width, view.height = 320, 240
        source = capture_source(series_registry.get(item.series_id,workspace),phase_id=None)
        frame = request_slice(viewer_service,SliceRequest(viewId=view.view_id),workspace)
        return (confirmed[0],view,source,None,frame,None,confirmed[-1])

    unbound = fixture_for()
    assert export(unbound).status_code == 409
    bound = fixture_for(fourDSourceSeriesId=root,expectedStablePhaseKey=item.stable_phase_key)
    source = bound[2]
    store = bound[0].mask_sampling.store
    store.publish(source, (_mask(source),), expected_collection_revision=store.list(source.key).revision,
                  idempotency_key='phase-masks')
    saved = export(bound)
    assert saved.status_code == 200, saved.text
    payload = target(bound,'phase-import')
    assert upload(bound,payload,saved.content).status_code == 200
    register(2)
    assert upload(bound,payload,saved.content).status_code == 409
    updated = phase_item()
    assert updated.series_id == item.series_id and updated.stable_phase_key != item.stable_phase_key
    rebound = fixture_for(fourDSourceSeriesId=root,expectedStablePhaseKey=updated.stable_phase_key)
    assert upload(rebound,target(rebound,'new-phase-import'),saved.content).status_code == 409
