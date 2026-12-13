"""Real API boundary tests; only external probing/GPU startup are substituted."""
from dataclasses import replace
import os
import threading

import pytest

from tests.support.worker_slot import isolated_worker_slot
from fastapi.testclient import TestClient

from app.main import fastapi_app
from app.core.config import Settings
from app.services.local_ai.environment import LocalAiCapabilities

TOKEN = 'a1' * 32
ORIGIN = 'http://localhost:5173'
HEADERS = {'Origin': ORIGIN, 'X-DicomVision-AI-Capability': TOKEN,
           'X-DicomVision-Workspace-Id': 'workspace-a'}


@pytest.fixture
def gate(monkeypatch):
    from app.api.local_ai_access import start_local_ai, revoke_local_ai
    from app.api.routes import local_ai
    settings = Settings(LOCAL_AI_CAPABILITY=TOKEN, LOCAL_AI_ALLOWED_ORIGINS=[ORIGIN])
    state = start_local_ai(fastapi_app, settings)
    calls = []

    def probe(config, **_kwargs):
        calls.append((config, threading.get_ident()))
        return LocalAiCapabilities(config.generation, '2.18.0', ('cpu',), ('liver',), True, None)

    monkeypatch.setattr(local_ai, 'probe_environment', probe)
    yield state, calls
    revoke_local_ai(fastapi_app)


@pytest.mark.parametrize('method,path', [('GET', '/api/v1/ai/capabilities'), ('POST', '/api/v1/ai/probe'),
                                         ('POST', '/api/v1/ai/radiomics/probe'), ('POST', '/api/v1/ai/nodules/probe')])
@pytest.mark.parametrize('change', [
    {'X-DicomVision-AI-Capability': None}, {'X-DicomVision-AI-Capability': 'wrong'},
    {'Host': 'evil.test:8000'}, {'Host': '127.0.0.1:9000'},
    {'Origin': 'http://evil.test'}, {'Origin': None}, {'Origin': 'null'},
    {'Forwarded': 'for=127.0.0.1'}, {'X-Forwarded-For': '127.0.0.1'},
    {'X-Forwarded-Host': 'localhost'}, {'X-Forwarded-Whatever': 'yes'},
    {'X-Real-IP': '127.0.0.1'}, {'X-DicomVision-Workspace-Id': None},
    {'X-DicomVision-Workspace-Id': ' '}, {'X-DicomVision-Workspace-Id': '../bad'},
])
def test_denied_before_workspace_or_probe(gate, monkeypatch, caplog, method, path, change):
    import subprocess
    from app.services.workspace_activity import workspace_activity_service
    monkeypatch.setattr(workspace_activity_service, 'touch', lambda *_: pytest.fail('workspace touched'))
    monkeypatch.setattr(subprocess, 'Popen', lambda *_args, **_kwargs: pytest.fail('process spawned'))
    headers = {**HEADERS, **change}
    headers = {k: v for k, v in headers.items() if v is not None}
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 40000))
    response = client.request(method, path + '?workspaceId=query-fallback', headers=headers)
    assert response.status_code == 403
    assert response.json() == {'detail': 'local_ai_access_denied'}
    assert TOKEN not in response.text + caplog.text
    assert gate[1] == []


@pytest.mark.parametrize('peer', ['192.168.1.2', '8.8.8.8', 'testclient', '::ffff:192.168.1.2'])
def test_remote_peer_is_denied_but_health_still_works(gate, peer):
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=(peer, 1))
    assert client.post('/api/v1/ai/probe', headers=HEADERS).status_code == 403
    assert client.get('/health').status_code == 200
    assert gate[1] == []


@pytest.mark.parametrize('host,peer', [('127.0.0.1', '127.0.0.1'), ('[::1]', '::1'), ('localhost', '127.0.0.1')])
def test_capabilities_probe_and_header_only_workspace(gate, host, peer):
    from app.services.workspace_activity import workspace_activity_service
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=(peer, 1))
    headers = {**HEADERS, 'Host': f'{host}:8000'}
    assert client.get('/api/v1/ai/capabilities', headers=headers).json()['model_ready'] is False
    response = client.post('/api/v1/ai/probe?workspaceId=task5-query-only', headers=headers)
    assert response.status_code == 200
    assert response.json() == {'config_generation': gate[0].config.generation, 'engine_version': '2.18.0',
                               'devices': ['cpu'], 'organs': ['liver'], 'model_ready': True, 'reason': None}
    assert workspace_activity_service.stats('workspace-a')['lastSeenAt'] is not None
    assert workspace_activity_service.stats('task5-query-only')['lastSeenAt'] is None
    assert client.get('/api/v1/ai/capabilities', headers=headers).json() == response.json()
    assert len(gate[1]) == 1


def test_duplicates_and_public_path_arguments_denied(gate):
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    for name in HEADERS:
        headers = list(HEADERS.items()) + [(name, HEADERS[name])]
        assert client.post('/api/v1/ai/probe', headers=headers).status_code == 403
    response = client.post('/api/v1/ai/probe', headers=HEADERS, json={'python_path': '/private/secret'})
    assert response.status_code == 400
    assert '/private/secret' not in response.text
    assert gate[1] == []


def test_radiomics_probe_refuses_runtime_arguments_and_requires_configured_tool(gate, monkeypatch, isolated_worker_slot):
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    url = '/api/v1/ai/radiomics/probe'
    assert client.post(url, headers=HEADERS, json={'python': '/tmp/override'}).status_code == 400
    monkeypatch.delenv('DICOMVISION_RADIOMICS_PYTHON', raising=False)
    response = client.post(url, headers=HEADERS)
    assert response.status_code == 409 and response.json()['detail'] == 'radiomics-runtime-unavailable'
    assert not gate[1]


def test_nodules_probe_is_separate_from_totalseg_and_has_no_public_runtime_arguments(gate, monkeypatch, isolated_worker_slot):
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1',1))
    url='/api/v1/ai/nodules/probe'
    assert client.post(url,headers=HEADERS,json={'bundle':'/not-used'}).status_code == 400
    assert client.post(url+'?python=override',headers=HEADERS).status_code == 400
    monkeypatch.delenv('DICOMVISION_NODULE_BUNDLE',raising=False)
    response=client.post(url,headers=HEADERS)
    assert response.status_code==409 and response.json()['detail']=='nodule-runtime-unavailable'
    assert not gate[1]


@pytest.mark.skipif(not os.environ.get('DICOMVISION_NODULE_PYTHON'),reason='Requires local pinned MONAI runtime')
def test_nodule_readiness_detects_synthetic_target_without_any_registered_series(gate):
    client=TestClient(fastapi_app,base_url='http://127.0.0.1:8000',client=('127.0.0.1',1))
    response=client.post('/api/v1/ai/nodules/probe',headers=HEADERS)
    assert response.status_code==200,response.text
    payload=response.json()
    assert set(payload)=={'model','bundle_version','torch_version','monai_version','devices'}
    assert payload['model']=='lung_nodule_ct_detection' and payload['bundle_version']=='0.6.10'
    assert 'cpu' in payload['devices'] and payload['torch_version'] and payload['monai_version']
    assert response.headers['cache-control']=='no-store' and not gate[1]


@pytest.mark.skipif(not os.environ.get('DICOMVISION_RADIOMICS_PYTHON'), reason='Requires local PyRadiomics')
def test_radiomics_readiness_exercises_native_features_without_models_or_patient_data(gate):
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    response = client.post('/api/v1/ai/radiomics/probe', headers=HEADERS)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['preset'] == 'CT-native-25HU-v1'
    assert set(result['versions']) == {'PyRadiomics', 'SimpleITK', 'numpy'} and all(result['versions'].values())
    assert response.headers['cache-control'] == 'no-store' and not gate[1]
    assert os.environ['DICOMVISION_RADIOMICS_PYTHON'] not in response.text


def test_stale_generation_and_revoked_probe_never_publish(gate, monkeypatch):
    from app.api.routes import local_ai
    from app.api.local_ai_access import revoke_local_ai
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    state = gate[0]

    def stale(config, **_kwargs):
        state.config = replace(config, generation=config.generation + 1)
        return LocalAiCapabilities(config.generation, '2.18.0', ('cpu',), ('liver',), True, None)

    monkeypatch.setattr(local_ai, 'probe_environment', stale)
    assert client.post('/api/v1/ai/probe', headers=HEADERS).status_code == 409
    assert client.get('/api/v1/ai/capabilities', headers=HEADERS).json()['model_ready'] is False

    def revoked(config, **_kwargs):
        revoke_local_ai(fastapi_app)
        return LocalAiCapabilities(config.generation, '2.18.0', ('cpu',), ('liver',), True, None)

    monkeypatch.setattr(local_ai, 'probe_environment', revoked)
    assert client.post('/api/v1/ai/probe', headers=HEADERS).status_code == 403


def test_probe_errors_redacted_and_threadpool(gate, monkeypatch, caplog):
    import asyncio
    import httpx
    from app.api.routes import local_ai
    from app.services.local_ai.process import WorkerCleanupError
    async def exercise():
        event_thread = threading.get_ident()
        def failed(config, **_kwargs):
            assert threading.get_ident() != event_thread
            raise WorkerCleanupError('/private/model ' + TOKEN)
        monkeypatch.setattr(local_ai, 'probe_environment', failed)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fastapi_app, client=('127.0.0.1', 1)),
                                    base_url='http://127.0.0.1:8000') as client:
            gate[0].capabilities = LocalAiCapabilities(gate[0].config.generation, '2.18.0', ('cpu',), ('liver',), True, None)
            response = await client.post('/api/v1/ai/probe', headers=HEADERS)
            assert (await client.get('/api/v1/ai/capabilities', headers=HEADERS)).json()['model_ready'] is False
        assert response.status_code == 503
        assert TOKEN not in response.text + caplog.text
        assert '/private/model' not in response.text + caplog.text
    asyncio.run(exercise())


@pytest.mark.parametrize(('endpoint', 'hook'), [('probe','probe_environment'), ('nodules/probe','probe_nodule_runtime')])
def test_loopback_disconnect_cancels_only_the_admitted_probe(gate, monkeypatch, endpoint, hook):
    import asyncio
    import socket
    import uvicorn
    from app.api.local_ai_access import start_local_ai
    from app.api.routes import local_ai
    from app.services.local_ai.process import WorkerCancelled

    started, cancelled = threading.Event(), threading.Event()
    def wait_for_disconnect(*args, cancel, **kwargs):
        started.set()
        if cancel.wait(5):
            cancelled.set()
        raise WorkerCancelled('cancelled')
    monkeypatch.setattr(local_ai, hook, wait_for_disconnect)

    async def exercise():
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
            state = start_local_ai(fastapi_app, Settings(APP_PORT=port, LOCAL_AI_CAPABILITY=TOKEN, LOCAL_AI_ALLOWED_ORIGINS=[ORIGIN]))
            server = uvicorn.Server(uvicorn.Config(fastapi_app, lifespan='off', log_config=None, access_log=False))
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(5):
                    while not server.started:
                        if task.done(): await task
                        await asyncio.sleep(.01)
                _, writer = await asyncio.open_connection('127.0.0.1', port)
                try:
                    headers = {**HEADERS, 'Host':f'127.0.0.1:{port}', 'Content-Length':'0'}
                    lines = [f'POST /api/v1/ai/{endpoint} HTTP/1.1', *(f'{k}: {v}' for k,v in headers.items()), '', '']
                    writer.write('\r\n'.join(lines).encode('ascii'))
                    await writer.drain()
                    assert await asyncio.to_thread(started.wait, 3)
                finally:
                    writer.close()
                    await writer.wait_closed()
                assert await asyncio.to_thread(cancelled.wait, 3)
            finally:
                server.should_exit = True
                await asyncio.wait_for(task, 8)
            assert state.capabilities is None and not state._operations
    asyncio.run(exercise())


def test_startup_secret_rotation_explicit_null_and_revoke():
    from app.api.local_ai_access import start_local_ai, revoke_local_ai
    state = start_local_ai(fastapi_app, Settings())
    first = state.capability
    assert len(bytes.fromhex(first)) == 32
    state = start_local_ai(fastapi_app, Settings(LOCAL_AI_ALLOW_NULL_ORIGIN=True))
    assert state.capability != first
    headers = {**HEADERS, 'Origin': 'null', 'X-DicomVision-AI-Capability': state.capability}
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    assert client.get('/api/v1/ai/capabilities', headers=headers).status_code == 200
    revoke_local_ai(fastapi_app)
    assert client.get('/api/v1/ai/capabilities', headers=headers).status_code == 403


def test_application_lifespan_revokes_before_other_shutdown(monkeypatch):
    from app.services.volume_rendering import gpu_render_process
    monkeypatch.setattr(gpu_render_process, 'start_gpu_render_process_if_enabled', lambda: {})
    shutdown = []
    monkeypatch.setattr(gpu_render_process, 'shutdown_gpu_render_process',
                        lambda: shutdown.append(fastapi_app.state.local_ai.capability))
    with TestClient(fastapi_app):
        assert len(fastapi_app.state.local_ai.capability) == 64
    assert shutdown == [None]


def invalidate_access(kind, state):
    from app.api.local_ai_access import revoke_local_ai, start_local_ai
    if kind == 'revoke':
        revoke_local_ai(fastapi_app)
    elif kind == 'session':
        # Reusing the operator token must not authorize an older request.
        start_local_ai(fastapi_app, Settings(LOCAL_AI_CAPABILITY=TOKEN, LOCAL_AI_ALLOWED_ORIGINS=[ORIGIN]))
    else:
        # Even a replacement with the same generation is not the captured config.
        state.config = replace(state.config, timeout_seconds=state.config.timeout_seconds + 1)


@pytest.mark.parametrize('gap', ['dependency', 'threadpool'])
@pytest.mark.parametrize('change,status', [('revoke', 403), ('session', 403), ('config', 409)])
def test_queued_probe_rejects_invalidated_original_authority_before_invocation(gate, monkeypatch, gap, change, status):
    from app.api.routes import local_ai
    from app.services.workspace_activity import workspace_activity_service
    state, calls = gate
    if gap == 'dependency':
        touch = workspace_activity_service.touch
        def invalidate_on_touch(workspace):
            result = touch(workspace)
            invalidate_access(change, state)
            return result
        monkeypatch.setattr(workspace_activity_service, 'touch', invalidate_on_touch)
    else:
        from app.api import local_ai_disconnect
        dispatch = local_ai_disconnect.run_in_threadpool
        async def invalidate_before_dispatch(function, *args, **kwargs):
            invalidate_access(change, state)
            return await dispatch(function, *args, **kwargs)
        monkeypatch.setattr(local_ai_disconnect, 'run_in_threadpool', invalidate_before_dispatch)
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    response = client.post('/api/v1/ai/probe', headers=HEADERS)
    assert calls == [], 'revoked/replaced requests must never invoke the probe'
    assert response.status_code == status
    assert fastapi_app.state.local_ai.capabilities is None


@pytest.mark.parametrize('gap', ['before_slot', 'after_slot'])
@pytest.mark.parametrize('change,status', [('revoke', 403), ('session', 403), ('config', 409)])
def test_worker_admission_rejects_invalidation_before_spawn(gate, monkeypatch, tmp_path, gap, change, status):
    import sys
    from pathlib import Path
    from app.api.routes import local_ai
    from app.services.local_ai import environment, process
    state, _ = gate
    state.config = replace(state.config, python_path=Path(sys.executable), weights_path=tmp_path)
    monkeypatch.setattr(local_ai, 'probe_environment', environment.probe_environment)
    slot_calls, spawn_calls = [], []
    # Keep the process-wide non-reentrant slot, but do not take the controller's OS lock.
    monkeypatch.setattr(process._Slot, '_acquire_os', lambda _self: slot_calls.append('acquired'))
    if gap == 'before_slot':
        make_environment = process._worker_environment
        def invalidate_before_slot(root):
            result = make_environment(root)
            invalidate_access(change, state)
            return result
        monkeypatch.setattr(process, '_worker_environment', invalidate_before_slot)
    else:
        acquire = process._Slot.acquire
        def invalidate_after_slot(slot):
            acquire(slot)
            invalidate_access(change, state)
        monkeypatch.setattr(process._Slot, 'acquire', invalidate_after_slot)
    def spawn(*_args, **_kwargs):
        spawn_calls.append('spawned')
        raise OSError('fixture worker must not be launched')
    monkeypatch.setattr(process.subprocess, 'Popen', spawn)
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    response = client.post('/api/v1/ai/probe', headers=HEADERS)
    assert spawn_calls == [], 'final 403/409 after spawning is not an admission guard'
    assert slot_calls == ([] if gap == 'before_slot' else ['acquired'])
    assert response.status_code == status
    assert not process._LOCAL_SLOT_LOCK.locked()


@pytest.mark.parametrize('change,status', [('revoke', 403), ('session', 403), ('config', 409)])
@pytest.mark.skipif(os.name == 'nt', reason='uses a Unix process boundary double')
def test_spawn_and_revocation_are_linearized_then_cancel_without_holding_execution_lock(gate, monkeypatch, tmp_path, change, status):
    import io
    import sys
    from pathlib import Path
    from app.api import local_ai_access
    from app.api.routes import local_ai
    from app.services.local_ai import environment, process
    state, _ = gate
    state.config = replace(state.config, python_path=Path(sys.executable), weights_path=tmp_path)
    monkeypatch.setattr(local_ai, 'probe_environment', environment.probe_environment)
    monkeypatch.setattr(process._Slot, '_acquire_os', lambda _self: None)
    attempted, revoked = threading.Event(), threading.Event()
    contended, cancellations, cleanup = [], [], []
    original_lock = local_ai_access._AUTHORIZATION_LOCK

    class ObservedLock:
        def __enter__(self):
            if threading.current_thread().name == 'authorization-revoker':
                acquired = original_lock.acquire(blocking=False)
                contended.append(not acquired)
                attempted.set()
                if not acquired:
                    original_lock.acquire()
            else:
                original_lock.acquire()
        def __exit__(self, *_args):
            original_lock.release()

    monkeypatch.setattr(local_ai_access, '_AUTHORIZATION_LOCK', ObservedLock())
    def invalidate():
        invalidate_access(change, state)
        revoked.set()
    revoker = threading.Thread(target=invalidate, name='authorization-revoker')

    class Child:
        stdout = io.BytesIO()
        stderr = io.BytesIO()
        pid = 12345
        def poll(self):
            return None

    def spawn(*_args, **_kwargs):
        revoker.start()
        assert attempted.wait(3), 'revocation never reached the shared admission lock'
        assert contended[0], 'revocation must not interleave inside process creation'
        assert not revoked.is_set()
        return Child()

    def after_spawn(_self, _on_stage):
        assert revoked.wait(3), 'admission lock must not span execution or cleanup'
        cancellations.append(bool(state._operations) and all(event.is_set() for event in state._operations))

    def clean(_child):
        cleanup.append(process._LOCAL_SLOT_LOCK.locked())

    monkeypatch.setattr(process.subprocess, 'Popen', spawn)
    monkeypatch.setattr(process._Output, 'deliver', after_spawn)
    monkeypatch.setattr(process, '_stop_unix', clean)
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    try:
        response = client.post('/api/v1/ai/probe', headers=HEADERS)
    finally:
        if revoker.ident is not None:
            revoker.join(timeout=3)
    assert not revoker.is_alive()
    assert response.status_code == status
    assert cancellations == [True]
    assert cleanup == [True], 'cancellation cleanup must finish before releasing worker ownership'
    assert not process._LOCAL_SLOT_LOCK.locked()
    assert state._operations == set()


@pytest.mark.parametrize('change,status', [('revoke', 403), ('session', 403), ('config', 409)])
def test_probe_post_await_still_rejects_original_authority_replacement(gate, monkeypatch, change, status):
    from app.api.routes import local_ai
    state, calls = gate
    from app.api import local_ai_disconnect
    dispatch = local_ai_disconnect.run_in_threadpool
    async def invalidate_after_dispatch(function, *args, **kwargs):
        result = await dispatch(function, *args, **kwargs)
        invalidate_access(change, state)
        return result
    monkeypatch.setattr(local_ai_disconnect, 'run_in_threadpool', invalidate_after_dispatch)
    client = TestClient(fastapi_app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1))
    response = client.post('/api/v1/ai/probe', headers=HEADERS)
    assert len(calls) == 1
    assert response.status_code == status
    assert fastapi_app.state.local_ai.capabilities is None

