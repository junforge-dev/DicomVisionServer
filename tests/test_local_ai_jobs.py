import json
import threading
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.api.local_ai_access import LocalAiAccess, revoke_local_ai, start_local_ai
from app.core.config import Settings
from app.models.segmentation import SegmentationValidationError
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewCreateRequest
from app.services.dicom_cache import dicom_cache
from app.services.local_ai.environment import LocalAiCapabilities
from app.services.local_ai.process import WorkerResult, WorkerBusy
from app.services.segmentation.source import capture_source
from app.services.segmentation.store import SegmentationStore
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from tests.support.dicom_phantoms import write_ct_series
from tests.test_local_ai_results import outputs


@pytest.fixture
def setup(tmp_path, monkeypatch):
    from app.services.local_ai import jobs, process
    # Do not compete for the controller's host-wide inference slot. The local
    # non-reentrant lock and supervisor stay real; substitute only OS admission.
    monkeypatch.setattr(process._Slot, '_acquire_os', lambda self: None)
    series_registry.clear()
    dicom_cache.clear()
    write_ct_series(tmp_path / 'ct', np.arange(60).reshape(3, 4, 5))
    registered = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path / 'ct')),
                                             workspace_id='jobs')
    series = series_registry.get(registered.series_id, workspace_id='jobs')
    view = view_registry.create(ViewCreateRequest(seriesId=series.series_id, viewType='MPR'),
                                workspace_id='jobs')
    app = FastAPI()
    state = start_local_ai(app, Settings())
    state.config = replace(state.config, generation=7)
    state.capabilities = LocalAiCapabilities(7, '2.18.0', ('cpu',), ('liver', 'spleen'), True, None)
    access = LocalAiAccess('jobs', state, state.config, state._revision)
    store = SegmentationStore()
    services = []

    def create(worker=None, **kwargs):
        def default_worker(config, *, manifest_path, cancel, on_stage, admission, reservation, monitor):
            with admission():
                assert not cancel.is_set()
            on_stage('running')
            outputs(manifest_path.parent, capture_source(series, phase_id=None))
            on_stage('validating')
            return WorkerResult(0, '')
        service = jobs.LocalAiJobService(app, store=store, worker=worker or default_worker,
                                         scratch_root=tmp_path / 'scratch', **kwargs)
        services.append(service)
        return service

    yield app, access, series, view.view_id, store, create
    for service in services:
        service.shutdown()
    view_registry.delete_workspace('jobs')
    view_registry.delete_workspace('other')
    series_registry.clear()
    dicom_cache.clear()


def request_for(series, view_id):
    from app.schemas.local_ai import LocalAiStartRequest
    snapshot = capture_source(series, phase_id=series.series_id if series.is_virtual else None)
    return LocalAiStartRequest(view_id=view_id, series_id=snapshot.key.series_id,
                              phase_id=snapshot.key.phase_id, data_revision=snapshot.key.data_revision,
                              organs=['liver', 'spleen'], device='cpu', config_generation=7)


def submission_for(service, access, series, view_id, submission_id='submission-1'):
    return request_for(series, view_id).model_copy(update=dict(
        submission_id=submission_id, submission_epoch=service.target(access, view_id)['submission_epoch']))


@pytest.mark.parametrize('replacement', ['config', 'revision', 'state'])
@pytest.mark.parametrize('prepare_again', [False, True])
def test_task7_fix2_unrecorded_submission_keeps_issuing_authority(setup, monkeypatch, replacement, prepare_again):
    from app.api.local_ai_access import local_ai_access_guard
    app, original, series, view_id, store, create = setup
    service = create()
    request = submission_for(service, original, series, view_id)
    assert not service._submissions and not service._jobs  # Start was lost before arrival.
    state = original._state
    capabilities = state.capabilities
    if replacement == 'state':
        state = start_local_ai(app, Settings())
        state.config = original._config
    else:
        # Both setters invalidate the grant, even without a generation change.
        state.config = replace(state.config) if replacement == 'config' else state.config
    state.capabilities = capabilities
    current = LocalAiAccess(original.workspace_id, state, state.config, state._revision)
    assert current._config.generation == request.config_generation
    with local_ai_access_guard(app, current):
        pass
    with pytest.raises(HTTPException):
        with local_ai_access_guard(app, original):
            pass
    fresh = service.target(current, view_id) if prepare_again else None
    reached = []
    def admission_boundary(*args):
        reached.append(True)
        raise HTTPException(418, 'unexpected-new-admission')
    with monkeypatch.context() as patch:
        patch.setattr(service, '_start_new', admission_boundary)
        with pytest.raises(HTTPException) as denied:
            service.start(current, request)
    assert denied.value.status_code in (403, 409)
    assert not reached and not service._submissions and not service._jobs
    fresh = fresh or service.target(current, view_id)
    assert fresh['submission_epoch'] != request.submission_epoch
    new_request = request.model_copy(update={'submission_epoch': fresh['submission_epoch']})
    job = wait_job(service, current, service.start(current, new_request).id)
    assert service.start(current, new_request).id == job.id
    assert len(service._jobs) == 1


def test_task7_fix2_unrecorded_retry_under_unchanged_authority_admits_once(setup):
    app, original, series, view_id, store, create = setup
    service = create()
    request = submission_for(service, original, series, view_id)
    current = LocalAiAccess(original.workspace_id, original._state, original._config, original._revision)
    assert current is not original
    assert not service._submissions
    assert service.target(current, view_id)['submission_epoch'] == request.submission_epoch
    job = wait_job(service, current, service.start(current, request).id)
    assert service.start(current, request).id == job.id
    assert len(service._jobs) == 1


def test_task7_submission_replay_returns_original_and_rejects_mismatch(setup):
    app, access, series, view_id, store, create = setup
    service = create()
    request = submission_for(service, access, series, view_id)
    job = wait_job(service, access, service.start(access, request).id)
    assert service.start(access, request).id == job.id
    assert len(service._jobs) == 1
    with pytest.raises(HTTPException) as mismatch:
        service.start(access, request.model_copy(update={'organs': ['liver']}))
    assert (mismatch.value.status_code, mismatch.value.detail) == (409, 'idempotency-conflict')
    # A fresh renderer grant cannot revive the original revoked authority.
    revoke_local_ai(app)
    with pytest.raises(HTTPException):
        service.start(access, request)


def test_task7_submission_never_admitted_retry_and_epoch_guard(setup, monkeypatch):
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    service = create()
    request = submission_for(service, access, series, view_id)
    original = jobs.reserve_worker
    def busy(*args, **kwargs):
        raise WorkerBusy('busy')
    monkeypatch.setattr(jobs, 'reserve_worker', busy)
    with pytest.raises(WorkerBusy):
        service.start(access, request)
    with pytest.raises(HTTPException) as mismatch:
        service.start(access, request.model_copy(update={'device': 'auto'}))
    assert mismatch.value.detail == 'idempotency-conflict'
    monkeypatch.setattr(jobs, 'reserve_worker', original)
    job = wait_job(service, access, service.start(access, request).id)
    assert service.start(access, request).id == job.id
    assert len(service._jobs) == 1
    service.release(access.workspace_id)
    service._complete_release(access.workspace_id, service._epochs[access.workspace_id])
    with pytest.raises(HTTPException) as stale:
        service.start(access, request)
    assert stale.value.detail == 'workspace-released'


def test_withdraw_is_idempotent_and_late_start_cannot_create_a_worker(setup):
    _, access, series, view_id, _, create = setup
    svc = create(max_retained_jobs=1)
    request = submission_for(svc, access, series, view_id)
    assert svc.withdraw(access, request) and svc.withdraw(access, request)
    with pytest.raises(HTTPException, match='submission-withdrawn'):
        svc.start(access, request)
    with pytest.raises(HTTPException, match='idempotency-conflict'):
        svc.withdraw(access, request.model_copy(update={'organs':['liver']}))
    with pytest.raises(HTTPException, match='workspace-released'):
        svc.withdraw(access, request.model_copy(update={'submission_epoch':'another-epoch'}))
    with pytest.raises(HTTPException, match='job-retention-limit'):
        svc.withdraw(access, request.model_copy(update={'submission_id':'other'}))
    assert not svc._jobs


def test_withdraw_receipt_distinguishes_tombstone_from_worker_exit_and_clean_scratch(setup):
    app, access, series, view_id, _, create = setup
    running, finish = threading.Event(), threading.Event()

    def worker(config, **kwargs):
        running.set()
        assert finish.wait(5)
        return WorkerResult(0, '')

    svc = create(worker)
    client, headers = api_client(app, access, svc)
    url = '/api/v1/ai/submissions/withdraw?receipt=true'
    command = submission_for(svc, access, series, view_id)
    def withdraw(cmd):
        response = client.post(url, headers=headers, json=cmd.model_dump())
        assert response.status_code == 200
        return response.json()

    absent = command.model_copy(update={'submission_id':'never-started'})
    tombstone = dict(submission_id=absent.submission_id, job_id=None, settled=True)
    assert withdraw(absent) == withdraw(absent) == tombstone
    with pytest.raises(HTTPException, match='submission-withdrawn'):
        svc.start(access, absent)
    try:
        job = svc.start(access, command)
        assert running.wait(5)
        active = dict(submission_id=command.submission_id, job_id=job.id, settled=False)
        assert withdraw(command) == active
        assert svc._jobs[job.id].cancel.is_set()
    finally:
        finish.set()
    entry = svc._jobs[job.id]
    entry.thread.join(5)
    assert not entry.thread.is_alive()
    with svc._lock:
        for flag in ('cleanup_pending', 'quarantined'):
            setattr(entry, flag, True)
            assert svc.withdraw(access, command, receipt=True) == active
            setattr(entry, flag, False)
    assert withdraw(command) == {**active, 'settled':True}


def test_withdraw_after_lost_start_receipt_cancels_only_an_exact_command(setup):
    _, access, series, view_id, _, create = setup
    svc = create()
    request = submission_for(svc, access, series, view_id)
    completed = wait_job(svc, access, svc.start(access, request).id)
    assert completed.state == 'ready'
    with pytest.raises(HTTPException, match='idempotency-conflict'):
        svc.withdraw(access, request.model_copy(update={'organs':['liver']}))
    assert svc.get(access, completed.id).state == 'ready'
    assert svc.withdraw(access, request)
    assert svc.get(access, completed.id).state == 'cancelled'
    with pytest.raises(HTTPException, match='submission-withdrawn'):
        svc.start(access, request)


def test_withdrawal_requires_workspace_authority_and_the_issued_epoch(setup):
    app, access, series, view_id, _, create = setup
    svc = create()
    request = submission_for(svc, access, series, view_id)
    client, headers = api_client(app, access, svc)
    url, body = '/api/v1/ai/submissions/withdraw', request.model_dump()
    assert client.post(url, json=body).status_code == 403
    assert client.post(url, headers={**headers, 'X-DicomVision-Workspace-Id':'other'}, json=body).status_code == 409
    assert client.post(url, headers=headers, json={**body,'submission_id':None,'submission_epoch':None}).status_code == 422
    assert not svc._submissions
    reply = client.post(url, headers=headers, json=body)
    assert reply.json() is True and reply.headers['cache-control'] == 'no-store'
    assert client.post('/api/v1/ai/jobs', headers=headers, json=body).json()['detail'] == 'submission-withdrawn'
    assert not svc._jobs


@pytest.mark.parametrize('live_state', ['clear', 'pending', 'quarantined'])
def test_task7_cleanup_status_preserves_history_and_reports_live_ownership(setup, monkeypatch, live_state):
    from app.services.local_ai.process import WorkerCleanupError
    app, access, series, view_id, store, create = setup
    service = create()
    client, headers = api_client(app, access, service)
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    entry = service._jobs[job.id]
    service._set(entry, 'failed', error='cleanup-failed', expires_at=None)
    entry.cleanup_pending = True
    original = service._remove_scratch
    def remove(item):
        if live_state != 'clear':
            raise WorkerCleanupError('job_cleanup_failed')
        original(item)
    monkeypatch.setattr(service, '_remove_scratch', remove)
    entry.quarantined = live_state == 'quarantined'
    try:
        reply = client.post('/api/v1/ai/jobs/' + job.id + '/discard', headers=headers)
        assert reply.status_code == 200
        response = reply.json()
        assert response['state'] == 'failed'
        assert response['error'] == 'cleanup-failed'
        assert response['cleanup_state'] == live_state
        if live_state == 'clear':
            assert entry.root is None and entry.source is None
        else:
            with pytest.raises(HTTPException) as blocked:
                service.start(access, request_for(series, view_id))
            assert blocked.value.detail == 'cleanup-pending'
    finally:
        entry.quarantined = False
        monkeypatch.setattr(service, '_remove_scratch', original)


def test_task7_submission_concurrent_replay_has_one_admission(setup):
    from concurrent.futures import ThreadPoolExecutor
    app, access, series, view_id, store, create = setup
    finish = threading.Event()
    calls = []
    def worker(*args, **kwargs):
        calls.append(1)
        assert finish.wait(5)
        return WorkerResult(1, 'inference_failed')
    service = create(worker)
    request = submission_for(service, access, series, view_id)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(service.start, access, request) for _ in range(2)]
            jobs = [future.result(timeout=5) for future in futures]
        assert jobs[0].id == jobs[1].id
        assert len(service._jobs) == 1
    finally:
        finish.set()
    wait_job(service, access, jobs[0].id)
    assert calls == [1]


def test_task7_submission_bounded_ledger_never_evicts_replay_identity(setup):
    app, access, series, view_id, store, create = setup
    service = create(max_retained_jobs=1)
    request = submission_for(service, access, series, view_id)
    job = wait_job(service, access, service.start(access, request).id)
    service.discard(access, job.id)
    with pytest.raises(HTTPException) as full:
        service.start(access, request.model_copy(update={'submission_id': 'other'}))
    assert full.value.detail == 'job-retention-limit'
    assert service.start(access, request).id == job.id
    assert len(service._submissions) == len(service._jobs) == 1


def test_task7_submission_replay_cannot_revive_replaced_source(setup):
    app, access, series, view_id, store, create = setup
    service = create()
    request = submission_for(service, access, series, view_id)
    job = wait_job(service, access, service.start(access, request).id)
    series_registry.load_folder(LoadFolderRequest(folderPath=series.folder_path), workspace_id='jobs')
    with pytest.raises(HTTPException) as replaced:
        service.start(access, request)
    assert replaced.value.detail == 'source-not-current'
    assert len(service._jobs) == 1
    assert not store.list(job.source_key).masks


def test_task7_submission_http_security_schema_and_lost_response(setup):
    app, access, series, view_id, store, create = setup
    service = create()
    client, headers = api_client(app, access, service)
    target = client.get('/api/v1/ai/targets/' + view_id, headers=headers).json()
    body = request_for(series, view_id).model_dump()
    body.update(submission_id='http-1', submission_epoch=target['submission_epoch'])
    for changed in ({'Host': 'evil.test:8000'}, {'Origin': 'null'}, {'X-DicomVision-AI-Capability': 'bad'}):
        assert client.post('/api/v1/ai/jobs', json=body, headers={**headers, **changed}).status_code == 403
    assert not service._jobs
    for invalid in ({'submission_epoch': None}, {'submission_id': None},
                    {'submission_id': 'x' * 129}, {'submission_id': 'white space'}):
        assert client.post('/api/v1/ai/jobs', json={**body, **invalid}, headers=headers).status_code == 422
    first = client.post('/api/v1/ai/jobs', json=body, headers=headers)
    assert first.status_code == 202
    job = wait_job(service, access, first.json()['id'])
    replay = client.post('/api/v1/ai/jobs', json=body, headers=headers)
    assert replay.status_code == 202 and replay.json()['id'] == job.id
    assert replay.json()['cleanup_state'] == 'clear'
    assert replay.headers['cache-control'] == 'no-store'
    assert len(service._jobs) == 1
    mismatch = client.post('/api/v1/ai/jobs', json={**body, 'organs': ['liver']}, headers=headers)
    assert mismatch.status_code == 409 and mismatch.json()['detail'] == 'idempotency-conflict'
    foreign = client.post('/api/v1/ai/jobs', json=body, headers={**headers, 'X-DicomVision-Workspace-Id': 'foreign'})
    assert foreign.status_code == 409 and foreign.json()['detail'] == 'workspace-released'


def wait_job(service, access, job_id):
    # Events, not polling sleeps; join is explicitly outside the host auth lock.
    service._jobs[job_id].thread.join(timeout=5)
    assert not service._jobs[job_id].thread.is_alive()
    return service.get(access, job_id)


def apply(service, access, job, view_id, **kwargs):
    return service.apply(access, job.id, view_id=view_id,
                         expected_source_revision=job.source_key.data_revision,
                         expected_collection_revision=kwargs.get('revision', 0),
                         idempotency_key=kwargs.get('key', 'apply-1'))


def test_real_stage_order_and_ready_apply(setup):
    app, access, series, view_id, store, create = setup
    service = create()
    job = service.start(access, request_for(series, view_id))
    job = wait_job(service, access, job.id)
    assert job.state == 'ready'
    assert tuple(service._jobs[job.id].history) == ('queued', 'preparing', 'running', 'validating', 'ready')
    assert job.expires_at is not None
    transaction = apply(service, access, job, view_id)
    assert len(transaction.changes) == 2
    assert service.get(access, job.id).state == 'applied'
    assert len(store.list(job.source_key).masks) == 2
    assert not list(service.scratch_root.iterdir())


@pytest.mark.parametrize('empty', [False, True])
def test_renal_job_publishes_individual_lesions_only_after_apply(setup, empty):
    from app.schemas.local_ai import LocalAiStartRequest
    from app.services.segmentation.nrrd import NrrdVolume, write_nrrd
    from tests.test_local_ai_results import LIMITS
    app, access, series, view_id, store, create = setup
    sides = ['kidney_cyst_left', 'kidney_cyst_right']
    access._state.capabilities = replace(access._state.capabilities, organs=tuple(sides))
    snapshot = capture_source(series, phase_id=None)
    def worker(config, *, manifest_path, **kwargs):
        root = manifest_path.parent
        assert json.loads(manifest_path.read_text())['organs'] == sides
        outputs(root, snapshot, sides)
        for i, organ in enumerate(sides):
            grid = np.zeros(snapshot.hu_zyx.shape, np.uint8)
            if not empty and not i:
                grid[0, 0, 0] = grid[1, 1, 1] = grid[2, 3, 4] = 1
            write_nrrd(root / (organ + '.nrrd'), NrrdVolume(grid, snapshot.ijk_to_lps, {}), limits=LIMITS)
        return WorkerResult(0, '')
    service = create(worker)
    params = request_for(series, view_id).model_dump() | dict(analysis_kind='renal_cysts', organs=sides)
    job = wait_job(service, access, service.start(access, LocalAiStartRequest(**params)).id)
    assert job.state == 'ready', job.error
    assert not store.list(job.source_key).masks
    lesions = job.result_summary.renal_lesions
    if empty:
        assert list(lesions) == []
        with pytest.raises(HTTPException, match='no-renal-lesions'):
            apply(service, access, job, view_id)
        assert not store.list(job.source_key).masks
        assert service.discard(access, job.id).state == 'discarded'
    else:
        assert [(m.side, m.number, m.voxel_count) for m in lesions] == [('left', 1, 2), ('left', 2, 1)]
        expected = (snapshot.ijk_to_lps @ [.5, .5, .5, 1])[:3]
        np.testing.assert_allclose(lesions[0].center_lps_mm, expected)
        apply(service, access, job, view_id)
        masks = store.list(job.source_key).masks
        assert [m.id for m in masks] == [r.mask_id for r in lesions]
        assert len(apply(service, access, job, view_id).changes) == 2
        assert len(store.list(job.source_key).masks) == 2


def test_renal_job_requires_both_sides_without_unrelated_labels(setup):
    from pydantic import ValidationError
    from app.schemas.local_ai import LocalAiStartRequest
    _, _, series, view_id, _, _ = setup
    params = request_for(series, view_id).model_dump() | dict(analysis_kind='renal_cysts')
    for organs in (['kidney_cyst_right'], ['kidney_cyst_left','kidney_cyst_right','liver']):
        with pytest.raises(ValidationError):
            LocalAiStartRequest(**(params | dict(organs=organs)))
    assert LocalAiStartRequest(**(params | dict(organs=['kidney_cyst_right', 'kidney_cyst_left']))).analysis_kind == 'renal_cysts'


def test_totalseg_worker_receives_air_only_for_calibrated_source_padding(setup, monkeypatch):
    from app.services.local_ai import jobs
    from app.services.segmentation.nrrd import read_nrrd
    _, access, series, view_id, _, create = setup
    snapshot = capture_source(series, phase_id=None)
    value = float(snapshot.hu_zyx[1, 0, 0])
    snapshot = replace(snapshot, padding_hu_ranges=(None, (value, value), None))
    monkeypatch.setattr(jobs, 'capture_source', lambda *a, **kw: snapshot)
    exchanged = []
    def worker(config, *, manifest_path, **kwargs):
        exchanged.append(read_nrrd(manifest_path.parent / 'source.nrrd', limits=jobs.LIMITS).data)
        return WorkerResult(1, 'model_unavailable')
    service = create(worker)
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    assert job.state == 'failed' and job.error == 'model_unavailable'
    expected = snapshot.hu_zyx.copy()
    expected[1, 0, 0] = -1024
    np.testing.assert_array_equal(exchanged[0], expected)
    assert snapshot.hu_zyx[1, 0, 0] == value


def test_cancel_completion_race_never_publishes(setup):
    app, access, series, view_id, store, create = setup
    completed, finish = threading.Event(), threading.Event()

    def worker(config, *, manifest_path, on_stage, **kwargs):
        on_stage('running')
        outputs(manifest_path.parent, capture_source(series, phase_id=None))
        completed.set()
        assert finish.wait(5)
        return WorkerResult(0, '')

    service = create(worker)
    job = service.start(access, request_for(series, view_id))
    assert completed.wait(5)
    service.cancel(access, job.id)
    finish.set()
    job = wait_job(service, access, job.id)
    assert job.state == 'cancelled'
    assert not store.list(job.source_key).masks
    assert not list(service.scratch_root.iterdir())


def test_changed_phase_waits_but_replaced_source_fails(setup, tmp_path):
    app, access, series, view_id, store, create = setup
    service = create()
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    write_ct_series(tmp_path / 'other', np.ones((3, 4, 5)))
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path / 'other')), workspace_id='jobs')
    other = view_registry.create(ViewCreateRequest(seriesId=loaded.series_id, viewType='AX'), workspace_id='jobs')
    with pytest.raises((HTTPException, SegmentationValidationError)):
        apply(service, access, job, other.view_id)
    assert service.get(access, job.id).state == 'ready'
    series_registry.load_folder(LoadFolderRequest(folderPath=series.folder_path), workspace_id='jobs')
    with pytest.raises((HTTPException, SegmentationValidationError)):
        apply(service, access, job, view_id)
    assert service.get(access, job.id).state == 'failed'
    assert not store.list(job.source_key).masks
    assert not list(service.scratch_root.iterdir())


def test_workspace_release_invalidates_results(setup):
    app, access, series, view_id, store, create = setup
    service = create()
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    service.release('jobs')
    assert service.get(access, job.id).state == 'cancelled'
    with pytest.raises(HTTPException):
        apply(service, access, job, view_id)
    with pytest.raises(HTTPException):
        service.start(access, request_for(series, view_id))
    assert not store.list(job.source_key).masks
    assert not list(service.scratch_root.iterdir())


def test_apply_is_idempotent_and_appends(setup):
    app, access, series, view_id, store, create = setup
    service = create()
    first = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    transaction = apply(service, access, first, view_id)
    assert apply(service, access, first, view_id) is transaction
    with pytest.raises(HTTPException):
        apply(service, access, first, view_id, key='different')
    old = store.list(first.source_key)
    second = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    with pytest.raises(SegmentationValidationError):
        apply(service, access, second, view_id, key='second')
    assert store.list(first.source_key) == old
    apply(service, access, second, view_id, revision=old.revision, key='second')
    assert store.list(first.source_key).masks[:2] == old.masks
    assert len(store.list(first.source_key).masks) == 4


def test_busy_rejects_before_capture_and_windows_slot_stays_on_owner_thread(setup, monkeypatch):
    from app.services.local_ai import jobs, process
    app, access, series, view_id, store, create = setup
    entered, finish = threading.Event(), threading.Event()
    owners, releases = [], []
    original_close = process._Slot.close

    def acquire_os(slot):
        owners.append(threading.get_ident())

    def close(slot):
        releases.append(threading.get_ident())
        assert releases[-1] == owners[-1], 'Windows mutex release must be on its owning thread'
        original_close(slot)

    def worker(config, *, reservation, **kwargs):
        assert threading.get_ident() == owners[-1]
        entered.set()
        assert finish.wait(5)
        return WorkerResult(1, 'inference_failed')

    monkeypatch.setattr(process._Slot, '_acquire_os', acquire_os)
    monkeypatch.setattr(process._Slot, 'close', close)
    service = create(worker)
    request = request_for(series, view_id)
    job = service.start(access, request)
    assert entered.wait(5)
    monkeypatch.setattr(jobs, 'capture_source', lambda *a, **k: pytest.fail('busy must precede capture'))
    with pytest.raises(WorkerBusy):
        service.start(access, request)
    finish.set()
    wait_job(service, access, job.id)
    assert owners == releases
    assert owners[0] != threading.get_ident()


@pytest.mark.parametrize('invalidation', ['revoke', 'config', 'state'])
def test_original_grant_survives_background_queue(setup, monkeypatch, invalidation):
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    called = []
    original = jobs.reserve_worker

    def invalidate(*args, **kwargs):
        if invalidation == 'revoke':
            revoke_local_ai(app)
        elif invalidation == 'config':
            access._state.config = replace(access._config)
        else:
            start_local_ai(app, Settings())
        return original(*args, **kwargs)

    monkeypatch.setattr(jobs, 'reserve_worker', invalidate)
    monkeypatch.setattr(jobs, 'capture_source', lambda *a, **k: called.append('capture'))
    service = create()
    with pytest.raises(HTTPException):
        service.start(access, request_for(series, view_id))
    assert called == []


def test_ready_expires_after_thirty_minutes_and_retention_is_bounded(setup):
    app, access, series, view_id, store, create = setup
    now = [1000.0]
    service = create(clock=lambda: now[0], max_retained_jobs=2)
    request = request_for(series, view_id)
    first = wait_job(service, access, service.start(access, request).id)
    now[0] += 1801
    assert service.get(access, first.id).state == 'discarded'
    assert not list(service.scratch_root.iterdir())
    for _ in range(3):
        job = wait_job(service, access, service.start(access, request).id)
        service.discard(access, job.id)
    with pytest.raises(HTTPException) as exc:
        service.get(access, first.id)
    assert exc.value.status_code == 404


def test_real_supervisor_consumes_reservation_once_on_owner_thread(tmp_path, monkeypatch):
    from app.services.local_ai import process
    monkeypatch.setattr(process._Slot, '_acquire_os', lambda self: None)
    with process.reserve_worker() as reservation:
        errors = []
        def foreign():
            for operation in (reservation.consume, reservation.close):
                try:
                    operation()
                except RuntimeError as exc:
                    errors.append(str(exc))
        thread = threading.Thread(target=foreign)
        thread.start()
        thread.join(5)
        assert errors == ['reservation_thread_mismatch', 'reservation_thread_mismatch']
        result = process._run_command([sys.executable, '-I', '-B', '-c', 'print("ok")'],
            cancel=threading.Event(), on_stage=lambda stage: None, timeout=5,
            cwd=tmp_path, env=process._worker_environment(tmp_path), reservation=reservation)
        assert result.returncode == 0
        assert process._LOCAL_SLOT_LOCK.locked(), 'ownership lasts through caller validation/cleanup'
        with pytest.raises(RuntimeError, match='reservation_consumed'):
            reservation.consume()
    assert not process._LOCAL_SLOT_LOCK.locked()


def test_real_supervisor_budget_failure_terminates_before_slot_release(tmp_path, monkeypatch):
    from app.services.local_ai import process
    monkeypatch.setattr(process._Slot, '_acquire_os', lambda self: None)
    marker = tmp_path / 'over-budget'
    checks = []
    def monitor():
        checks.append(True)
        if marker.exists():
            raise SegmentationValidationError('job-byte-limit', 'job byte limit')
    with process.reserve_worker() as reservation:
        with pytest.raises(SegmentationValidationError):
            process._run_command([sys.executable, '-I', '-B', '-c',
                'from pathlib import Path; import time; Path("over-budget").write_bytes(b"x"*100); time.sleep(30)'],
                cancel=threading.Event(), on_stage=lambda stage: None, timeout=5,
                cwd=tmp_path, env=process._worker_environment(tmp_path), reservation=reservation, monitor=monitor)
        assert process._LOCAL_SLOT_LOCK.locked()
    assert len(checks) >= 2
    assert not process._LOCAL_SLOT_LOCK.locked()


def api_client(app, access, service):
    from app.api.routes.local_ai import router
    app.include_router(router, prefix='/api/v1')
    app.state.local_ai_jobs = service
    access._state.origins = frozenset({'http://localhost:5173'})
    headers = {'Origin': 'http://localhost:5173', 'X-DicomVision-AI-Capability': access._state.capability,
               'X-DicomVision-Workspace-Id': access.workspace_id}
    return TestClient(app, base_url='http://127.0.0.1:8000', client=('127.0.0.1', 1)), headers


def test_protected_metadata_targets_jobs_and_apply_api(setup):
    app, access, series, view_id, store, create = setup
    service = create()
    client, headers = api_client(app, access, service)
    target_url = '/api/v1/ai/targets/' + view_id
    assert client.get(target_url).status_code == 403
    response = client.get(target_url, headers=headers)
    assert response.status_code == 200
    target = response.json()
    assert target['eligible'] is True
    request = request_for(series, view_id)
    assert target['source_key']['data_revision'] == request.data_revision
    assert 'dataVersion' not in response.text
    response = client.post('/api/v1/ai/jobs', headers=headers, json=request.model_dump())
    assert response.status_code == 202
    job_id = response.json()['id']
    job = wait_job(service, access, job_id)
    url = '/api/v1/ai/jobs/' + job_id
    response = client.get(url, headers=headers)
    assert response.json()['state'] == 'ready'
    foreign = {**headers, 'X-DicomVision-Workspace-Id': 'foreign'}
    assert client.get(url, headers=foreign).status_code == 404
    assert client.get(target_url, headers=foreign).status_code == 404
    body = dict(view_id=view_id, expected_source_revision=job.source_key.data_revision,
                expected_collection_revision=0, idempotency_key='api-apply')
    response = client.post(url + '/apply', headers=headers, json=body)
    assert response.status_code == 200
    assert set(response.json()) == {'id', 'source_key', 'mask_ids'}
    assert len(response.json()['mask_ids']) == 2
    assert response.headers['cache-control'] == 'no-store'
    for forbidden in ('hu_zyx', 'voxels_zyx', 'source_leases', 'python_path', 'weights_path', 'folder_path', '_config'):
        assert forbidden not in response.text
        assert forbidden not in json.dumps(app.openapi())
    view_registry.delete(view_id, workspace_id='jobs')
    assert client.get(target_url, headers=headers).status_code == 404


def test_workspace_teardown_invalidates_jobs_before_closing_views(setup, monkeypatch):
    from app.services.workspace_activity import workspace_activity_service
    from app.services.viewer_service import viewer_service
    app, access, series, view_id, store, create = setup
    service = create()
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    observed = []
    original = viewer_service.close_view_by_id
    def close(*args, **kwargs):
        observed.append(service.get(access, job.id).state)
        with pytest.raises(HTTPException, match='workspace-released'):
            service.start(access, request_for(series, view_id))
        return original(*args, **kwargs)
    monkeypatch.setattr(viewer_service, 'close_view_by_id', close)
    workspace_activity_service.release('jobs')
    assert observed == ['cancelled']
    assert not list(service.scratch_root.iterdir())


def test_apply_scratch_failure_preserves_existing_masks(setup, monkeypatch):
    from app.services.local_ai import jobs
    from app.services.local_ai.process import WorkerCleanupError
    app, access, series, view_id, store, create = setup
    service = create()
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    before = store.list(job.source_key)
    original = jobs.shutil.rmtree
    def fail(*args, **kwargs):
        raise OSError('disk failure /private/path')
    with monkeypatch.context() as patch:
        patch.setattr(jobs.shutil, 'rmtree', fail)
        with pytest.raises(WorkerCleanupError):
            apply(service, access, job, view_id)
        assert store.list(job.source_key) == before
    apply(service, access, job, view_id)
    assert len(store.list(job.source_key).masks) == 2


@pytest.mark.parametrize('cancelled', [False, True])
def test_process_quarantine_retains_source_and_scratch(setup, cancelled):
    from app.services.local_ai.process import WorkerCleanupError
    app, access, series, view_id, store, create = setup
    def worker(*args, **kwargs):
        if cancelled:
            kwargs['cancel'].set()
        raise WorkerCleanupError('process_tree_cleanup_failed')
    service = create(worker)
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    entry = service._jobs[job.id]
    try:
        assert job.state == 'failed'
        assert job.error == 'cleanup-failed'
        assert entry.root is not None and entry.root.exists()
        assert entry.source is not None, 'uncertain live process must retain its source lease'
        with pytest.raises(WorkerCleanupError):
            service.release('jobs')
    finally:
        # Synthetic worker never launched a process; explicitly resolve only
        # this fixture's uncertainty so its normal teardown can finish.
        entry.quarantined = False


@pytest.mark.parametrize('mutation', ['view', 'series'])
def test_publication_blocks_mutation_but_not_normal_registry_reads(setup, monkeypatch, mutation):
    app, access, series, view_id, store, create = setup
    service = create()
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    publishing, finish, read_done = threading.Event(), threading.Event(), threading.Event()
    mutation_attempted, mutation_done = threading.Event(), threading.Event()
    errors = []
    original = store.publish
    def publish(*args, **kwargs):
        publishing.set()
        assert finish.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(store, 'publish', publish)
    def application():
        try:
            apply(service, access, job, view_id)
        except BaseException as exc:
            errors.append(exc)
    def read():
        try:
            series_registry.get(series.series_id, workspace_id='jobs')
            view_registry.get(view_id, workspace_id='jobs')
            read_done.set()
        except HTTPException:
            pass  # On RED the lookup unblocks only after deletion wins.
    # Observe real lock contention, not a sleeps-only race assertion.
    registry = view_registry if mutation == 'view' else series_registry
    lock_name = '_publication_lock'
    underlying = getattr(registry, lock_name)
    class ObservedLock:
        def __enter__(self):
            if threading.current_thread().name == 'view-deleter' and not mutation_attempted.is_set():
                acquired = underlying.acquire(blocking=False)
                if acquired:
                    underlying.release()
                assert not acquired, 'delete must contend with atomic publication'
                mutation_attempted.set()
            underlying.acquire()
            return self
        def __exit__(self, *args):
            underlying.release()
    monkeypatch.setattr(registry, lock_name, ObservedLock())
    def mutate():
        if mutation == 'view':
            view_registry.delete(view_id, workspace_id='jobs')
        else:
            series_registry.clear(workspace_id='jobs')
        mutation_done.set()
    applying = threading.Thread(target=application)
    reading = threading.Thread(target=read)
    deleting = threading.Thread(target=mutate, name='view-deleter')
    try:
        applying.start()
        assert publishing.wait(5)
        deleting.start()
        assert mutation_attempted.wait(5)
        assert not mutation_done.is_set()
        reading.start()
        assert read_done.wait(1), 'AI publication must not hold normal rendering registry locks'
    finally:
        finish.set()
        for thread in (applying, reading, deleting):
            if thread.ident is not None:
                thread.join(5)
                assert not thread.is_alive()
    assert not errors
    assert mutation_done.is_set()
    assert len(store.list(job.source_key).masks) == 2


def test_source_replace_between_validation_and_publish_fails_atomically(setup, monkeypatch):
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    service = create()
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    original = jobs.assert_source_current
    def replace_after_hash(snapshot, current):
        original(snapshot, current)
        series_registry.load_folder(LoadFolderRequest(folderPath=series.folder_path), workspace_id='jobs')
    monkeypatch.setattr(jobs, 'assert_source_current', replace_after_hash)
    with pytest.raises(HTTPException):
        apply(service, access, job, view_id)
    assert not store.list(job.source_key).masks
    assert service.get(access, job.id).state == 'failed'


def test_lifespan_joins_ai_before_vtk_shutdown(monkeypatch):
    from app.main import fastapi_app
    from app.services.local_ai.jobs import LocalAiJobService
    from app.services.volume_rendering import gpu_render_process
    calls = []
    original = LocalAiJobService.shutdown
    def shutdown(service):
        assert service.app.state.local_ai.capability is None
        calls.append('ai-joined')
        original(service)
    monkeypatch.setattr(LocalAiJobService, 'shutdown', shutdown)
    monkeypatch.setattr(gpu_render_process, 'start_gpu_render_process_if_enabled', lambda: {})
    monkeypatch.setattr(gpu_render_process, 'shutdown_gpu_render_process', lambda: calls.append('vtk'))
    with TestClient(fastapi_app):
        pass
    assert calls == ['ai-joined', 'vtk']


def test_real_registered_four_d_phase_is_not_index_or_display_revision(setup, tmp_path):
    import pydicom
    from pydicom.uid import generate_uid
    app, access, series, view_id, store, create = setup
    root = tmp_path / '4d'
    phantom = write_ct_series(root, np.arange(60).reshape(3, 4, 5))
    for path in phantom.paths:
        ds = pydicom.dcmread(path)
        ds.TemporalPositionIdentifier = 1
        ds.save_as(path, enforce_file_format=True)
        ds.TemporalPositionIdentifier = 2
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        ds.PixelData = (ds.pixel_array + 100).astype(np.int16).tobytes()
        ds.save_as(root / ('second-' + path.name), enforce_file_format=True)
    registered = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)), workspace_id='jobs')
    phases = sorted((s for s in series_registry.list_all(workspace_id='jobs')
                     if s.is_virtual and s.source_series_id == registered.series_id),
                    key=lambda s: s.four_d_phase_sort_value)
    assert len(phases) == 2, (registered.series_id, [(s.series_id, s.source_series_id, len(s.instances))
                                                   for s in series_registry.list_all(workspace_id='jobs')])
    views = [view_registry.create(ViewCreateRequest(seriesId=s.series_id, viewType='AX'), workspace_id='jobs')
             for s in phases]
    def worker(config, *, manifest_path, on_stage, **kwargs):
        on_stage('running')
        outputs(manifest_path.parent, capture_source(phases[0], phase_id=phases[0].series_id))
        return WorkerResult(0, '')
    service = create(worker)
    target = service.target(access, views[0].view_id)
    assert target['source_key'].phase_id == phases[0].series_id
    request = request_for(phases[0], views[0].view_id)
    job = wait_job(service, access, service.start(access, request).id)
    with pytest.raises(HTTPException):
        apply(service, access, job, views[1].view_id)
    assert service.get(access, job.id).state == 'ready'
    phases[0].volume_cache_key = 'display-rotation-and-numeric-dataVersion-changed'
    series_registry.ensure_four_d_phase_series(registered.series_id, workspace_id='jobs')
    assert service.target(access, views[0].view_id)['source_key'] == job.source_key
    assert len(apply(service, access, job, views[0].view_id).changes) == 2


@pytest.mark.parametrize('stage', ['write', 'validate', 'worker'])
def test_job_failures_are_redacted_clean_and_do_not_modify_masks(setup, monkeypatch, stage):
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    service = create()
    first = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    apply(service, access, first, view_id)
    before = store.list(first.source_key)
    def fail(*args, **kwargs):
        if stage == 'write':
            (args[0].parent / '.nrrd-partial').write_bytes(b'partial source write')
        raise OSError('patient-name /private/source capability-secret')
    if stage == 'write':
        monkeypatch.setattr(jobs, 'write_nrrd', fail)
    elif stage == 'validate':
        monkeypatch.setattr(jobs, 'validate_results', fail)
    else:
        service.worker = fail
    second = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    assert second.state == 'failed'
    assert second.error == 'job-failed'
    assert store.list(first.source_key) == before
    assert not list(service.scratch_root.iterdir())
    assert service._jobs[second.id].source is None


def test_release_during_preparation_blocks_revival_and_joins_without_auth_lock(setup, monkeypatch):
    from app.api.local_ai_access import _AUTHORIZATION_LOCK
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    captured, finish = threading.Event(), threading.Event()
    original = jobs.capture_source
    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.set()
        assert finish.wait(5)
        return result
    monkeypatch.setattr(jobs, 'capture_source', capture)
    service = create()
    request = request_for(series, view_id)
    job = service.start(access, request)
    assert captured.wait(5)
    released = threading.Event()
    thread = threading.Thread(target=lambda: (service.release('jobs'), released.set()))
    thread.start()
    try:
        assert service._jobs[job.id].cancel.wait(5)
        assert not released.is_set()
        assert _AUTHORIZATION_LOCK.acquire(blocking=False)
        _AUTHORIZATION_LOCK.release()
        with pytest.raises(HTTPException):
            service.start(access, request)
        assert view_registry.get(view_id, workspace_id='jobs')
    finally:
        finish.set()
        thread.join(5)
    assert not thread.is_alive()
    assert service.get(access, job.id).state == 'cancelled'
    assert not list(service.scratch_root.iterdir())
    assert service._jobs[job.id].source is None


@pytest.mark.parametrize('change', ['revoke', 'config', 'state'])
def test_job_original_grant_reaches_final_popen_admission(setup, monkeypatch, tmp_path, change):
    from app.services.local_ai import process
    app, old_access, series, view_id, store, create = setup
    state = old_access._state
    state.config = replace(state.config, python_path=Path(sys.executable), weights_path=tmp_path)
    state.capabilities = LocalAiCapabilities(7, '2.18.0', ('cpu',), ('liver', 'spleen'), True, None)
    access = LocalAiAccess('jobs', state, state.config, state._revision)
    original = process._worker_environment
    calls = []
    receipt = threading.Event()
    def before_spawn(root):
        # Revoke after the start receipt, so this exercises final process admission.
        assert receipt.wait(5)
        if change == 'revoke':
            revoke_local_ai(app)
        elif change == 'config':
            state.config = replace(state.config)
        else:
            start_local_ai(app, Settings())
        return original(root)
    monkeypatch.setattr(process, '_worker_environment', before_spawn)
    monkeypatch.setattr(process.subprocess, 'Popen', lambda *a, **k: calls.append('spawned'))
    service = create(process.run_worker)
    try:
        job = service.start(access, request_for(series, view_id))
    finally:
        receipt.set()
    entry = service._jobs[job.id]
    entry.thread.join(5)
    assert not entry.thread.is_alive()
    assert calls == []
    assert entry.job.state == 'cancelled'
    assert not list(service.scratch_root.iterdir())
    assert not process._LOCAL_SLOT_LOCK.locked()


def test_tiny_real_job_through_run_worker_and_results(setup, monkeypatch, tmp_path):
    from app.services.local_ai import process
    app, old_access, series, view_id, store, create = setup
    state = old_access._state
    state.config = replace(state.config, python_path=Path(sys.executable), weights_path=tmp_path)
    state.capabilities = LocalAiCapabilities(7, '2.18.0', ('cpu',), ('liver', 'spleen'), True, None)
    access = LocalAiAccess('jobs', state, state.config, state._revision)
    script = '''import json, sys
from pathlib import Path
request = json.loads(Path(sys.argv[2]).read_text())
root = Path(request['job_root'])
print('DICOMVISION_AI ' + json.dumps(dict(event='stage', stage='running')), flush=True)
header = (root/'source.nrrd').read_bytes().split(b'\\n\\n', 1)[0]
header = header.replace(b'type: float', b'type: uint8') + b'\\n\\n'
for organ in request['organs']:
    (root/(organ+'.nrrd')).write_bytes(header + bytes([1])*60)
result = dict(protocol=1, config_generation=request['config_generation'], engine_version='2.18.0',
    device='cpu', model='total-fast-297', completed_at='2026-10-13T12:00:00+00:00',
    outputs={o:o+'.nrrd' for o in request['organs']})
(root/'result.json').write_text(json.dumps(result))
print('DICOMVISION_AI ' + json.dumps(dict(event='stage', stage='validating')), flush=True)
'''
    def materialize(root):
        path = root / 'tiny.py'
        path.write_text(script)
        return path
    monkeypatch.setattr(process, '_materialize_bridge', materialize)
    service = create(process.run_worker)
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    assert job.state == 'ready', job.error
    assert service._jobs[job.id].history == ['queued', 'preparing', 'running', 'validating', 'ready']
    assert not process._LOCAL_SLOT_LOCK.locked()
    assert len(apply(service, access, job, view_id).changes) == 2
    assert not list(service.scratch_root.iterdir())


def test_cancel_is_not_terminal_until_supervision_cleanup_finishes(setup):
    app, access, series, view_id, store, create = setup
    running, finish = threading.Event(), threading.Event()
    def worker(config, *, on_stage, cancel, **kwargs):
        on_stage('running')
        running.set()
        assert finish.wait(5)
        return WorkerResult(0, '')
    service = create(worker)
    job = service.start(access, request_for(series, view_id))
    assert running.wait(5)
    try:
        response = service.cancel(access, job.id)
        assert response.state == 'running', 'terminal cancellation must not precede worker cleanup'
        assert service._jobs[job.id].root.exists()
    finally:
        finish.set()
    assert wait_job(service, access, job.id).state == 'cancelled'
    assert not list(service.scratch_root.iterdir())


def test_job_temp_budget_fails_before_source_write(setup, monkeypatch):
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    service = create(max_temp_bytes=100)
    writes = []
    monkeypatch.setattr(jobs, 'write_nrrd', lambda *a, **k: writes.append(True))
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    assert job.state == 'failed'
    assert job.error == 'job-byte-limit'
    assert not writes
    assert not list(service.scratch_root.iterdir())


def test_ready_source_and_mask_retention_has_an_aggregate_byte_bound(setup):
    app, access, series, view_id, store, create = setup
    # Each fixture retains 240 HU bytes, 128 affine bytes and 8 cropped bytes.
    service = create(max_retained_bytes=400)
    request = request_for(series, view_id)
    first = wait_job(service, access, service.start(access, request).id)
    assert first.state == 'ready'
    second = wait_job(service, access, service.start(access, request).id)
    assert second.state == 'failed'
    assert second.error == 'result-retention-limit'
    assert service.get(access, first.id).state == 'ready'
    assert len(list(service.scratch_root.iterdir())) == 1
    service.discard(access, first.id)
    third = wait_job(service, access, service.start(access, request).id)
    assert third.state == 'ready'


def test_expiry_reaper_drops_source_without_status_polling(setup, monkeypatch):
    import weakref
    app, access, series, view_id, store, create = setup
    now = [1000.0]
    service = create(clock=lambda: now[0])
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    reference = weakref.ref(service._jobs[job.id].source)
    cleaned = threading.Event()
    original = service._cleanup
    def cleanup(entry):
        original(entry)
        cleaned.set()
    monkeypatch.setattr(service, '_cleanup', cleanup)
    now[0] += 1801
    assert cleaned.wait(3), 'expiry must run even when no browser polls status'
    assert reference() is None
    with service._lock:
        assert service._jobs[job.id].job.state == 'discarded'
    assert not list(service.scratch_root.iterdir())


@pytest.mark.parametrize('invalid', ['partial', 'empty', 'nonbinary', 'extra'])
def test_successful_worker_invalid_batch_never_modifies_existing_masks(setup, invalid):
    from app.services.segmentation.nrrd import NrrdVolume, write_nrrd
    from tests.test_local_ai_results import LIMITS
    app, access, series, view_id, store, create = setup
    service = create()
    first = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    apply(service, access, first, view_id)
    before = store.list(first.source_key)
    def worker(config, *, manifest_path, on_stage, **kwargs):
        snapshot = capture_source(series, phase_id=None)
        root = manifest_path.parent
        outputs(root, snapshot)
        if invalid == 'partial':
            (root / 'spleen.nrrd').unlink()
        elif invalid == 'extra':
            (root / 'extra.nrrd').write_bytes((root / 'liver.nrrd').read_bytes())
        else:
            for organ in ('liver', 'spleen'):
                array = np.full(snapshot.hu_zyx.shape, 0 if invalid == 'empty' else 2, np.uint8)
                write_nrrd(root / (organ + '.nrrd'), NrrdVolume(array, snapshot.ijk_to_lps, {}), limits=LIMITS)
        return WorkerResult(0, '')
    service.worker = worker
    second = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    assert second.state == 'failed'
    assert store.list(first.source_key) == before
    assert not list(service.scratch_root.iterdir())


def test_cancelled_terminal_state_cannot_be_overwritten_by_inflight_apply(setup, monkeypatch):
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    service = create()
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    def invalidate(snapshot, current):
        service.cancel(access, job.id)
        raise SegmentationValidationError('source-not-current', 'source not current')
    monkeypatch.setattr(jobs, 'assert_source_current', invalidate)
    with pytest.raises(HTTPException):
        apply(service, access, job, view_id)
    assert service.get(access, job.id).state == 'cancelled'
    assert not store.list(job.source_key).masks


def test_shutdown_quarantine_stops_reaper_and_retains_uncertain_assets(setup):
    from app.services.local_ai.process import WorkerCleanupError
    app, access, series, view_id, store, create = setup
    def worker(*args, **kwargs):
        raise WorkerCleanupError('process_tree_cleanup_failed')
    service = create(worker)
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    entry = service._jobs[job.id]
    try:
        with pytest.raises(WorkerCleanupError):
            service.shutdown()
        assert not service._reaper.is_alive()
        assert entry.root.exists()
        assert entry.source is not None
    finally:
        entry.quarantined = False  # This in-process failure double launched no child.


def test_fix1_workspace_reopens_only_after_teardown_for_fresh_source(setup, monkeypatch):
    from app.services.workspace_activity import workspace_activity_service
    from app.services.viewer_service import viewer_service
    app, access, series, view_id, store, create = setup
    service = create()
    request = request_for(series, view_id)
    old = wait_job(service, access, service.start(access, request).id)
    applied = wait_job(service, access, service.start(access, request).id)
    apply(service, access, applied, view_id)
    closing, finish = threading.Event(), threading.Event()
    original = viewer_service.close_view_by_id
    def close(*args, **kwargs):
        closing.set()
        assert finish.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(viewer_service, 'close_view_by_id', close)
    errors = []
    def release():
        try:
            workspace_activity_service.release('jobs')
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=release)
    thread.start()
    try:
        assert closing.wait(5)
        with pytest.raises(HTTPException):
            service.target(access, view_id)
        with pytest.raises(HTTPException):
            service.start(access, request)
        for job in (old, applied):
            with pytest.raises(HTTPException):
                apply(service, access, job, view_id)
    finally:
        finish.set()
        thread.join(5)
    assert not thread.is_alive() and not errors
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=series.folder_path), workspace_id='jobs')
    fresh = series_registry.get(loaded.series_id, workspace_id='jobs')
    fresh_view = view_registry.create(ViewCreateRequest(seriesId=fresh.series_id, viewType='MPR'), workspace_id='jobs')
    def worker(config, *, manifest_path, **kwargs):
        outputs(manifest_path.parent, capture_source(fresh, phase_id=None))
        return WorkerResult(0, '')
    service.worker = worker
    target = service.target(access, fresh_view.view_id)
    assert target['eligible'] is True
    job = wait_job(service, access, service.start(access, request_for(fresh, fresh_view.view_id)).id)
    assert job.state == 'ready'
    apply(service, access, job, fresh_view.view_id, key='fresh', revision=target['collection_revision'])
    for stale in (old, applied):
        with pytest.raises(HTTPException):
            apply(service, access, stale, fresh_view.view_id)


def other_workspace(setup, tmp_path):
    app, access, series, view_id, store, create = setup
    write_ct_series(tmp_path / 'other-ct', np.ones((3, 4, 5)))
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path / 'other-ct')), workspace_id='other')
    other = series_registry.get(loaded.series_id, workspace_id='other')
    view = view_registry.create(ViewCreateRequest(seriesId=other.series_id, viewType='MPR'), workspace_id='other')
    return replace(access, workspace_id='other'), other, view.view_id


def test_fix1_expiry_failure_isolated_between_workspaces(setup, tmp_path, monkeypatch):
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    other_access, other, other_view = other_workspace(setup, tmp_path)
    now = [1000.0]
    service = create(clock=lambda: now[0])
    bad = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    def worker(config, *, manifest_path, **kwargs):
        outputs(manifest_path.parent, capture_source(other, phase_id=None))
        return WorkerResult(0, '')
    service.worker = worker
    good = wait_job(service, other_access, service.start(other_access, request_for(other, other_view)).id)
    bad_entry, good_entry = service._jobs[bad.id], service._jobs[good.id]
    original = jobs.shutil.rmtree
    def remove(path, *args, **kwargs):
        if path == bad_entry.root:
            raise PermissionError('one unavailable root')
        return original(path, *args, **kwargs)
    client, headers = api_client(app, other_access, service)
    with monkeypatch.context() as patch:
        patch.setattr(jobs.shutil, 'rmtree', remove)
        now[0] += 1801
        response = client.get('/api/v1/ai/jobs/' + good.id, headers=headers)
        assert response.status_code == 200 and response.json()['state'] == 'discarded'
        assert good_entry.source is None and good_entry.root is None
        assert service.get(access, bad.id).error == 'cleanup-failed'
        assert bad_entry.source is not None and bad_entry.root.exists()
        fresh = wait_job(service, other_access, service.start(other_access, request_for(other, other_view)).id)
        apply(service, other_access, fresh, other_view)
    view_registry.delete_workspace('other')


@pytest.mark.parametrize('cancelled', [False, True])
def test_fix1_transient_terminal_cleanup_retries_without_restart(setup, monkeypatch, cancelled):
    import weakref
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    def worker(config, *, cancel, **kwargs):
        if cancelled:
            cancel.set()
        return WorkerResult(1, 'inference_failed')
    service = create(worker)
    # Drive the same sweep deterministically, without a timer racing assertions.
    service._stop.set()
    service._reaper.join(5)
    original = jobs.shutil.rmtree
    attempts = []
    def remove(path, *args, **kwargs):
        attempts.append(path)
        if len(attempts) == 1:
            raise OSError('transient filesystem failure')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(jobs.shutil, 'rmtree', remove)
    job = service.start(access, request_for(series, view_id))
    entry = service._jobs[job.id]
    entry.thread.join(5)
    assert not entry.thread.is_alive()
    assert entry.job.error == 'cleanup-failed'
    assert entry.source is not None and entry.root.exists()
    source_ref = weakref.ref(entry.source)
    with service._lock:
        service._sweep()
    assert entry.root is None and entry.source is None and entry.batch is None
    assert source_ref() is None
    assert len(attempts) == 2


def test_fix1_failed_buffers_count_toward_global_retention(setup, tmp_path, monkeypatch):
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    other_access, other, other_view = other_workspace(setup, tmp_path)
    service = create(lambda *args, **kwargs: WorkerResult(1, 'inference_failed'), max_retained_bytes=400)
    original = jobs.shutil.rmtree
    def remove(path, *args, **kwargs):
        if path == failed.root:
            raise OSError('persistent failed root')
        return original(path, *args, **kwargs)
    # Keep the first root through failure; subsequent workspaces must account it.
    with monkeypatch.context() as patch:
        patch.setattr(jobs.shutil, 'rmtree', lambda *a, **k: (_ for _ in ()).throw(OSError('disk')))
        first = service.start(access, request_for(series, view_id))
        failed = service._jobs[first.id]
        failed.thread.join(5)
    assert failed.source is not None
    def worker(config, *, manifest_path, **kwargs):
        outputs(manifest_path.parent, capture_source(other, phase_id=None))
        return WorkerResult(0, '')
    service.worker = worker
    with monkeypatch.context() as patch:
        patch.setattr(jobs.shutil, 'rmtree', remove)
        second = wait_job(service, other_access, service.start(other_access, request_for(other, other_view)).id)
        assert second.state == 'failed' and second.error == 'result-retention-limit'
        with pytest.raises(HTTPException, match='cleanup-pending'):
            service.start(access, request_for(series, view_id))
    recovered = wait_job(service, other_access, service.start(other_access, request_for(other, other_view)).id)
    assert recovered.state == 'ready'
    assert failed.root is None and failed.source is None
    view_registry.delete_workspace('other')


def test_fix1_other_workspace_release_does_not_wait_for_preflight(setup, monkeypatch):
    from app.services.local_ai import jobs
    from app.services.workspace_activity import workspace_activity_service
    app, access, series, view_id, store, create = setup
    service = create()
    captured, finish, released = threading.Event(), threading.Event(), threading.Event()
    original = jobs.capture_source
    def capture(*args, **kwargs):
        snapshot = original(*args, **kwargs)
        captured.set()
        assert finish.wait(5)
        return snapshot
    monkeypatch.setattr(jobs, 'capture_source', capture)
    errors = []
    def preflight():
        try:
            service.target(access, view_id)
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=preflight)
    release = threading.Thread(target=lambda: (workspace_activity_service.release('other'), released.set()))
    thread.start()
    try:
        assert captured.wait(5)
        release.start()
        assert released.wait(1), 'other workspace must not join this preflight'
        assert not finish.is_set()
    finally:
        finish.set()
        thread.join(5)
        release.join(5)
    assert not thread.is_alive() and not release.is_alive() and not errors


def test_fix1_workspace_release_api_keeps_event_loop_responsive(setup, monkeypatch):
    import asyncio
    import httpx
    from app.api.routes.workspace import router
    from app.services.local_ai import jobs
    app, access, series, view_id, store, create = setup
    service = create()
    app.include_router(router, prefix='/api/v1')
    @app.get('/ping')
    async def ping():
        return {'ok': True}
    captured, finish, joining = threading.Event(), threading.Event(), threading.Event()
    original_capture, original_finish = jobs.capture_source, service._finish
    def capture(*args, **kwargs):
        source = original_capture(*args, **kwargs)
        captured.set()
        assert finish.wait(5)
        return source
    def finish_jobs(*args, **kwargs):
        joining.set()
        return original_finish(*args, **kwargs)
    monkeypatch.setattr(jobs, 'capture_source', capture)
    monkeypatch.setattr(service, '_finish', finish_jobs)
    errors = []
    def preflight():
        try:
            service.target(access, view_id)
        except HTTPException as exc:
            errors.append(exc)
    thread = threading.Thread(target=preflight)
    thread.start()
    assert captured.wait(5)
    watchdog = threading.Timer(3, finish.set)
    watchdog.start()
    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            releasing = asyncio.create_task(client.post('/api/v1/workspace/release', headers={
                'X-DicomVision-Workspace-Id': 'jobs'}))
            try:
                assert await asyncio.to_thread(joining.wait, 2)
                response = await client.get('/ping')
                assert response.json() == {'ok': True}
                assert not finish.is_set(), 'release blocked the event loop until capture completed'
                assert not releasing.done()
            finally:
                finish.set()
                assert (await releasing).status_code == 200
    try:
        asyncio.run(check())
    finally:
        finish.set()
        watchdog.cancel()
        watchdog.join(5)
        thread.join(5)
    assert not thread.is_alive()
    assert len(errors) == 1 and errors[0].detail == 'workspace-released'


def test_fix1_queued_and_inflight_apply_cannot_cross_reopened_epoch(setup, monkeypatch):
    from app.services.local_ai import jobs
    from app.services.workspace_activity import workspace_activity_service
    app, access, series, view_id, store, create = setup
    service = create()
    request = request_for(series, view_id)
    ready = wait_job(service, access, service.start(access, request).id)
    queued, run_queue = threading.Event(), threading.Event()
    hashing, finish_apply = threading.Event(), threading.Event()
    closing, released = threading.Event(), threading.Event()
    original_run, original_assert, original_finish = service._run, jobs.assert_source_current, service._finish
    failures = {}
    def run(entry):
        queued.set()
        assert run_queue.wait(5)
        original_run(entry)
    def current(*args, **kwargs):
        if threading.current_thread().name == 'held-apply':
            hashing.set()
            assert finish_apply.wait(5)
        return original_assert(*args, **kwargs)
    def finish(*args, **kwargs):
        closing.set()
        return original_finish(*args, **kwargs)
    def call(name, fn):
        try:
            fn()
        except BaseException as exc:
            failures[name] = exc
    monkeypatch.setattr(service, '_run', run)
    monkeypatch.setattr(jobs, 'assert_source_current', current)
    monkeypatch.setattr(service, '_finish', finish)
    starter = threading.Thread(target=lambda: call('queued', lambda: service.start(access, request)))
    applier = threading.Thread(name='held-apply', target=lambda: call('apply', lambda: apply(service, access, ready, view_id)))
    releaser = threading.Thread(target=lambda: call('release', lambda: (
        workspace_activity_service.release('jobs'), released.set())))
    starter.start()
    applier.start()
    try:
        assert queued.wait(5) and hashing.wait(5)
        releaser.start()
        assert closing.wait(5)
        assert not released.is_set()
        run_queue.set()
        assert released.wait(5)
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=series.folder_path), workspace_id='jobs')
        fresh = series_registry.get(loaded.series_id, workspace_id='jobs')
        view = view_registry.create(ViewCreateRequest(seriesId=fresh.series_id, viewType='MPR'), workspace_id='jobs')
        assert service.target(access, view.view_id)['eligible']
    finally:
        run_queue.set()
        finish_apply.set()
        starter.join(5)
        applier.join(5)
        if releaser.ident is not None:
            releaser.join(5)
    assert not any(thread.is_alive() for thread in (starter, applier, releaser))
    assert set(failures) == {'queued', 'apply'}
    assert all(isinstance(exc, HTTPException) for exc in failures.values())
    assert service.get(access, ready.id).state == 'cancelled'
    assert not store.list(ready.source_key).masks


@pytest.mark.parametrize('command', ['cancel', 'discard'])
def test_fix1_ready_cleanup_failure_cannot_leave_ready_without_buffers(setup, monkeypatch, command):
    from app.services.local_ai import jobs
    from app.services.local_ai.process import WorkerCleanupError
    app, access, series, view_id, store, create = setup
    service = create()
    job = wait_job(service, access, service.start(access, request_for(series, view_id)).id)
    with monkeypatch.context() as patch:
        patch.setattr(jobs.shutil, 'rmtree', lambda *a, **k: (_ for _ in ()).throw(OSError('disk')))
        with pytest.raises(WorkerCleanupError):
            getattr(service, command)(access, job.id)
    with service._lock:
        service._sweep()
    entry = service._jobs[job.id]
    assert entry.source is None and entry.root is None
    assert entry.job.state == 'failed' and entry.job.error == 'cleanup-failed'
    with pytest.raises(HTTPException, match='job-not-ready'):
        apply(service, access, job, view_id)


def test_fix1_applied_transaction_buffers_remain_in_retention_accounting(setup):
    app, access, series, view_id, store, create = setup
    service = create(max_retained_bytes=400)
    request = request_for(series, view_id)
    for index in range(4):
        job = wait_job(service, access, service.start(access, request).id)
        assert job.state == 'ready'
        apply(service, access, job, view_id, key=f'apply-{index}', revision=store.list(job.source_key).revision)
    # Four transactions retain 32 crop bytes; 368 source + 8 new crop bytes
    # would exceed 400, even though no previous job is ready any longer.
    rejected = wait_job(service, access, service.start(access, request).id)
    assert rejected.state == 'failed' and rejected.error == 'result-retention-limit'


@pytest.mark.skipif(sys.platform == 'win32', reason='real Unix process cleanup injection')
def test_fix1_raw_supervisor_cleanup_error_never_retries_quarantined_assets(setup, monkeypatch):
    from app.services.local_ai import process
    app, access, series, view_id, store, create = setup
    original_stop = process._stop_unix
    stopped = []
    def stop(child):
        original_stop(child)
        stopped.append(child)
        # Simulate a raw OS cleanup failure after a known-dead tiny test child.
        # Production cannot assume an arbitrary cleanup exception means dead.
        raise PermissionError('uncertain process group cleanup')
    monkeypatch.setattr(process, '_stop_unix', stop)
    def worker(config, *, manifest_path, cancel, reservation, **kwargs):
        return process._run_command([sys.executable, '-I', '-B', '-c', 'pass'],
            cancel=cancel, on_stage=lambda stage: None, timeout=5, cwd=manifest_path.parent,
            env=process._worker_environment(manifest_path.parent), reservation=reservation)
    service = create(worker)
    entry = None
    before = len(process._QUARANTINED_SLOTS)
    try:
        job = service.start(access, request_for(series, view_id))
        entry = service._jobs[job.id]
        entry.thread.join(5)
        assert not entry.thread.is_alive()
        assert entry.job.error == 'cleanup-failed'
        assert entry.quarantined and entry.root.exists() and entry.source is not None
        with service._lock:
            service._sweep()
            service._sweep()
        assert entry.root.exists() and entry.source is not None
        assert process._LOCAL_SLOT_LOCK.locked()
    finally:
        # The injected failure came AFTER verified cleanup of this child only.
        # Resolve that fixture explicitly; never reset unrelated quarantine.
        import shutil
        added = process._QUARANTINED_SLOTS[before:]
        del process._QUARANTINED_SLOTS[before:]
        for slot, _, child in added:
            assert child in stopped and child.poll() is not None
            child.stdout.close()
            child.stderr.close()
            if slot.ipc_root is not None:
                shutil.rmtree(slot.ipc_root)
                slot.ipc_root = None
            slot.close()
        if entry is not None:
            entry.quarantined = False
