"""Disconnect the protected detection request, not every worker in its workspace."""
import asyncio
from dataclasses import asdict
import inspect
import json
import subprocess
import sys
from threading import Event

from app.api.local_ai_access import local_ai_operation
from app.api.routes.segmentation import nodules as route
from app.schemas.segmentation import NoduleDetectionRequest
from app.services.local_ai import nodules, process
from app.services.segmentation import editing
from tests.test_segmentation_sampling import confirmed, payload_for, volume_series
import pytest


def payload(fixture):
    data = payload_for(fixture)
    del data['expected_collection_revision']
    return dict(data, source_key=asdict(fixture[2].key))


def test_disconnect_reaps_only_its_supervised_process(confirmed, tmp_path, monkeypatch):
    assert inspect.iscoroutinefunction(route)
    _, view, _, _, _, access, app = confirmed
    # Keep the real process supervision but do not acquire the machine-wide AI slot.
    monkeypatch.setattr(process._Slot, '_acquire_os', lambda self: None)
    children = []
    spawn = subprocess.Popen
    def remember(*args, **kwargs):
        child = spawn(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(process.subprocess, 'Popen', remember)
    def sleep_worker(source, *, cancel, admission, slot, device):
        process._run_command([sys.executable, '-c',
            "from pathlib import Path; import time; Path('started').touch(); time.sleep(30)"],
            env=process._worker_environment(tmp_path), cwd=tmp_path, timeout=10, cancel=cancel,
            reservation=slot, admission=admission, on_stage=lambda _: None)
        pytest.fail('disconnected worker returned normally')
    monkeypatch.setattr(nodules, 'detect', sleep_worker)

    async def run():
        messages = asyncio.Queue()
        messages.put_nowait(dict(type='http.request', body=json.dumps(payload(confirmed)).encode(), more_body=False))
        sent = []
        async def send(message):
            sent.append(message)
        task = asyncio.create_task(app(dict(type='http', http_version='1.1', scheme='http', method='POST',
            path='/api/v1/segmentation/nodules', query_string=b'', server=('127.0.0.1',8000),
            client=('127.0.0.1',1234), headers=[(b'host', b'127.0.0.1:8000'), (b'content-type',b'application/json'),
                (b'origin', b'http://localhost:5173'), (b'x-dicomvision-ai-capability', b'ab' * 32),
                (b'x-dicomvision-workspace-id',view.workspace_id.encode())]), messages.get, send))
        try:
            async with asyncio.timeout(5):
                while not task.done() and not (tmp_path / 'started').exists():
                    await asyncio.sleep(.01)
            assert (tmp_path / 'started').exists(), sent
        finally:
            messages.put_nowait(dict(type='http.disconnect'))
            await asyncio.wait_for(task, 5)
        assert all(m['status'] >= 400 for m in sent if m['type'] == 'http.response.start')

    with local_ai_operation(app, access) as other:
        asyncio.run(run())
        assert not other.is_set()
        assert len(children) == 1 and children[0].poll() is not None


def test_late_result_never_binds_candidate_on_disconnect(confirmed, monkeypatch):
    *_, access, app = confirmed
    cancelled = Event()
    monkeypatch.setattr(process._Slot, '_acquire_os', lambda self: None)
    def late(source, **kw):
        assert kw['cancel'] is cancelled
        cancelled.set()
        return {'candidates':[{'box_lps_mm':[0.]*6}]}
    monkeypatch.setattr(nodules, 'detect', late)
    monkeypatch.setattr('app.services.segmentation.nodule_masks.candidate_ref',
                        lambda *args: pytest.fail('bound a cancelled result'))
    with pytest.raises(process.WorkerCancelled):
        editing.request_nodules(app, access, NoduleDetectionRequest(**payload(confirmed)), cancelled)
