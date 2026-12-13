import ast
import gc
import importlib
import json
import os
from pathlib import Path
import signal
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from tests.support.worker_slot import isolated_worker_slot

pytestmark = pytest.mark.usefixtures('isolated_worker_slot')


def supervisor():
    assert importlib.util.find_spec('app.services.local_ai') is not None, 'Task 4 package missing'
    return importlib.import_module('app.services.local_ai.process')


def command(code):
    return [sys.executable, '-u', '-c', code]


def run(code, tmp_path, *, cancel=None, stage=lambda stage: None, timeout=4):
    return supervisor()._run_command(command(code), cancel=cancel or threading.Event(),
        on_stage=stage, timeout=timeout, cwd=tmp_path, env=os.environ.copy())


def wait_file(path, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(.01)
    raise AssertionError(f'timed out waiting for {path.name}')


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def assert_stopped(pids):
    deadline = time.monotonic() + 3
    while any(alive(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(.02)
    assert not any(alive(pid) for pid in pids)


def tree_code(root, *, leader_exits=False):
    grandchild = "import os,time,signal; from pathlib import Path; signal.signal(signal.SIGTERM,signal.SIG_IGN); Path('grandchild').write_text(str(os.getpid())); time.sleep(60)"
    child = f"import os,time,signal,subprocess,sys; from pathlib import Path; signal.signal(signal.SIGTERM,signal.SIG_IGN); Path('child').write_text(str(os.getpid())); subprocess.Popen([sys.executable,'-c',{grandchild!r}]); time.sleep(60)"
    return f"""import os,time,subprocess,sys
from pathlib import Path
Path('leader').write_text(str(os.getpid()))
subprocess.Popen([sys.executable,'-c',{child!r}])
while not Path('grandchild').exists(): time.sleep(.01)
print('DICOMVISION_AI '+ '{{"event":"stage","stage":"running"}}',flush=True)
{'pass' if leader_exits else 'time.sleep(60)'}
"""


@pytest.mark.skipif(os.name == 'nt', reason='real Unix process-group tests')
@pytest.mark.parametrize('leader_exits', [False, True])
def test_cancellation_terminates_child_and_grandchild(tmp_path, leader_exits):
    process = supervisor()
    cancel = threading.Event()
    def stage(value):
        if not leader_exits:
            cancel.set()
    if leader_exits:
        assert run(tree_code(tmp_path, leader_exits=True), tmp_path, stage=stage).returncode == 0
    else:
        with pytest.raises(process.WorkerCancelled):
            run(tree_code(tmp_path), tmp_path, cancel=cancel, stage=stage)
    assert_stopped([int((tmp_path / name).read_text()) for name in ('leader', 'child', 'grandchild')])
    assert run('pass', tmp_path).returncode == 0


@pytest.mark.skipif(os.name == 'nt', reason='Unix process group semantics')
@pytest.mark.parametrize('denied_signal', [signal.SIGTERM, getattr(signal, 'SIGKILL', 9)])
@pytest.mark.parametrize('disappears', [True, False])
def test_signal_permission_race_requires_confirmed_group_exit(monkeypatch, denied_signal, disappears):
    process = supervisor()
    denied = False
    observed_exit = False
    waited = []
    def killpg(pid, sig):
        nonlocal denied, observed_exit
        if sig and sig == denied_signal:
            denied = True
            raise PermissionError()
        if denied:
            if disappears:
                if not sig:
                    observed_exit = True
                raise ProcessLookupError()
            raise PermissionError()
    ticks = iter(range(30))
    monkeypatch.setattr(process, 'time', SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None))
    monkeypatch.setattr(process.os, 'killpg', killpg)
    leader = SimpleNamespace(pid=123, poll=lambda: 0, wait=lambda timeout: waited.append(timeout))
    if disappears:
        process._stop_unix(leader)
        assert observed_exit and waited
    else:
        with pytest.raises(process.WorkerCleanupError, match='process_tree_cleanup_failed'):
            process._stop_unix(leader)
    assert denied


def test_timeout_and_large_stderr_do_not_deadlock(tmp_path):
    process = supervisor()
    started = time.monotonic()
    with pytest.raises(process.WorkerTimeout):
        run("import os,time; os.write(2,b'x'*2000000); os.write(1,b'y'*2000000); time.sleep(60)", tmp_path, timeout=.25)
    assert time.monotonic() - started < 6
    result = run("import os; os.write(2,b'patient=PRIVATE token=SECRET /Users/private/file\\n'*50000)", tmp_path)
    assert result.returncode == 0
    assert len(result.diagnostic_tail.encode()) <= 65536
    assert all(secret not in result.diagnostic_tail for secret in ('PRIVATE', 'SECRET', '/Users/'))
    assert run('pass', tmp_path).returncode == 0


def test_protocol_stages_bounded_and_callback_failure_cleans_up(tmp_path):
    seen = []
    result = run("print('DICOMVISION_AI '+ '{\"event\":\"stage\",\"stage\":\"running\"}'); "
                 "print('DICOMVISION_AI '+ '{\"event\":\"stage\",\"stage\":\"/private/token\"}'); "
                 "print('z'*100000); print('DICOMVISION_AI '+ '{\"event\":\"stage\",\"stage\":\"validating\"}')", tmp_path, stage=seen.append)
    assert seen == ['running', 'validating']
    assert '/private' not in result.diagnostic_tail
    def fail(stage):
        raise LookupError('callback')
    with pytest.raises(LookupError):
        run(tree_code(tmp_path), tmp_path, stage=fail)
    assert_stopped([int((tmp_path / name).read_text()) for name in ('leader', 'child', 'grandchild')])
    assert run('pass', tmp_path).returncode == 0


def test_two_processes_share_one_slot(tmp_path):
    process = supervisor()
    server = str(Path(__file__).resolve().parents[1])
    code = f"""import os,sys,threading
sys.path.insert(0,{server!r})
from pathlib import Path
from app.services.local_ai.process import _run_command
from tests.support.worker_slot import synthetic_worker_slot
with synthetic_worker_slot(Path({str(tmp_path)!r})):
    _run_command({command("from pathlib import Path; import time; Path('started').touch(); time.sleep(2)")!r}, cancel=threading.Event(), on_stage=lambda s:None, timeout=5, cwd=Path({str(tmp_path)!r}), env=os.environ.copy())
"""
    owner = subprocess.Popen(command(code), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        wait_file(tmp_path / 'started')
        with pytest.raises(process.WorkerBusy):
            run('pass', tmp_path)
        assert owner.wait(timeout=8) == 0, owner.stderr.read()
        assert run('pass', tmp_path).returncode == 0
    finally:
        if owner.poll() is None:
            owner.terminate()
        owner.communicate(timeout=8)


def test_worker_never_downloads(tmp_path):
    supervisor()
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    code = f"""namespace={{'__name__':'offline_test'}}
exec({BRIDGE_SOURCE!r},namespace)
namespace['install_offline_guard']()
import urllib.request
try:
    urllib.request.urlopen('https://127.0.0.1:1/forbidden',timeout=1)
except RuntimeError as error:
    if str(error) == 'network_disabled':
        namespace['event']('error', reason='network_disabled')
        raise SystemExit(42)
raise SystemExit(0)
"""
    result = run(code, tmp_path)
    assert result.returncode == 42
    assert result.diagnostic_tail == 'network_disabled'
    assert '127.0.0.1' not in result.diagnostic_tail


def test_cancel_before_spawn_and_stale_manifest(tmp_path):
    process = supervisor()
    from app.services.local_ai.environment import LocalAiConfig
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(process.WorkerCancelled):
        run("raise AssertionError('must not spawn')", tmp_path, cancel=cancel)
    manifest = tmp_path / 'request.json'
    manifest.write_text(json.dumps({'protocol': 1, 'config_generation': 2, 'device': 'cpu', 'organs': ['liver']}))
    with pytest.raises(ValueError, match='invalid_manifest'):
        process.run_worker(LocalAiConfig(Path(sys.executable), tmp_path, 3),
            manifest_path=manifest, cancel=threading.Event(), on_stage=lambda s: None)


def test_isolated_environment_does_not_inherit_python_or_credentials(tmp_path, monkeypatch):
    process = supervisor()
    monkeypatch.setenv('PYTHONPATH', '/private/foreign')
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'secret')
    monkeypatch.setenv('LOCAL_AI_CAPABILITY', 'token')
    env = process._worker_environment(tmp_path)
    assert not {'PYTHONPATH', 'PYTHONHOME', 'AWS_SECRET_ACCESS_KEY', 'LOCAL_AI_CAPABILITY'} & env.keys()
    assert env['HOME'] == str(tmp_path)
    assert env['PYTHONDONTWRITEBYTECODE'] == '1'


def test_windows_job_assigns_before_resume_and_waits_before_close():
    supervisor()
    from app.services.local_ai.windows_process import WindowsJob
    events = []
    class Kernel:
        def create(self): events.append('create'); return 100
        def limits(self, handle): events.append('kill_on_close')
        def assign(self, job, handle): events.append('assign')
        def resume(self, handle): events.append('resume')
        def terminate(self, job): events.append('terminate')
        def active(self, job): events.append('active'); return 0
        def close(self, job): events.append('close')
    job = WindowsJob(Kernel())
    job.attach_and_resume(12)
    job.close()
    job.close()
    assert events == ['create', 'kill_on_close', 'assign', 'resume', 'terminate', 'active', 'close']


def test_windows_assignment_failure_never_resumes():
    supervisor()
    from app.services.local_ai.windows_process import WindowsJob
    events = []
    class Kernel:
        def create(self): return 100
        def limits(self, handle): pass
        def assign(self, job, handle): raise OSError('assignment')
        def resume(self, handle): events.append('resume')
        def terminate(self, job): events.append('terminate')
        def active(self, job): return 0
        def close(self, job): events.append('close')
    job = WindowsJob(Kernel())
    with pytest.raises(OSError):
        job.attach_and_resume(12)
    job.close()
    assert events == ['terminate', 'close']


def test_slot_held_until_completed_leaders_descendants_are_stopped(tmp_path, monkeypatch):
    process = supervisor()
    original = process._stop_unix
    checked = []
    def stop(leader):
        assert leader.poll() == 0
        pids = [int((tmp_path / name).read_text()) for name in ('child', 'grandchild')]
        assert all(alive(pid) for pid in pids)
        with pytest.raises(process.WorkerBusy):
            run('pass', tmp_path)
        original(leader)
        assert_stopped(pids)
        with pytest.raises(process.WorkerBusy):
            run('pass', tmp_path)
        checked.append(True)
    monkeypatch.setattr(process, '_stop_unix', stop)
    assert run(tree_code(tmp_path, leader_exits=True), tmp_path).returncode == 0
    assert checked == [True]
    monkeypatch.setattr(process, '_stop_unix', original)
    assert run('pass', tmp_path).returncode == 0


def test_cleanup_failure_quarantines_slot(tmp_path, monkeypatch):
    process = supervisor()
    original = process._stop_unix
    before = len(process._QUARANTINED_SLOTS)
    def fail(leader):
        original(leader)
        raise process.WorkerCleanupError('forced_cleanup_failure')
    monkeypatch.setattr(process, '_stop_unix', fail)
    try:
        with pytest.raises(process.WorkerCleanupError):
            run('pass', tmp_path)
        with pytest.raises(process.WorkerBusy):
            run('pass', tmp_path)
    finally:
        for slot, _, _ in process._QUARANTINED_SLOTS[before:]:
            if slot.ipc_root is not None:
                shutil.rmtree(slot.ipc_root)
            slot.close()
        del process._QUARANTINED_SLOTS[before:]


@pytest.mark.skipif(os.name == 'nt', reason='Unix cleanup failure injection')
@pytest.mark.parametrize('entry', ['launch', 'reserved', 'probe'])
@pytest.mark.parametrize('failure', ['cleanup', 'os', 'wait'])
def test_uncertain_cleanup_preserves_runtime_and_quarantine(tmp_path, monkeypatch, caplog, capsys,
                                                          entry, failure):
    process = supervisor()
    from app.services.local_ai.environment import LocalAiConfig, probe_environment
    config = LocalAiConfig(Path(sys.executable), tmp_path)
    original_stop = process._stop_unix
    original_materialize = process._materialize_bridge
    before = len(process._QUARANTINED_SLOTS)
    runtimes = []
    stopped = []

    def materialize(root):
        runtimes.append(root)
        (root / 'private-cache').write_bytes(b'private fixture')
        return original_materialize(root)

    def stop(child):
        original_stop(child)
        stopped.append(child)
        if failure == 'os':
            raise PermissionError('patient=PRIVATE /private/SECRET')
        if failure == 'wait':
            raise subprocess.TimeoutExpired('/private/SECRET', 5)
        raise process.WorkerCleanupError('process_tree_cleanup_failed')

    monkeypatch.setattr(process, 'BRIDGE_SOURCE', 'pass')
    monkeypatch.setattr(process, '_materialize_bridge', materialize)
    monkeypatch.setattr(process, '_stop_unix', stop)
    try:
        with pytest.raises(process.WorkerCleanupError) as caught:
            if entry == 'probe':
                probe_environment(config)
            elif entry == 'reserved':
                with process.reserve_worker() as reservation:
                    process._launch(config, 'run', tmp_path, {'protocol': 1},
                        threading.Event(), lambda stage: None, reservation=reservation)
            else:
                process._launch(config, 'run', tmp_path, {'protocol': 1},
                    threading.Event(), lambda stage: None)
        gc.collect()
        runtime, = runtimes
        assert (runtime / 'bridge.py').is_file()
        assert (runtime / 'private-cache').read_bytes() == b'private fixture'
        request = json.loads((runtime / 'manifest.json').read_text())
        assert Path(request['job_root']).is_dir()
        assert runtime.stat().st_mode & 0o777 == 0o700
        assert process._LOCAL_SLOT_LOCK.locked()
        with pytest.raises(process.WorkerBusy):
            run('pass', tmp_path)
        output = capsys.readouterr()
        diagnostic = str(caught.value) + caplog.text + output.out + output.err
        assert all(secret not in diagnostic for secret in ('PRIVATE', 'SECRET', str(runtime)))
    finally:
        # Only this fixture's children have already been confirmed dead.
        added = process._QUARANTINED_SLOTS[before:]
        del process._QUARANTINED_SLOTS[before:]
        for slot, _, child in added:
            assert child in stopped and child.poll() is not None
            child.stdout.close()
            child.stderr.close()
            if slot.ipc_root is not None:
                shutil.rmtree(slot.ipc_root)
            slot.close()
        for runtime in runtimes:
            if runtime.exists():
                shutil.rmtree(runtime.parent if entry == 'probe' else runtime)


@pytest.mark.parametrize('terminal', ['success', 'worker_error', 'cancel', 'timeout',
                                      'callback_error', 'preparation_error', 'spawn_failure'])
def test_launch_confirmed_cleanup_removes_runtime(tmp_path, monkeypatch, terminal):
    process = supervisor()
    from app.services.local_ai.environment import LocalAiConfig
    cancel = threading.Event()
    script = 'print(\'DICOMVISION_AI {"event":"stage","stage":"running"}\', flush=True)\n'
    script += ('raise SystemExit(2)' if terminal == 'worker_error' else
               'import time; time.sleep(60)' if terminal in ('cancel', 'timeout', 'callback_error') else 'pass')
    monkeypatch.setattr(process, 'BRIDGE_SOURCE', script)
    python = Path(sys.executable)
    if terminal == 'spawn_failure':
        python = tmp_path / 'not-executable'
        python.write_bytes(b'fixture')
    config = LocalAiConfig(python, tmp_path, timeout_seconds=.2 if terminal == 'timeout' else 4)

    def stage(value):
        if terminal == 'cancel':
            cancel.set()
        elif terminal == 'callback_error':
            raise LookupError('callback')

    request = {'protocol': object() if terminal == 'preparation_error' else 1}
    expected = {'cancel': process.WorkerCancelled, 'timeout': process.WorkerTimeout,
                'callback_error': LookupError, 'preparation_error': TypeError}.get(terminal)
    if expected:
        with pytest.raises(expected):
            process._launch(config, 'run', tmp_path, request, cancel, stage)
    else:
        result = process._launch(config, 'run', tmp_path, request, cancel, stage)
        assert (result.returncode == 0) == (terminal == 'success')
    assert not list(tmp_path.glob('dicomvision-ai-runtime-*'))
    assert run('pass', tmp_path).returncode == 0


@pytest.mark.parametrize('terminal', ['success', 'worker_error', 'invalid_result', 'cancel', 'timeout'])
def test_probe_owns_scratch_and_publishes_only_completed_result(tmp_path, monkeypatch, terminal):
    process = supervisor()
    from app.services.local_ai.environment import LocalAiConfig
    roots = []
    original = process._materialize_bridge

    def materialize(runtime):
        roots.append(runtime.parent)
        return original(runtime)

    script = '''import json,sys
from pathlib import Path
request = json.loads(Path(sys.argv[2]).read_text())
root = Path(request['job_root'])
(root / 'private-cache').write_bytes(b'private fixture')
(root / 'result.json').write_text('{"protocol":1}')
'''
    if terminal == 'worker_error':
        script += 'raise SystemExit(2)'
    elif terminal == 'invalid_result':
        script += "(root / 'result.json').write_text('x' * 65537)"
    elif terminal == 'timeout':
        script += 'import time; time.sleep(60)'
    monkeypatch.setattr(process, 'BRIDGE_SOURCE', script)
    monkeypatch.setattr(process, '_materialize_bridge', materialize)
    cancel = threading.Event()
    if terminal == 'cancel':
        cancel.set()
    config = LocalAiConfig(Path(sys.executable), tmp_path, probe_timeout_seconds=.2)
    expected = {'cancel': process.WorkerCancelled, 'timeout': process.WorkerTimeout,
                'invalid_result': ValueError}.get(terminal)
    if expected:
        with pytest.raises(expected):
            process._run_probe(config, root=tmp_path, cancel=cancel)
    else:
        result = process._run_probe(config, root=tmp_path)
        assert (result.returncode == 0) == (terminal == 'success')
    assert roots and all(root != tmp_path and not root.exists() for root in roots)
    assert sorted(path.name for path in tmp_path.iterdir()) == (
        ['result.json'] if terminal == 'success' else [])
    if terminal == 'success':
        assert json.loads((tmp_path / 'result.json').read_text()) == {'protocol': 1}
    assert run('pass', tmp_path).returncode == 0


def test_launch_failure_is_redacted_and_releases_slot(tmp_path):
    process = supervisor()
    from app.services.local_ai.environment import LocalAiConfig
    manifest = tmp_path / 'request.json'
    manifest.write_text(json.dumps({'protocol': 1, 'config_generation': 1, 'device': 'cpu', 'organs': ['liver']}))
    (tmp_path / 'source.nrrd').write_bytes(b'fixture')
    executable = tmp_path / 'patient-secret-python'
    executable.write_bytes(b'not executable')
    result = process.run_worker(LocalAiConfig(executable, tmp_path, 1), manifest_path=manifest,
        cancel=threading.Event(), on_stage=lambda stage: None)
    assert result.returncode != 0
    assert result.diagnostic_tail == 'worker_start_failed'
    assert 'patient-secret' not in repr(result)
    assert run('pass', tmp_path).returncode == 0


def test_run_worker_host_manifest_isolation_and_success(tmp_path, monkeypatch):
    process = supervisor()
    from app.services.local_ai.environment import LocalAiConfig
    source = tmp_path / 'source.nrrd'
    source.write_bytes(b'fixture')
    manifest = tmp_path / 'request.json'
    manifest.write_text(json.dumps({'protocol': 1, 'config_generation': 7, 'device': 'mps', 'organs': ['liver']}))
    script = '''import sys,os,json
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode
assert sys.argv[1] == 'run'
assert 'LOCAL_AI_CAPABILITY' not in os.environ
request=json.loads(Path(sys.argv[2]).read_text())
assert set(request)=={'protocol','config_generation','device','organs','weights_path','job_root'}
assert request['config_generation']==7 and request['device']=='mps'
root=Path(request['job_root'])
assert (root/'source.nrrd').read_bytes()==b'fixture'
(root/'scratch-path').write_text(str(Path.cwd()))
print('DICOMVISION_AI {"event":"stage","stage":"running"}',flush=True)
(root/'result.json').write_text('{"fixture":true}')
'''
    monkeypatch.setattr(process, 'BRIDGE_SOURCE', script)
    monkeypatch.setenv('LOCAL_AI_CAPABILITY', 'secret')
    seen = []
    result = process.run_worker(LocalAiConfig(Path(sys.executable), tmp_path, 7),
        manifest_path=manifest, cancel=threading.Event(), on_stage=seen.append)
    assert result.returncode == 0
    assert seen == ['running']
    assert (tmp_path / 'result.json').exists()
    assert source.read_bytes() == b'fixture'
    scratch = Path((tmp_path / 'scratch-path').read_text())
    assert scratch.parent == tmp_path  # Task 6 must budget every job-owned byte.
    assert not scratch.exists()


@pytest.mark.parametrize('client', ['urllib', 'http', 'socket'])
def test_offline_guard_blocks_supported_connections(tmp_path, client):
    supervisor()
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    attempts = {
        'urllib': "import urllib.request; urllib.request.urlopen('https://127.0.0.1:1',timeout=1)",
        'http': "import http.client; http.client.HTTPConnection('127.0.0.1',1,timeout=1).connect()",
        'socket': "import socket; socket.socket().connect(('127.0.0.1',1))",
    }
    code = f"""namespace={{'__name__':'offline_test'}}
exec({BRIDGE_SOURCE!r},namespace)
namespace['install_offline_guard']()
try:
    exec({attempts[client]!r})
except RuntimeError as error:
    if str(error) == 'network_disabled': raise SystemExit(42)
raise SystemExit(0)
"""
    assert run(code, tmp_path).returncode == 42


@pytest.mark.parametrize('assignment_fails', [False, True])
def test_windows_supervisor_owns_suspended_worker_before_polling(tmp_path, monkeypatch, assignment_fails):
    from io import BytesIO
    from types import SimpleNamespace
    process = supervisor()
    from app.services.local_ai import windows_process
    events = []
    class Slot:
        ipc_root = None
        def acquire(self): events.append('lock')
        def close(self): events.append('unlock')
    class Job:
        def __init__(self): events.append('job')
        def attach_and_resume(self, handle):
            assert handle == 123
            events.append('assign_resume')
            if assignment_fails:
                raise OSError('assignment_failed')
        def close(self): events.append('tree_stopped')
    class Child:
        _handle = 123
        stdout = BytesIO()
        stderr = BytesIO()
        def poll(self): events.append('poll'); return 0
        def wait(self, timeout): events.append('wait'); return 0
    def spawn(argv, **options):
        assert options['creationflags'] & 4  # CREATE_SUSPENDED
        assert options['stdin'] == subprocess.DEVNULL
        assert 'shell' not in options
        events.append('spawn')
        return Child()
    monkeypatch.setattr(process, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(process, '_Slot', Slot)
    monkeypatch.setattr(windows_process, 'WindowsJob', Job)
    monkeypatch.setattr(process.subprocess, 'Popen', spawn)
    def execute():
        return process._run_command(['fixture'], cancel=threading.Event(), on_stage=lambda s: None,
                                    timeout=1, cwd=tmp_path, env={})
    if assignment_fails:
        with pytest.raises(OSError, match='assignment_failed'):
            execute()
    else:
        assert execute().returncode == 0
    assert Child.stdout.closed and Child.stderr.closed
    assert events.index('assign_resume') < events.index('poll')
    assert events.index('tree_stopped') < events.index('unlock')


def test_deep_event_cannot_kill_output_reader(tmp_path):
    seen = []
    code = "print('DICOMVISION_AI '+ '['*1800+'0'+']'*1800); print('DICOMVISION_AI {\"event\":\"stage\",\"stage\":\"running\"}')"
    # Exercise the parser with the interpreter's normal recursion limit.
    old_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(1000)
        result = run(code, tmp_path, stage=seen.append)
    finally:
        sys.setrecursionlimit(old_limit)
    assert result.returncode == 0
    assert seen == ['running']


def test_abandoned_windows_slot_cannot_be_reentered_by_same_thread(monkeypatch):
    from types import SimpleNamespace
    process = supervisor()
    from app.services.local_ai import windows_process
    before = len(process._QUARANTINED_SLOTS)
    class Mutex:
        def acquire(self): raise RuntimeError('abandoned_inference_slot')
        def close(self): pass
    monkeypatch.setattr(process, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(windows_process, 'WindowsSlot', Mutex)
    try:
        with pytest.raises(RuntimeError):
            process._Slot().acquire()
        with pytest.raises(process.WorkerBusy):
            process._Slot().acquire()
    finally:
        for slot, _, _ in process._QUARANTINED_SLOTS[before:]:
            slot.close()
        del process._QUARANTINED_SLOTS[before:]


def test_distinct_windows_slots_are_non_reentrant_on_owner_thread(monkeypatch):
    from types import SimpleNamespace
    process = supervisor()
    from app.services.local_ai import windows_process
    class RecursiveMutex:
        # Win32 accepts same-thread ownership through a second named handle.
        def acquire(self): return True
        def close(self): pass
    monkeypatch.setattr(process, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(windows_process, 'WindowsSlot', RecursiveMutex)
    first, second = process._Slot(), process._Slot()
    first.acquire()
    try:
        with pytest.raises(process.WorkerBusy):
            second.acquire()
    finally:
        second.close()
        first.close()
    second.acquire()
    second.close()


@pytest.mark.parametrize('failure', ['busy', 'creation_error'])
def test_failed_os_slot_acquisition_releases_local_ownership(monkeypatch, failure):
    from types import SimpleNamespace
    process = supervisor()
    from app.services.local_ai import windows_process
    calls = []
    class Mutex:
        def __init__(self):
            calls.append('create')
            if len(calls) == 1 and failure == 'creation_error':
                raise OSError('creation_failed')
        def acquire(self): return len(calls) > 1
        def close(self): pass
    monkeypatch.setattr(process, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(windows_process, 'WindowsSlot', Mutex)
    with pytest.raises(process.WorkerBusy if failure == 'busy' else OSError):
        process._Slot().acquire()
    slot = process._Slot()
    slot.acquire()
    slot.close()


def multiprocessing_bridge_source(*, address_mode, fallback):
    """Replace only inference orchestration; retain the real script bootstrap/guard."""
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    fixture = f'''
def ipc_child(shared):
    import socket
    import tempfile
    shared['child_pid'] = os.getpid()
    shared['value'] = 42
    with os.fdopen(shared['fd'].detach(), 'rb') as stream:
        shared['fd_value'] = stream.read().decode('ascii')
    with tempfile.NamedTemporaryFile() as data:
        shared['data_temp'] = str(Path(data.name).parent)
    try:
        socket.socket().connect(('127.0.0.1', 1))
    except RuntimeError as error:
        shared['guarded'] = str(error) == 'network_disabled'
    except OSError:
        shared['guarded'] = False

def main():
    import multiprocessing as mp
    from multiprocessing.managers import SyncManager
    from multiprocessing.reduction import DupFd
    import tempfile
    import traceback
    root = Path(read_json(Path(sys.argv[2]))['job_root'])
    install_offline_guard()
    try:
        context = mp.get_context('spawn')
        address = None
        if {address_mode!r} == 'explicit_short':
            address = str(Path(os.environ.get('DICOMVISION_AI_IPC_DIR', {fallback!r})) / 'listener-fixture')
        with SyncManager(address=address, ctx=context) as manager:
            shared = manager.dict()
            with (root / 'fd-fixture').open('w+b') as stream:
                stream.write(b'private-ipc-fixture')
                stream.seek(0)
                shared['fd'] = DupFd(stream.fileno())
            child = context.Process(target=ipc_child, args=(shared,))
            child.start()
            child.join(5)
            assert child.exitcode == 0
            result = dict(shared)
            del result['fd']
            result.update(address=manager.address, temp=tempfile.gettempdir(),
                          leader_pid=os.getpid(), manager_pid=manager._process.pid)
            (root / 'ipc-result.json').write_text(json.dumps(result))
            assert result['value'] == 42 and result['guarded'] is True
    except BaseException:
        (root / 'fixture-error.txt').write_text(traceback.format_exc())
        raise
'''
    tree = ast.parse(BRIDGE_SOURCE)
    index = next(i for i, node in enumerate(tree.body)
                 if isinstance(node, ast.FunctionDef) and node.name == 'main')
    tree.body[index:index + 1] = ast.parse(fixture).body
    return ast.unparse(tree)


@pytest.mark.skipif(os.name == 'nt', reason='real Unix Manager sockets')
@pytest.mark.parametrize('address_mode', ['default', 'explicit_short'])
@pytest.mark.parametrize('interpreter', ['host', 'external'])
def test_offline_manager_spawn_works_with_deep_job_path(tmp_path, monkeypatch, address_mode, interpreter):
    process = supervisor()
    from app.services.local_ai.environment import LocalAiConfig
    python = sys.executable if interpreter == 'host' else os.environ.get('LOCAL_AI_TEST_PYTHON')
    if not python:
        pytest.skip('set LOCAL_AI_TEST_PYTHON for installed-runtime IPC verification')
    root = tmp_path / ('deep-job-' * 15)
    root.mkdir()
    assert len(os.fsencode(root)) > 104
    with tempfile.TemporaryDirectory(prefix='dvai-test-', dir='/tmp') as fallback:
        monkeypatch.setattr(process, 'BRIDGE_SOURCE', multiprocessing_bridge_source(
            address_mode=address_mode, fallback=fallback))
        result = process._launch(LocalAiConfig(Path(python), root), 'probe', root,
            {'protocol': 1}, threading.Event(), lambda stage: None)
    error = root / 'fixture-error.txt'
    assert result.returncode == 0, error.read_text() if error.exists() else result
    evidence = json.loads((root / 'ipc-result.json').read_text())
    assert evidence['value'] == 42 and evidence['guarded'] is True
    assert evidence['fd_value'] == 'private-ipc-fixture'
    assert len(os.fsencode(evidence['address'])) < 104
    assert Path(evidence['temp']).parent == root
    assert Path(evidence['data_temp']).is_relative_to(root)
    assert not Path(evidence['address']).parent.exists()
    assert_stopped([evidence[name] for name in ('leader_pid', 'manager_pid', 'child_pid')])
    assert run('pass', tmp_path).returncode == 0


@pytest.mark.skipif(os.name == 'nt', reason='Unix IPC directory ownership')
@pytest.mark.parametrize('terminal', ['success', 'worker_error', 'cancel', 'timeout', 'callback_error', 'spawn_failure'])
def test_ipc_directory_cleanup_precedes_unlock(tmp_path, monkeypatch, terminal):
    process = supervisor()
    created = []
    original_create = process.tempfile.mkdtemp
    original_close = process._Slot.close
    def create(*args, **kwargs):
        path = Path(original_create(*args, **kwargs))
        created.append(path)
        assert path.stat().st_uid == os.getuid()
        assert path.stat().st_mode & 0o777 == 0o700
        return str(path)
    def close(slot):
        try:
            assert created, 'supervisor must own a short private IPC directory'
            assert all(not path.exists() for path in created)
            pids = [int(path.read_text()) for path in tmp_path.iterdir()
                    if path.name in ('leader', 'child', 'grandchild')]
            assert_stopped(pids)
        finally:
            original_close(slot)
    monkeypatch.setattr(process.tempfile, 'mkdtemp', create)
    monkeypatch.setattr(process._Slot, 'close', close)
    cancel = threading.Event()
    def stage(value):
        if terminal == 'cancel':
            cancel.set()
        elif terminal == 'callback_error':
            raise LookupError('callback')
    code = tree_code(tmp_path, leader_exits=terminal in ('success', 'worker_error'))
    if terminal == 'worker_error':
        code += '\nraise RuntimeError("private fixture error")'
    argv = ['/missing-local-ai-test-executable'] if terminal == 'spawn_failure' else command(code)
    def execute():
        return process._run_command(argv, cancel=cancel, on_stage=stage,
            timeout=.5 if terminal == 'timeout' else 4, cwd=tmp_path, env=os.environ.copy())
    expected = {'cancel': process.WorkerCancelled, 'timeout': process.WorkerTimeout,
                'callback_error': LookupError}.get(terminal)
    if expected:
        with pytest.raises(expected):
            execute()
    else:
        result = execute()
        assert (result.returncode == 0) == (terminal == 'success')
    assert created


@pytest.mark.skipif(os.name == 'nt', reason='Unix private IPC boundary')
@pytest.mark.parametrize('invalid', ['permissions', 'symlink', 'owner'])
def test_offline_guard_rejects_unowned_ipc_directory(tmp_path, invalid):
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    code = f'''import os
from pathlib import Path
namespace={{'__name__':'offline_test'}}
exec({BRIDGE_SOURCE!r},namespace)
root=Path(os.environ['DICOMVISION_AI_IPC_DIR'])
original_uid=os.getuid
if {invalid!r} == 'permissions': root.chmod(0o755)
if {invalid!r} == 'owner': os.getuid=lambda: original_uid()+1
if {invalid!r} == 'symlink':
    alias=root.parent/(root.name+'-alias')
    alias.symlink_to(root, target_is_directory=True)
    os.environ['DICOMVISION_AI_IPC_DIR']=str(alias)
try:
    try:
        namespace['install_offline_guard']()
    except ValueError as error:
        assert str(error)=='invalid_manifest'
        raise SystemExit(42)
finally:
    os.getuid=original_uid
    root.chmod(0o700)
    if {invalid!r} == 'symlink': alias.unlink()
'''
    assert run(code, tmp_path).returncode == 42


@pytest.mark.skipif(os.name == 'nt', reason='Unix private IPC boundary')
@pytest.mark.parametrize('connection', ['foreign', 'symlink', 'traversal', 'abstract',
                                      'tcp', 'ipv6', 'udp', 'sendmsg', 'dns', 'bind'])
def test_offline_guard_denies_nonprivate_ipc_and_inet(tmp_path, connection):
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    attempts = {
        'foreign': "socket.socket(socket.AF_UNIX).connect(str(foreign))",
        'symlink': "socket.socket(socket.AF_UNIX).connect(str(alias))",
        'traversal': "socket.socket(socket.AF_UNIX).connect(str(root / '..' / foreign.parent.name / foreign.name))",
        'abstract': "socket.socket(socket.AF_UNIX).connect(b'\\0foreign')",
        'tcp': "socket.socket().connect(('127.0.0.1', 1))",
        'ipv6': "socket.socket(socket.AF_INET6).connect(('::1', 1))",
        'udp': "socket.socket(type=socket.SOCK_DGRAM).sendto(b'test', ('127.0.0.1', 1))",
        'sendmsg': "socket.socket(type=socket.SOCK_DGRAM).sendmsg([b'test'], [], 0, ('127.0.0.1', 1))",
        'dns': "socket.getaddrinfo('localhost', 1)",
        'bind': "socket.socket().bind(('127.0.0.1', 0))",
    }
    code = f'''import os,socket,tempfile
from pathlib import Path
namespace={{'__name__':'offline_test'}}
exec({BRIDGE_SOURCE!r},namespace)
root=Path(os.environ['DICOMVISION_AI_IPC_DIR'])
with tempfile.TemporaryDirectory(prefix='dvai-foreign-',dir='/tmp') as directory:
    foreign=Path(directory)/'listener-foreign'
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(foreign)); server.listen()
        alias=root/'listener-alias'; alias.symlink_to(foreign)
        namespace['install_offline_guard']()
        try:
            exec({attempts[connection]!r})
        except RuntimeError as error:
            assert str(error)=='network_disabled'
            raise SystemExit(42)
'''
    assert run(code, tmp_path).returncode == 42


def test_ipc_cleanup_failure_quarantines_slot_without_path_leak(tmp_path, monkeypatch):
    process = supervisor()
    original = process.shutil.rmtree
    before = len(process._QUARANTINED_SLOTS)
    def fail(path):
        raise OSError(f'private control path: {path}')
    monkeypatch.setattr(process.shutil, 'rmtree', fail)
    try:
        with pytest.raises(process.WorkerCleanupError, match='^ipc_cleanup_failed$'):
            run('pass', tmp_path)
        slot, _, leader = process._QUARANTINED_SLOTS[-1]
        assert leader.poll() == 0 and slot.ipc_root.is_dir()
        with pytest.raises(process.WorkerBusy):
            run('pass', tmp_path)
    finally:
        for slot, _, _ in process._QUARANTINED_SLOTS[before:]:
            original(slot.ipc_root)
            slot.close()
        del process._QUARANTINED_SLOTS[before:]


def test_tensor_ipc_guard_is_lazy_and_precedes_registered_reducers(tmp_path):
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    code = f'''import sys
from types import SimpleNamespace
from pathlib import Path
from multiprocessing.reduction import ForkingPickler
exec({BRIDGE_SOURCE!r}, {{'__name__': '__mp_main__'}})
assert 'torch' not in sys.modules
class Tensor: pass
class Parameter(Tensor): pass
class UntypedStorage: pass
class TypedStorage: pass
sys.modules['torch'] = SimpleNamespace(Tensor=Tensor, UntypedStorage=UntypedStorage,
    storage=SimpleNamespace(TypedStorage=TypedStorage))
def reduction(value):
    Path('native-reducer-entered').touch()
    return str, ('unexpected IPC',)
for kind in (Tensor, Parameter, UntypedStorage, TypedStorage):
    ForkingPickler.register(kind, reduction)  # Even reducers registered after the guard.
    try:
        ForkingPickler.dumps({{'payload': kind()}})
    except RuntimeError as error:
        assert str(error) == 'incompatible_api'
    else:
        raise AssertionError('Tensor/storage IPC was accepted')
assert ForkingPickler.loads(ForkingPickler.dumps({{'value': 17}})) == {{'value': 17}}
'''
    result = run(code, tmp_path)
    assert not (tmp_path / 'native-reducer-entered').exists(), 'IPC reducer was reached'
    assert result.returncode == 0, result.diagnostic_tail


def test_tensor_ipc_guard_rejects_unknown_pickler_override(tmp_path):
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    code = f'''from multiprocessing.reduction import ForkingPickler
ForkingPickler.reducer_override = lambda self, value: NotImplemented
exec({BRIDGE_SOURCE!r}, {{'__name__': '__mp_main__'}})
'''
    result = run(code, tmp_path)
    assert result.returncode == 1
    assert result.diagnostic_tail == 'incompatible_api'


def native_manager_pids():
    rows = subprocess.check_output(['/bin/ps', '-axo', 'pid=,comm='], text=True)
    return {int(parts[0]) for row in rows.splitlines()
            if len(parts := row.split(None, 1)) == 2 and Path(parts[1]).name == 'torch_shm_manager'}


@pytest.mark.skipif(os.name == 'nt', reason='real Unix process/native socket observation')
@pytest.mark.parametrize('terminal', ['normal', 'cancel', 'timeout', 'completed_leader'])
def test_installed_tensor_ipc_rejected_before_native_sharing_in_spawn(monkeypatch, terminal):
    python = os.environ.get('LOCAL_AI_TEST_PYTHON')
    if not python:
        pytest.skip('Set LOCAL_AI_TEST_PYTHON for installed Tensor IPC verification')
    process = supervisor()
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    fixture = '''
def check_tensor_ipc(send):
    import torch
    tensor = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    values = [tensor, torch.nn.Parameter(tensor), tensor.untyped_storage(), tensor._typed_storage()]
    original = torch.UntypedStorage._share_filename_cpu_
    def forbidden_native(*args, **kwargs):
        Path('native-entry').touch()
        raise AssertionError('native sharing boundary reached')
    # RED stays safe: intercept below the real reducers, before native launch.
    torch.UntypedStorage._share_filename_cpu_ = forbidden_native
    try:
        for value in values:
            try:
                send({'payload': value})
            except RuntimeError as error:
                assert str(error) == 'incompatible_api'
            else:
                raise AssertionError('Tensor/storage IPC accepted')
    finally:
        torch.UntypedStorage._share_filename_cpu_ = original
    # Only reached after all safety assertions passed. Now exercise the real
    # installed native entry point unchanged; the guard must preempt it too.
    for value in values:
        try:
            send({'payload': value})
        except RuntimeError as error:
            assert str(error) == 'incompatible_api'
        else:
            raise AssertionError('real Tensor/storage IPC accepted')

def tensor_child(queue):
    import time
    Path('child-pid').write_text(str(os.getpid()))
    check_tensor_ipc(queue.put)
    queue.put({'checked': 8})
    if TERMINAL != 'normal':
        time.sleep(90)

def main():
    import multiprocessing as mp
    from multiprocessing.reduction import ForkingPickler
    import time
    import traceback
    try:
        check_tensor_ipc(ForkingPickler.dumps)
        context = mp.get_context('spawn')
        with context.Manager() as manager:
            queue = manager.Queue(1)
            child = context.Process(target=tensor_child, args=(queue,))
            child.start()
            # Spawn imports the installed native Torch runtime a second time.
            assert queue.get(timeout=30) == {'checked': 8}
            Path('pids.json').write_text(json.dumps([os.getpid(), manager._process.pid, child.pid]))
            event('stage', stage='running')
            if TERMINAL == 'completed_leader':
                os._exit(0)
            if TERMINAL != 'normal':
                time.sleep(90)
            child.join(5)
            assert child.exitcode == 0
    except BaseException:
        Path('fixture-error.txt').write_text(traceback.format_exc())
        raise
'''.replace('TERMINAL', repr(terminal))
    tree = ast.parse(BRIDGE_SOURCE)
    index = next(i for i, node in enumerate(tree.body)
                 if isinstance(node, ast.FunctionDef) and node.name == 'main')
    tree.body[index:index + 1] = ast.parse(fixture).body
    before = native_manager_pids()
    # Never repeat the unsafe long native pathname test, even during RED.
    with tempfile.TemporaryDirectory(prefix='dvt-', dir='/tmp') as folder:
        root = Path(folder).resolve()
        assert len(os.fsencode(root)) < 40
        script = root / 'bridge.py'
        script.write_text(ast.unparse(tree))
        cancel = threading.Event()
        stages = []
        def stage(value):
            stages.append(value)
            assert native_manager_pids() <= before
            if terminal == 'cancel':
                cancel.set()
        original_close = process._Slot.close
        def close(slot):
            try:
                assert native_manager_pids() <= before
                if (root / 'pids.json').exists():
                    assert_stopped(json.loads((root / 'pids.json').read_text()))
                with pytest.raises(process.WorkerBusy):
                    process._Slot().acquire()
            finally:
                original_close(slot)
        monkeypatch.setattr(process._Slot, 'close', close)
        def execute():
            return process._run_command([python, '-I', '-B', str(script)], cancel=cancel,
                on_stage=stage, timeout=40 if terminal == 'timeout' else 60,
                cwd=root, env=process._worker_environment(root))
        expected = {'cancel': process.WorkerCancelled, 'timeout': process.WorkerTimeout}.get(terminal)
        if expected:
            with pytest.raises(expected):
                execute()
        else:
            result = execute()
            error = root / 'fixture-error.txt'
            assert result.returncode == 0, error.read_text() if error.exists() else result
        assert stages == ['running']
        assert not (root / 'native-entry').exists()
        assert not list(root.rglob('torch-shm-dir-*'))
        assert not any(stat.S_ISSOCK(path.lstat().st_mode) for path in root.rglob('*'))
        assert not any(stat.S_ISSOCK(path.lstat().st_mode)
                       for path in root.parent.glob(root.name + '*'))
        assert native_manager_pids() <= before
