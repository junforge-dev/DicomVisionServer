import errno
import hashlib
import os
import sys
import zipfile
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import desktop_entry
from app.services.local_ai import managed_tools as mgr, nodules, nodule_worker
from app.services.local_ai.process import WorkerBusy, WorkerCancelled, WorkerCleanupError, WorkerTimeout


REPORT = dict(model='lung_nodule_ct_detection', bundle_version='0.6.10', torch_version='2.15.0',
              monai_version='1.5.1', devices=['cpu'])


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail('test attempted external provisioning')
    monkeypatch.setattr(mgr, '_download', forbidden)
    monkeypatch.setattr(mgr, '_run_command', forbidden)
    probe = Mock(return_value=dict(REPORT))
    monkeypatch.setattr(nodules, 'probe_runtime', probe)
    return probe


@pytest.mark.parametrize('system,machine,version,key', [
    ('Darwin', 'arm64', '14.0', 'darwin-arm64'), ('Windows', 'AMD64', '', 'windows-amd64'),
    ('Darwin', 'arm64', '13.6', None), ('Darwin', 'x86_64', '15.0', None),
    ('Linux', 'x86_64', '', None), ('Windows', 'ARM64', '', None)])
def test_platforms(monkeypatch, system, machine, version, key):
    monkeypatch.setattr(mgr.platform, 'system', lambda: system)
    monkeypatch.setattr(mgr.platform, 'machine', lambda: machine)
    monkeypatch.setattr(mgr.platform, 'mac_ver', lambda: (version, (), ''))
    assert mgr.target('nodules') == key


@pytest.mark.parametrize('key,digest', [
    ('darwin-arm64', 'b651717a66c07bcfa2dfba8076816304c311ea955f74e5a22627d58ea09f7a6d'),
    ('windows-amd64', '5d0172bdf72766a322e3bef47a2643c0fc40304d6fd915da14040694fd39e9f7')])
@pytest.mark.parametrize('transport_failure', [False, True])
def test_build_uses_exact_voxplane_lock_and_pinned_worker_bundle(tmp_path, monkeypatch, key, digest, transport_failure):
    lock = mgr.ASSETS / f'nodules-{key}.txt'
    assert hashlib.sha256(lock.read_bytes()).hexdigest() == digest
    folder = tmp_path / 'generation'
    folder.mkdir()
    event = Event()
    assets = []
    def download(url, sha, dest, cancel, **kw):
        assert cancel is event
        if dest.name == 'uv.whl':
            with zipfile.ZipFile(dest, 'w') as wheel:
                wheel.writestr('uv-0.11.26.data/scripts/' + ('uv.exe' if os.name == 'nt' else 'uv'), b'stub')
        else:
            assets.append((url, sha, dest.relative_to(folder / 'models').as_posix()))
            assert dest.parent.is_dir()
    commands, indices, stages = [], [], []
    def run(cmd, **kwargs):
        commands.append(cmd[1:])
        indices.append(kwargs['env']['UV_DEFAULT_INDEX'])
        if len(commands) == 3 and transport_failure:
            assert kwargs['classify_uv_network']
            return SimpleNamespace(returncode=2, diagnostic_tail='uv_transport_failure')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(mgr, '_download', download)
    monkeypatch.setattr(mgr, '_run_command', run)
    mgr._build(tmp_path, folder, key, event, stages.append, 'nodules')
    assert commands[0] == ['python', 'install', '3.12.13', '--no-bin', '--no-registry']
    assert '--require-hashes' in commands[2] and commands[2][-1] == str(lock)
    assert indices[:3] == ['https://pypi.org/simple'] * 3
    if transport_failure:
        assert commands[3:] == [commands[2]]
        assert indices[3:] == ['https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple']
        assert 'dependencies-mirror' in stages
    else:
        assert len(commands) == 3
    base = f'https://huggingface.co/MONAI/{nodule_worker.MODEL}/resolve/{nodule_worker.REVISION}/'
    assert sorted(assets) == [(base + name + '?download=true', sha, name) for name, sha in (
        ('configs/inference.json', nodule_worker.CONFIG_SHA), ('models/model.pt', nodule_worker.WEIGHT_SHA))]


@pytest.fixture
def generation(tmp_path, monkeypatch):
    monkeypatch.setattr(mgr, 'target', lambda tool: 'darwin-arm64')
    monkeypatch.setattr(mgr.shutil, 'disk_usage', lambda _: SimpleNamespace(free=4 << 30))
    builds = []
    def build(root, folder, key, cancel, progress, tool):
        assert tool == 'nodules'
        builds.append(folder)
        path = mgr.interpreter(folder)
        path.parent.mkdir(parents=True)
        path.touch()
    monkeypatch.setattr(mgr, '_build', build)
    return builds


def test_probe_on_staging_and_on_reuse(tmp_path, isolated, generation):
    event = Event()
    isolated.return_value = dict(REPORT, devices=['cpu', 'cuda'])
    python = mgr.install(tmp_path, tool='nodules', cancel=event)
    assert mgr.install(tmp_path, tool='nodules', cancel=event) == python
    assert len(generation) == 1 and isolated.call_count == 2
    for call in isolated.call_args_list:
        assert call.kwargs == dict(python=python, bundle=python.parents[2] / 'models', cancel=event, admission=None)


@pytest.mark.parametrize('change', [dict(torch_version='2.15.1'), dict(monai_version='1.5.0'),
                                    dict(bundle_version='0.6.9'), dict(model='other'), dict(devices=['cuda'])])
def test_wrong_probe_requests_repair_and_keeps_old_until_verified(tmp_path, isolated, generation, change):
    old = mgr.install(tmp_path, tool='nodules')
    isolated.side_effect = [dict(REPORT, **change), dict(REPORT, **change)]
    stages = []
    with pytest.raises(mgr.SegmentationValidationError):
        mgr.install(tmp_path, tool='nodules', progress=stages.append)
    assert 'repair' in stages and len(generation) == 2
    assert not generation[-1].exists() and mgr.current(tmp_path, 'nodules') == old


@pytest.mark.parametrize('exc', [WorkerBusy, WorkerCancelled, WorkerTimeout, WorkerCleanupError])
def test_transient_probe_failures_never_start_repair(tmp_path, isolated, generation, exc):
    old = mgr.install(tmp_path, tool='nodules')
    isolated.side_effect = exc('redacted')
    with pytest.raises(exc):
        mgr.install(tmp_path, tool='nodules')
    assert len(generation) == 1 and mgr.current(tmp_path, 'nodules') == old
    with mgr.install_lock(tmp_path, 'nodules'), pytest.raises(mgr.InstallBusy):
        mgr.install(tmp_path, tool='nodules')
    assert len(generation) == 1


def test_space_limit_before_any_build(tmp_path, generation, monkeypatch):
    monkeypatch.setattr(mgr.shutil, 'disk_usage', lambda _: SimpleNamespace(free=(4 << 30) - 1))
    with pytest.raises(OSError, match='4 GiB'):
        mgr.install(tmp_path, tool='nodules')
    assert not generation


@pytest.mark.parametrize('failure', ['bad-executable', 'phantom-mismatch', 'missing-bundle'])
def test_replaces_only_the_broken_generation(tmp_path, generation, isolated, failure):
    old = mgr.install(tmp_path, tool='nodules')
    errors = {
        'bad-executable': OSError(errno.ENOEXEC, 'exec format error', str(old)),
        'phantom-mismatch': mgr.SegmentationValidationError('nodule-self-test-failed', 'redacted'),
        'missing-bundle': mgr.SegmentationValidationError('model_unavailable', 'redacted'),
    }
    isolated.side_effect = [errors[failure], dict(REPORT)]
    stages = []
    fresh = mgr.install(tmp_path, tool='nodules', progress=stages.append)
    assert stages.count('repair') == 1 and len(generation) == 2
    assert old.is_file() and old != fresh == mgr.current(tmp_path, 'nodules')


def test_cancel_during_successful_reuse_probe_does_not_repair(tmp_path, generation, isolated):
    old = mgr.install(tmp_path, tool='nodules')
    event = Event()
    def cancel(**kw):
        event.set()
        return REPORT
    isolated.side_effect = cancel
    with pytest.raises(InterruptedError):
        mgr.install(tmp_path, tool='nodules', cancel=event)
    assert len(generation) == 1 and mgr.current(tmp_path, 'nodules') == old


def test_desktop_entry_routes_without_starting_server(monkeypatch):
    cli = Mock()
    monkeypatch.setattr(mgr, 'cli', cli)
    monkeypatch.setattr(sys, 'argv', ['desktop_entry.py', '--install-nodules', '--repair'])
    monkeypatch.setitem(sys.modules, 'app.main', SimpleNamespace(app=None))
    monkeypatch.setitem(sys.modules, 'uvicorn', SimpleNamespace(run=lambda *a, **kw: pytest.fail('server started')))
    desktop_entry.main()
    cli.assert_called_once_with(['--repair'], 'nodules')
