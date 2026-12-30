"""Admission is testable without importing inference dependencies into the host."""
from contextlib import nullcontext
import hashlib
import json
import os
import platform
import sys
import threading
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest


@pytest.fixture
def worker():
    from app.services.local_ai.bridge import BRIDGE_SOURCE, OFFLINE_WORKER_SOURCE
    from app.services.local_ai.cpu_memory import CPU_WORKER_SOURCE

    # The supplemental source ships only in the Darwin TotalSegmentator bridge.
    ns = {'__name__': 'bounded_cpu_test'}
    exec(OFFLINE_WORKER_SOURCE + CPU_WORKER_SOURCE, ns)
    assert '_bounded_conv3d' not in OFFLINE_WORKER_SOURCE
    assert ('_bounded_conv3d' in BRIDGE_SOURCE) == (ns['sys'].platform == 'darwin')
    return ns


def test_cpu_profile_is_pinned_separately_from_future_installer_updates(worker):
    from app.services.local_ai import managed_tools
    assert worker['_CPU_PROFILE'] == managed_tools._profile('darwin-arm64', 'totalseg')
    assert worker['_CPU_DIGESTS'] == managed_tools.MODEL_DIGESTS
    assert worker['_CPU_PATCH'] == (112, 112, 128)
    assert len(worker['_CPU_TARGETS']) == 6


@pytest.fixture
def install(worker, tmp_path):
    owner = tmp_path / 'totalseg'
    root = owner / ('f' * 32)
    executable = root / 'venv/bin/python'
    executable.parent.mkdir(parents=True)
    executable.touch()
    record = dict(target='darwin-arm64', profile=worker['_CPU_PROFILE'], generation=root.name)
    (owner / 'current.json').write_text(json.dumps(record))
    folder = root / 'models' / worker['MODEL'] / worker['TRAINER']
    (folder / 'fold_0').mkdir(parents=True)
    for name in worker['_CPU_DIGESTS']:
        (folder / name).write_text(name)
        worker['_CPU_DIGESTS'][name] = hashlib.sha256(name.encode()).hexdigest()
    return Obj(root=root, record=record, weights=root / 'models', exe=executable, folder=folder)


@pytest.mark.parametrize('change', [
    None, 'generation', 'target', 'profile', 'standalone', 'missing', 'malformed',
    'weights_root', 'python', 'link', 'checkpoint', 'plans', 'dataset',
])
def test_only_current_registered_matching_pair_is_eligible(worker, install, change):
    record = install.root.parent / 'current.json'
    if change in install.record:
        install.record[change] = '0' * 32
        record.write_text(json.dumps(install.record))
    if change == 'standalone':
        install.exe = install.root / 'bin/python'
    if change == 'python':
        install.exe = install.exe.with_name('python3.12')
    if change == 'missing':
        record.unlink()
    if change == 'malformed':
        record.write_text('{"profile":')
    if change == 'weights_root':
        install.weights = install.root.parent / 'models'
    if change == 'link':
        path = install.folder / 'plans.json'
        path.rename(install.root / 'original')
        try:
            path.symlink_to(install.root / 'original')
        except OSError:
            pytest.skip('Creating symlinks unavailable')
    if change in {'checkpoint', 'plans', 'dataset'}:
        target = next(name for name in worker['_CPU_DIGESTS'] if change in name)
        (install.folder / target).write_text('different')
    assert worker['_cpu_install_matches'](install.exe, install.weights) is (change is None)


@pytest.mark.parametrize('change', [
    None, 'cuda', 'mps', 'do_on_device', 'mirroring', 'unweighted', 'channels', 'patch',
    'two_windows', 'offset', 'step', 'incomplete', 'training', 'other_architecture',
])
def test_exact_single_cpu_patch_only(worker, change):
    size = worker['_CPU_PATCH']
    net = type('PlainConvUNet', (), {
        '__module__': 'dynamic_network_architectures.architectures.unet',
    })()
    net.training = change == 'training'
    predictor = Obj(
        network=Obj(training=False) if change == 'other_architecture' else net,
        device=Obj(type=change if change in ('cuda', 'mps') else 'cpu'),
        configuration_manager=Obj(patch_size=(96, 96, 96) if change == 'patch' else size),
        label_manager=Obj(num_segmentation_heads=117 if change == 'channels' else 118),
        perform_everything_on_device=change == 'do_on_device',
        use_gaussian=change != 'unweighted', use_mirroring=change == 'mirroring',
    )
    slices = [(slice(None), *(slice(0, n) for n in size))]
    if change == 'two_windows':
        slices *= 2
    if change in ('offset', 'step', 'incomplete'):
        slices[0] = (*slices[0][:-1], {
            'offset': slice(1, 129), 'step': slice(0, 128, 2), 'incomplete': slice(0, 127),
        }[change])
    assert worker['_cpu_patch_matches'](predictor, slices) is (change is None)


def test_unmanaged_host_declines_without_inspecting_network_or_loading_weights(worker):
    worker['sys'] = Obj(platform='darwin', flags=Obj(isolated=False, dont_write_bytecode=False))
    assert isinstance(worker['_cpu_scope'](Obj(device=Obj(type='cpu')), None, []), nullcontext)


@pytest.mark.parametrize('change', [
    None, 'py', 'arch', 'torch', 'commit', 'mkldnn', 'blas', 'grad', 'inference',
    'autocast', 'threads', 'nnunetv2', 'TotalSegmentator', 'dynamic-network-architectures',
])
def test_unverified_runtime_or_precision_retains_original_path(worker, change):
    versions = {'TotalSegmentator': '2.18.0', 'nnunetv2': '2.8.1', 'dynamic-network-architectures': '0.4.4'}
    if change in versions:
        versions[change] = 'future'
    worker['importlib'] = Obj(metadata=Obj(version=versions.__getitem__))
    worker['sys'] = Obj(version_info=(3, 12, 11 if change == 'py' else 13))
    torch = Obj(
        __version__='2.14.0' if change == 'torch' else '2.14.1',
        version=Obj(git_version='other' if change == 'commit' else '5c4886908584029761b579af026dcfb627c84070'),
        backends=Obj(mkldnn=Obj(is_available=lambda: change == 'mkldnn')),
        __config__=Obj(show=lambda: 'BLAS_INFO=mkl' if change == 'blas' else 'BLAS_INFO=accelerate'),
        is_inference_mode_enabled=lambda: change != 'inference',
        is_grad_enabled=lambda: change == 'grad',
        is_autocast_enabled=lambda backend: backend == 'cpu' and change == 'autocast',
        get_num_threads=lambda: 1 if change == 'threads' else 8,
    )
    machine = 'x86_64' if change == 'arch' else 'arm64'
    assert worker['_cpu_runtime_matches'](torch, machine) is (change is None)


@pytest.mark.parametrize('change', [
    None, 'missing', 'prefix', 'generation', 'runtime', 'other_patch', 'tensor_type',
    'shape', 'dtype', 'tensor_device', 'device', 'platform', 'bytecode',
])
def test_scope_admission_precedes_dispatch(worker, install, monkeypatch, change):
    worker['sys'] = Obj(
        executable=install.exe, prefix=install.root if change == 'prefix' else install.root / 'venv',
        flags=Obj(isolated=True, dont_write_bytecode=change != 'bytecode'),
        platform='linux' if change == 'platform' else 'darwin',
    )
    worker['os'] = Obj(environ={} if change == 'missing' else {'TOTALSEG_WEIGHTS_PATH': str(install.weights)})
    if change == 'generation':
        (install.root.parent / 'current.json').unlink()
    data = Obj(dtype='half' if change == 'dtype' else 'float',
               shape=(1, 2, 3, 4) if change == 'shape' else (1, 112, 112, 128),
               device=Obj(type='mps' if change == 'tensor_device' else 'cpu'))
    predictor = Obj(device=Obj(type='mps' if change == 'device' else 'cpu'), network=object())
    monkeypatch.setitem(sys.modules, 'torch', Obj(Tensor=Obj, float32='float'))
    worker['_cpu_runtime_matches'] = lambda *args: change != 'runtime'
    worker['_cpu_patch_matches'] = lambda *args: change != 'other_patch'
    worker['_cpu_operators'] = lambda network, targets: (network, targets)
    selected = worker['_cpu_scope'](predictor, object() if change == 'tensor_type' else data, [])
    if change is None:
        assert selected == (predictor.network, worker['_CPU_TARGETS'])
    else:
        assert isinstance(selected, nullcontext)


@pytest.mark.skipif(sys.platform != 'darwin' or platform.machine() != 'arm64',
                    reason='Apple silicon CPU worker')
@pytest.mark.parametrize('threads', (1, 8))
def test_installed_cpu_worker_preserves_all_bits_and_unwinds(tmp_path, threads):
    python = os.environ.get('LOCAL_AI_TEST_PYTHON')
    if not python:
        pytest.skip('Set LOCAL_AI_TEST_PYTHON for installed-runtime synthetic CPU tests')
    from app.services.local_ai.process import _materialize_bridge, _run_command, _worker_environment

    _materialize_bridge(tmp_path)
    script = Path(__file__).with_name('support') / 'cpu_memory_worker.py'
    result = _run_command([python, '-I', '-B', str(script), str(threads)],
                          cancel=threading.Event(), on_stage=lambda stage: None, timeout=45,
                          cwd=tmp_path, env=_worker_environment(tmp_path))
    assert result.returncode == 0, result.diagnostic_tail
    audit = json.loads((tmp_path / 'audit.json').read_text())
    counts = [5 * cout * d * h * w for _, cout, d, h, w in (
        (32, 32, 16, 14, 16), (64, 64, 8, 7, 8), (128, 64, 8, 7, 8),
        (64, 64, 8, 7, 8), (64, 32, 16, 14, 16), (32, 32, 16, 14, 16),
    )]
    eligible = audit.pop('runtimeMatches')
    if threads == 1:
        assert not eligible
    assert audit == {'threads': threads, 'totals': [*counts, 2114560, 2114560], 'added': 396480}
