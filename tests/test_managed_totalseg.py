from threading import Event
from types import SimpleNamespace
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pytest

from app.services.local_ai import managed_tools as mgr


@pytest.mark.parametrize('fault', [None, 'changed', 'missing', 'cancel'])
def test_reuse_only_complete_verified_weights_without_touching_source(tmp_path, fault):
    old, new = tmp_path / 'old', tmp_path / 'generation/models'
    (old / 'fold').mkdir(parents=True)
    new.parent.mkdir()
    blobs = {'plans.json': b'plan', 'fold/weights': b'weights'}
    digests = {k: hashlib.sha256(v).hexdigest() for k,v in blobs.items()}
    for k, v in blobs.items():
        (old / k).write_bytes(v)
    if fault == 'missing':
        (old / 'fold/weights').unlink()
    if fault == 'changed':
        (old / 'fold/weights').write_bytes(b'changed')
    event = Event()
    if fault == 'cancel':
        event.set()
        with pytest.raises(InterruptedError):
            mgr._reuse_weights(old, new, digests, event)
    else:
        assert mgr._reuse_weights(old, new, digests, event) == (fault is None)
    if fault is None:
        assert {k:(new / k).read_bytes() for k in blobs} == blobs
        (new / 'plans.json').write_bytes(b'new')
    else:
        assert not list(new.parent.iterdir())
    assert (old / 'plans.json').read_bytes() == b'plan'


def test_extracts_only_verified_model_files(tmp_path, monkeypatch):
    archive = tmp_path / 'model.zip'
    digests = {'fold_0/checkpoint_final.pth': hashlib.sha256(b'checkpoint').hexdigest()}
    monkeypatch.setattr(mgr, 'MODEL_DIGESTS', digests)
    name = f'{mgr.MODEL}/{mgr.TRAINER}/fold_0/checkpoint_final.pth'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('../discarded', b'ignore')
        z.writestr(name, b'checkpoint')
    mgr.extract_model(archive, tmp_path / 'models', Event())
    assert (tmp_path / 'models' / name).read_bytes() == b'checkpoint'
    assert not (tmp_path / 'discarded').exists()
    (tmp_path / 'models' / name).write_bytes(b'checkpoinX')
    with pytest.raises(mgr.SegmentationValidationError):
        mgr.verify_model(tmp_path / 'models', Event())


@pytest.mark.parametrize('intact', [True, False])
def test_configured_ct_weights_avoid_download_only_when_they_match(tmp_path, monkeypatch, intact):
    old, new = tmp_path / 'old', tmp_path / 'new'
    directory = old / mgr.MODEL / mgr.TRAINER
    directory.mkdir(parents=True)
    new.mkdir()
    reference = b'original weights'
    original = reference if intact else b'changed weights'
    (directory / 'p').write_bytes(original)
    monkeypatch.setenv('LOCAL_AI_WEIGHTS_PATH', str(directory))
    monkeypatch.setattr(mgr, 'MODEL_DIGESTS', {'p': hashlib.sha256(reference).hexdigest()})
    calls = []
    def download(url, sha, path, *args, **kwargs):
        assert url == mgr.MODEL_URL and sha == mgr.MODEL_ZIP_SHA
        calls.append(url)
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr(f'{mgr.MODEL}/{mgr.TRAINER}/p', reference)
    monkeypatch.setattr(mgr, '_download', download)
    mgr._prepare_weights(tmp_path, new, Event(), lambda _: None, 'totalseg')
    assert len(calls) == int(not intact)
    assert not (new / 'model.zip').exists()
    assert (new / 'models' / mgr.MODEL / mgr.TRAINER / 'p').read_bytes() == reference
    assert (directory / 'p').read_bytes() == original


def test_independent_tool_generation_and_repair(tmp_path, monkeypatch):
    monkeypatch.setattr(mgr, 'target', lambda tool: 'darwin-arm64')
    usage = SimpleNamespace(free=(10 << 30) - 1)
    monkeypatch.setattr(mgr.shutil, 'disk_usage', lambda _: usage)
    built = []

    def build(root, folder, platform, cancel, progress, tool):
        built.append(tool)
        python = mgr.interpreter(folder)
        python.parent.mkdir(parents=True)
        python.touch(mode=0o700)
    monkeypatch.setattr(mgr, '_build', build)
    monkeypatch.setattr(mgr, '_verify', lambda *args: None)
    radio = mgr.install(tmp_path)
    with pytest.raises(OSError, match='10 GiB free space'):
        mgr.install(tmp_path, tool='totalseg')
    assert built == ['radiomics'] and mgr.current(tmp_path, 'totalseg') is None
    usage.free += 1
    total = mgr.install(tmp_path, tool='totalseg')
    assert total != radio and mgr.current(tmp_path, 'totalseg') == total
    with mgr.install_lock(tmp_path,'totalseg'):
        assert mgr.install(tmp_path) == radio
        with pytest.raises(mgr.InstallBusy):
            mgr.install(tmp_path, tool='totalseg')
    monkeypatch.setattr(mgr, '_verify', lambda *args: (_ for _ in ()).throw(RuntimeError('busy')))
    with pytest.raises(RuntimeError):
        mgr.install(tmp_path, tool='totalseg', repair=True)
    assert mgr.current(tmp_path, 'totalseg') == total and mgr.current(tmp_path) == radio


@pytest.mark.parametrize('machine,version,expected', [('arm64','14.0','darwin-arm64'),('arm64','13.6',None),('x86_64','15.0',None)])
def test_totalseg_requires_supported_torch_platform(monkeypatch, machine, version, expected):
    monkeypatch.setattr(mgr.platform, 'system', lambda: 'Darwin')
    monkeypatch.setattr(mgr.platform, 'machine', lambda: machine)
    monkeypatch.setattr(mgr.platform, 'mac_ver', lambda: (version, (), ''))
    assert mgr.target('totalseg') == expected


def test_install_verifies_a_slow_first_native_import(tmp_path, monkeypatch):
    from app.services.local_ai import process

    python = mgr.interpreter(tmp_path)
    python.parent.mkdir(parents=True)
    python.touch()
    model = tmp_path / 'models' / mgr.MODEL / mgr.TRAINER
    model.mkdir(parents=True)
    (model / 'weights').write_bytes(b'weights')
    monkeypatch.setattr(mgr, 'MODEL_DIGESTS', {'weights': hashlib.sha256(b'weights').hexdigest()})

    def cold_probe(config, *, root, cancel, admission):
        # A fresh macOS installation took 146 seconds loading and verifying native libraries.
        if config.probe_timeout_seconds < 146:
            raise process.WorkerTimeout()
        (root / 'result.json').write_text(json.dumps(dict(
            protocol=1, config_generation=config.generation, engine_version='2.18.0',
            devices=['cpu'], organs=[f'organ_{i}' for i in range(117)], model_ready=True, reason=None,
        )))
        return process.WorkerResult(0, '')

    monkeypatch.setattr(process, '_run_probe', cold_probe)
    mgr._verify(python, Event(), 'totalseg')


@pytest.mark.skipif(not all(os.environ.get(key) for key in ('DICOMVISION_TEST_TOTALSEG_ROOT',
                    'DICOMVISION_TEST_TOTALSEG_REFERENCE')), reason='requires local verified CT and reference masks')
def test_managed_worker_matches_reference_in_patient_space(tmp_path):
    from app.services.local_ai.environment import LocalAiConfig
    from app.services.local_ai.process import run_worker
    from app.services.segmentation.nrrd import ExchangeLimits, read_nrrd

    reference = Path(os.environ['DICOMVISION_TEST_TOTALSEG_REFERENCE'])
    python = mgr.current(Path(os.environ['DICOMVISION_TEST_TOTALSEG_ROOT']), 'totalseg')
    assert python is not None
    config = LocalAiConfig(python, python.parents[2] / 'models')
    request = json.loads((reference / 'request.json').read_text())
    organs = ['liver', 'spleen', 'kidney_left', 'kidney_right']
    assert set(request['organs']) == set(organs)
    shutil.copyfile(reference / 'source.nrrd', tmp_path / 'source.nrrd')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(protocol=1, config_generation=0, organs=organs, device=request['device'])))
    result = run_worker(config, manifest_path=manifest, cancel=Event(), on_stage=lambda _: None)
    assert result.returncode == 0
    for organ in organs:
        limits = ExchangeLimits(128 << 20, 1 << 30, 16384)
        expected, actual = [read_nrrd(directory / (organ + '.nrrd'), limits=limits)
                            for directory in (reference, tmp_path)]
        assert np.count_nonzero(expected.data) > 0
        np.testing.assert_array_equal(actual.ijk_to_lps, expected.ijk_to_lps)
        np.testing.assert_array_equal(actual.data, expected.data)
