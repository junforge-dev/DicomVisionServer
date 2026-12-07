from threading import Event

import pytest

from app.services.local_ai import managed_tools as mgr
from app.models.segmentation import SegmentationValidationError


def stub_build(monkeypatch):
    monkeypatch.setattr(mgr, 'target', lambda tool: 'darwin-arm64')
    builds = []
    def build(root, folder, platform, cancel, progress, tool):
        builds.append(folder)
        python = mgr.interpreter(folder)
        python.parent.mkdir(parents=True)
        python.touch(mode=0o700)
    monkeypatch.setattr(mgr, '_build', build)
    monkeypatch.setattr(mgr, '_verify', lambda python, cancel, tool: None)
    return builds


def test_failed_repair_keeps_last_generation_and_retry_uses_new_location(tmp_path, monkeypatch):
    builds = stub_build(monkeypatch)
    first = mgr.install(tmp_path)
    assert mgr.install(tmp_path) == first and len(builds) == 1
    def fail(path, cancel, tool):
        assert mgr.current(tmp_path) == first
        raise ValueError('invalid features')
    with monkeypatch.context() as m:
        m.setattr(mgr, '_verify', fail)
        with pytest.raises(ValueError, match='invalid features'):
            mgr.install(tmp_path, repair=True)
    assert first.is_file() and not builds[-1].exists()
    assert mgr.current(tmp_path) == first
    second = mgr.install(tmp_path, repair=True)
    assert second != first and first.is_file() and mgr.current(tmp_path) == second


def test_untrusted_completion_record_cannot_select_interpreter(tmp_path, monkeypatch):
    stub_build(monkeypatch)
    mgr.install(tmp_path)
    path = tmp_path / 'radiomics' / 'current.json'
    import json
    original = json.loads(path.read_text())
    for changes in ({'generation': '../x'}, {'target': 'windows-amd64'}, {'profile': 'other'}):
        path.write_text(json.dumps({**original, **changes}))
        assert mgr.current(tmp_path) is None


def test_rebuilds_damaged_published_runtime_without_removing_it(tmp_path, monkeypatch):
    builds = stub_build(monkeypatch)
    first = mgr.install(tmp_path)
    def verify(path, cancel, tool):
        if path == first:
            raise SegmentationValidationError('radiomics-version-mismatch', 'wrong version')
        assert mgr.current(tmp_path) == first
    monkeypatch.setattr(mgr, '_verify', verify)
    new = mgr.install(tmp_path)
    assert mgr.current(tmp_path) == new != first and first.is_file() and len(builds) == 2


def test_cancel_after_validation_never_publishes(tmp_path, monkeypatch):
    builds = stub_build(monkeypatch)
    event = Event()
    monkeypatch.setattr(mgr, '_verify', lambda python, cancel, tool: cancel.set())
    with pytest.raises(InterruptedError):
        mgr.install(tmp_path, cancel=event)
    assert mgr.current(tmp_path) is None and not builds[-1].exists()


def test_second_installer_is_refused_and_unsupported_platform_never_creates_root(tmp_path, monkeypatch):
    stub_build(monkeypatch)
    with mgr.install_lock(tmp_path):
        with pytest.raises(mgr.InstallBusy):
            mgr.install(tmp_path)
    monkeypatch.setattr(mgr, 'target', lambda tool: None)
    with pytest.raises(ValueError, match='unsupported'):
        mgr.install(tmp_path / 'unsupported')
    assert not (tmp_path / 'unsupported').exists()
