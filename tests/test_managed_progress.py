import hashlib
import io
import json
from threading import Event

import pytest

from app.services.local_ai import managed_tools as mgr


@pytest.mark.parametrize('known', [True, False])
def test_download_progress_is_per_file_bounded_and_final(tmp_path, monkeypatch, known):
    data = b'x' * (8 << 20)
    stream = io.BytesIO(data)
    stream.headers = {'Content-Length': str(len(data))} if known else {}
    monkeypatch.setattr(mgr, 'urlopen', lambda *a, **kw: stream)
    monkeypatch.setattr(mgr, 'monotonic', lambda: 1.0)
    events = []
    mgr._download('https://example.invalid/private', hashlib.sha256(data).hexdigest(),
                  tmp_path / 'asset', Event(), progress=events.append, stage='model-nodules')
    expected = {'stage': 'model-nodules', **({'total': len(data)} if known else {})}
    assert events == [expected | {'received': 0}, expected | {'received': len(data)}]


def test_cli_keeps_receipt_on_stdout_and_progress_on_stderr(tmp_path, monkeypatch, capsys):
    generation = 'a' * 32
    def fake_install(root, *, progress, **kwargs):
        progress('bootstrap')
        progress({'stage':'bootstrap', 'received':123})
        progress('verification')
        return root / generation / 'venv' / 'bin' / 'python'
    monkeypatch.setattr(mgr, 'install', fake_install)
    monkeypatch.setattr('signal.signal', lambda *args: None)
    mgr.cli(['--root', str(tmp_path)], 'nodules')
    stdout, stderr = capsys.readouterr()
    assert json.loads(stdout) == {'generation': generation}
    assert [json.loads(line.removeprefix('DICOMVISION_INSTALL ')) for line in stderr.splitlines()] == [
        {'stage':'bootstrap'}, {'stage':'bootstrap', 'received':123}, {'stage':'verification'}]
    assert all(line.startswith('DICOMVISION_INSTALL ') for line in stderr.splitlines())


def test_mirror_restarts_count_and_unverified_file_never_reports_full_length(tmp_path, monkeypatch):
    data = b'12345678'
    streams = [io.BytesIO(data[:2]), io.BytesIO(data)]
    for stream in streams:
        stream.headers = {'Content-Length': str(len(data))}
    monkeypatch.setattr(mgr, 'urlopen', lambda *a, **kw: streams.pop(0))
    ticks = iter(range(20))
    monkeypatch.setattr(mgr, 'monotonic', lambda: next(ticks))
    cancel = Event()
    monkeypatch.setattr(cancel, 'wait', lambda _: False)
    events = []
    with pytest.raises(ValueError, match='checksum mismatch'):
        mgr._download(mgr.PYPI + 'private.whl', '0' * 64, tmp_path / 'file', cancel, progress=events.append)
    assert events == [
        {'stage':'bootstrap', 'received':0, 'total':8},
        {'stage':'bootstrap', 'received':2, 'total':8},
        'download-mirror',
        {'stage':'download-mirror', 'received':0, 'total':8},
    ]
    assert not (tmp_path / 'file').exists()

