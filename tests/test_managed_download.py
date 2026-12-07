import hashlib
from http.client import IncompleteRead
import io
import ssl
from threading import Event
from urllib.error import HTTPError, URLError

import pytest

from app.services.local_ai import managed_tools as mgr
from app.services.local_ai.process import _Output


WHEEL = mgr.PYPI + 'ab/cd/test.whl'
MIRROR = 'https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/ab/cd/test.whl'
PAYLOAD = b'verified test wheel'
SHA = hashlib.sha256(PAYLOAD).hexdigest()


def test_only_large_pinned_models_use_range_transport():
    assert mgr.PINNED_MODEL_SIZES == {
        (mgr.MODEL_URL, mgr.MODEL_ZIP_SHA): 135386075,
        (mgr.NODULE_BUNDLE + 'models/model.pt?download=true', mgr.NODULE_FILES['models/model.pt']): 83709381,
    }


@pytest.mark.parametrize('fault', [None, 'digest', 'truncated', 'cancel', 'limit'])
def test_pinned_transfer_verifies_before_reporting_completion(tmp_path, monkeypatch, fault):
    url, path, cancel, events, calls = mgr.MODEL_URL, tmp_path / 'weight', Event(), [], []
    monkeypatch.setattr(mgr, 'PINNED_MODEL_SIZES', {(url, SHA): len(PAYLOAD)}, raising=False)
    monkeypatch.setattr(mgr, 'urlopen', lambda *_a, **_k: pytest.fail('unexpected unpinned download'))
    def transfer(source, dest, size, context, abort, on_bytes):
        calls.append(source)
        assert dest.is_file() and dest.stat().st_size == 0
        data = PAYLOAD if fault not in ('truncated', 'digest') else PAYLOAD[:-1] + (b'x' if fault == 'digest' else b'')
        dest.write_bytes(data)
        on_bytes(len(data))
        if fault == 'cancel':
            abort.set()
    monkeypatch.setattr(mgr, '_transfer_pinned_model', transfer, raising=False)
    def download():
        mgr._download(url, SHA, path, cancel, limit=len(PAYLOAD) - (fault == 'limit'),
                      stage='model-297', progress=events.append)
    if fault:
        with pytest.raises(InterruptedError if fault == 'cancel' else ValueError):
            download()
        assert not path.exists()
        assert not any(e.get('received') == len(PAYLOAD) for e in events)
    else:
        download()
        assert path.read_bytes() == PAYLOAD
        assert events == [dict(stage='model-297', received=n, total=len(PAYLOAD)) for n in (0, len(PAYLOAD))]
        with pytest.raises(FileExistsError):
            download()
        assert path.read_bytes() == PAYLOAD
    assert calls == ([] if fault == 'limit' else [url])


class Broken(io.BytesIO):
    def read(self, size):
        if self.tell():
            raise IncompleteRead(b'')
        return super().read(size)


@pytest.mark.parametrize(('url', 'retry'), [(WHEEL, MIRROR), (mgr.MODEL_URL, mgr.MODEL_URL)])
def test_interrupted_transfer_restarts_at_zero(tmp_path, monkeypatch, url, retry):
    calls = []
    def open_stream(source, **_):
        calls.append(source)
        return Broken(b'partial') if len(calls) == 1 else io.BytesIO(PAYLOAD)
    cancel = Event()
    monkeypatch.setattr(cancel, 'wait', lambda _: False)
    monkeypatch.setattr(mgr, 'urlopen', open_stream)
    path = tmp_path / 'asset'
    mgr._download(url, SHA, path, cancel, limit=len(PAYLOAD))
    assert calls == [url, retry]
    assert path.read_bytes() == PAYLOAD


@pytest.mark.parametrize('error', [URLError(ssl.SSLCertVerificationError()), HTTPError(WHEEL, 403, '', {}, None),
                                   b'bad checksum', PAYLOAD * 8])
def test_permanent_failure_never_falls_back(tmp_path, monkeypatch, error):
    calls = []
    def open_stream(url, **_):
        calls.append(url)
        if isinstance(error, bytes):
            return io.BytesIO(error)
        raise error
    monkeypatch.setattr(mgr, 'urlopen', open_stream)
    path = tmp_path / 'asset'
    with pytest.raises((ValueError, URLError)):
        mgr._download(WHEEL, SHA, path, Event(), limit=len(PAYLOAD))
    assert calls == [WHEEL]
    assert not path.exists()


def test_cancel_during_backoff_prevents_reconnect(tmp_path, monkeypatch):
    cancel = Event()
    calls = []
    def unavailable(url, **_):
        calls.append(url)
        raise ConnectionResetError()
    monkeypatch.setattr(mgr, 'urlopen', unavailable)
    monkeypatch.setattr(cancel, 'wait', lambda _: cancel.set())
    with pytest.raises(InterruptedError):
        mgr._download(WHEEL, SHA, tmp_path / 'asset', cancel)
    assert calls == [WHEEL]


def test_retry_exhaustion_removes_partial_and_never_overwrites(tmp_path, monkeypatch):
    calls = []
    def disconnected(url, **_):
        calls.append(url)
        return Broken(b'partial')
    cancel = Event()
    monkeypatch.setattr(cancel, 'wait', lambda _: False)
    monkeypatch.setattr(mgr, 'urlopen', disconnected)
    path = tmp_path / 'asset'
    with pytest.raises(IncompleteRead):
        mgr._download(WHEEL, SHA, path, cancel)
    assert calls == [WHEEL, MIRROR, MIRROR]
    assert not path.exists()
    path.write_bytes(b'existing')
    with pytest.raises(FileExistsError):
        mgr._download(WHEEL, SHA, path, cancel)
    assert path.read_bytes() == b'existing'


@pytest.mark.parametrize(('tail', 'retry'), [
    (b'  Caused by: Connection reset by peer (os error 54)\n', True),
    (b'  Caused by: operation timed out\n', True),
    (b'  Caused by: Connection reset by peer\nerror: Hash mismatch\n', False),
    (b'  Caused by: invalid peer certificate: UnknownIssuer\n', False),
    (b'  Caused by: HTTP status client error (403 Forbidden)\n', False),
])
def test_only_locked_installer_classifies_final_transport_cause(tail, retry):
    raw = b'Fetching https://private.example/SECRET\n' + tail
    for classify in (True, False):
        output = _Output(classify_uv_network=classify)
        output.drain(io.BytesIO(raw), False)
        expected = 'uv_transport_failure' if classify and retry else 'worker_output_redacted'
        assert output.diagnostic() == expected


