from contextlib import contextmanager
from http.client import HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
import ssl
import threading
from urllib.error import URLError
from urllib.request import OpenerDirector, Request

import pytest

from app.services.local_ai import model_transfer as mt


@contextmanager
def origin(serve):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            assert self.headers['Accept-Encoding'] == 'identity'
            header = self.headers.get('Range')
            bounds = tuple(map(int, re.fullmatch(r'bytes=(\d+)-(\d+)', header).groups())) if header else None
            requests.append(bounds)
            serve(self, bounds)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01))
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/model?token=private', requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def reply(handler, status, body, headers):
    handler.send_response(status)
    for name, value in headers:
        handler.send_header(name, str(value))
    handler.end_headers()
    try:
        handler.wfile.write(body)
    except ConnectionError:
        pass  # Sibling requests are discarded after cancellation or fallback.


def partial(handler, bounds, data, *, truncate=None):
    start, end = bounds
    body = data[start:end+1]
    reply(handler, 206, body[:truncate], [('Content-Range', f'bytes {start}-{end}/{len(data)}'),
                                          ('Content-Length', len(body))])


@pytest.fixture
def dest(tmp_path):
    path = tmp_path / 'model.partial'
    path.touch(mode=0o600, exist_ok=False)
    return path


def run(url, dest, size, cancel=None, report=None):
    mt.transfer(url, dest, size, None, cancel or threading.Event(), report or (lambda _: None))


def test_four_workers_resume_only_unwritten_suffix_and_serialize_progress(dest):
    part = 4 << 20
    data = (bytes(range(251)) * ((part*4 + 251)//251))[:part*4+1]
    barrier = threading.Barrier(4, timeout=5)
    def serve(h, b):
        if b[0] in (1, part+1, 2*part+1, 3*part+1):
            barrier.wait()
        partial(h, b, data, truncate=17777 if b[0] == 1 else None)
    events = []
    owner = threading.get_ident()
    def report(n):
        assert threading.get_ident() == owner
        events.append(n)
    with origin(serve) as (url, log):
        run(url, dest, len(data), report=report)
    assert sorted(log) == sorted([(0,0), (17778,part)] + [(i*part+1,(i+1)*part) for i in range(4)])
    assert dest.read_bytes() == data
    assert events == sorted(set(events)) and events[-1] == len(data)


@pytest.mark.parametrize('when', ['probe', 'part', 'malformed'])
def test_range_fallback_uses_ignored_response_and_monotonic_progress(dest, when):
    data = b'a' + b'b'*9999
    def serve(h, b):
        if b == (0,0) and when != 'probe':
            partial(h, b, data)
        elif b and when == 'malformed':
            reply(h, 206, b'', [('Content-Range','bytes 1-9/*')])
        else:
            reply(h, 200, data, [('Content-Length',len(data))])
    events = []
    with origin(serve) as (url, log):
        run(url, dest, len(data), report=events.append)
    assert log == [(0,0)] + ([(1,len(data)-1)] if when != 'probe' else []) + ([None] if when == 'malformed' else [])
    assert dest.read_bytes() == data
    assert events == sorted(set(events)) and events[-1] == len(data)


@pytest.mark.parametrize(('status','headers','body'), [
    (200, [('Content-Encoding','gzip')], b'1234'),
    (200, [('Content-Length','5')], b'12345'),
    (200, [('Content-Length','3')], b'123'),
    (200, [('Content-Length','4'),('Content-Length','5')], b'1234'),
    (200, [('Content-Range','bytes 0-3/4')], b'1234'),
    (200, [], b'12345'),
    (403, [], b''),
    (404, [], b''),
])
def test_whole_or_permanent_failure_is_terminal_and_private(dest, status, headers, body):
    with origin(lambda h,b: reply(h,status,body,headers)) as (url, log):
        with pytest.raises((ValueError, OSError)) as failure:
            run(url, dest, 4)
    assert log == [(0,0)]
    assert 'private' not in str(failure.value)
    assert dest.exists() and dest.stat().st_size <= 4


@pytest.mark.parametrize('headers', [
    [('Content-Range','bytes 0-0/8'), ('Content-Length','2')],
    [('Content-Range','bytes 0-0/7')],
    [('Content-Range','bytes 0-0/8'), ('Content-Encoding','gzip')],
    [('Content-Range','bytes 0-0/8'), ('Content-Range','bytes 0-0/8')],
])
def test_bad_range_headers_fall_back_only_once(dest, headers):
    with origin(lambda h,b: reply(h,206,b'1',headers)) as (url, log):
        with pytest.raises((ValueError,OSError)):
            run(url, dest, 8)
    assert log == [(0,0), None]


def test_transient_status_retried_but_part_forbidden_is_terminal(dest):
    attempts = []
    def serve(h, b):
        attempts.append(b)
        if len(attempts) == 1:
            reply(h,503,b'',[])
        elif b == (0,0):
            partial(h,b,b'abc')
        else:
            reply(h,403,b'',[])
    with origin(serve) as (url, log):
        with pytest.raises(OSError):
            run(url,dest,3)
    assert log == [(0,0), (0,0), (1,2)]


def test_repeated_short_part_has_bounded_attempts_and_one_whole_fallback(dest):
    data = b'0123456789'
    def serve(h, b):
        if b:
            partial(h,b,data,truncate=1)
        else:
            reply(h,200,data,[])  # No declared length; the pinned size still applies.
    with origin(serve) as (url, log):
        run(url,dest,len(data))
    assert log == [(0,0), (1,9), (2,9), (3,9), None]
    assert dest.read_bytes() == data


@pytest.mark.parametrize('eventual_success', [True, False])
def test_truncated_whole_restarts_from_zero_with_bounded_retries(dest, eventual_success):
    data = b'complete model'
    calls = []
    def serve(h,b):
        calls.append(b)
        body = data if len(calls) == 2 and eventual_success else b'bad prefix'
        reply(h,200,body,[('Content-Length',len(data))])
    events = []
    with origin(serve) as (url, log):
        if eventual_success:
            run(url,dest,len(data),report=events.append)
            assert dest.read_bytes() == data and events[-1] == len(data)
        else:
            with pytest.raises(OSError):
                run(url,dest,len(data),report=events.append)
            assert len(data) not in events
    assert log == [(0,0), None] + ([] if eventual_success else [None])
    assert events == sorted(set(events)) and len(b'bad prefix') in events


@pytest.mark.parametrize('status', [200, 403, 416])
def test_416_on_range_does_not_retry_range_or_repeat_permanent_whole_failure(dest, status):
    def serve(h,b):
        reply(h,416 if b else status,b'' if b else b'abc',[])
    with origin(serve) as (url, log):
        if status == 200:
            run(url,dest,3)
            assert dest.read_bytes() == b'abc'
        else:
            with pytest.raises(OSError):
                run(url,dest,3)
    assert log == [(0,0), None]


def test_cancellation_stops_and_joins_active_workers(dest, monkeypatch):
    monkeypatch.setattr(mt, 'PART_SIZE', 32768)
    data = b'x'*(16*32768)
    cancel, started = threading.Event(), threading.Event()
    def serve(h,b):
        if b != (0,0):
            started.set()
            cancel.wait(2)
        partial(h,b,data)
    with origin(serve) as (url, log):
        def stop():
            if started.wait(3):
                cancel.set()
        thread = threading.Thread(target=stop)
        thread.start()
        try:
            with pytest.raises(InterruptedError):
                run(url,dest,len(data),cancel)
        finally:
            thread.join()
        assert None not in log and 1 < len(log) <= 5
    assert not any(t.name.startswith('model-transfer') for t in threading.enumerate())


def test_no_tls_retry_or_url_disclosure(dest, monkeypatch):
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise URLError(ssl.SSLCertVerificationError('secret-token'))
    monkeypatch.setattr(OpenerDirector, 'open', fail)
    with pytest.raises(OSError) as failure:
        run('https://origin.invalid/path?secret-token', dest, 100)
    assert calls == [1] and 'secret-token' not in str(failure.value)


@pytest.mark.parametrize('stall', ['part', 'whole', 'probe'])
def test_cancel_wakes_real_blocked_body_read_and_joins_before_origin_unblocks(dest, monkeypatch, stall):
    cancel, reading, release, done = (threading.Event() for _ in range(4))
    errors = []
    def serve(h,b):
        if stall == 'part' and b == (0,0):
            partial(h,b,b'abcd')
            return
        h.send_response(200 if stall == 'whole' else 206)
        if stall != 'whole':
            h.send_header('Content-Range',f'bytes {b[0]}-{b[1]}/4')
        h.send_header('Content-Length',4 if stall == 'whole' else b[1]-b[0]+1)
        h.end_headers()
        release.wait(6)
    read = HTTPResponse.read1
    def observe(response, amount=-1):
        if stall != 'part' or response.getheader('Content-Range') == 'bytes 1-3/4':
            reading.set()
        return read(response, amount)
    monkeypatch.setattr(HTTPResponse, 'read1', observe)
    with origin(serve) as (url, log):
        def download():
            try:
                run(url,dest,4,cancel)
            except Exception as exc:
                errors.append(exc)
            finally:
                done.set()
        worker = threading.Thread(target=download)
        worker.start()
        try:
            assert reading.wait(3)
            cancel.set()
            assert done.wait(1.5), 'transfer waited for network timeout'
            assert len(errors) == 1 and isinstance(errors[0], InterruptedError)
            assert log == ([(0,0),(1,3)] if stall == 'part' else [(0,0)])
            assert not any(t.name.startswith('model-transfer') for t in threading.enumerate())
        finally:
            release.set()
            worker.join(3)


def test_redirect_downgrade_rejected_before_http_request(dest):
    with origin(lambda h,b: reply(h,200,b'x',[])) as (http_url, log):
        with pytest.raises((ValueError,OSError)):
            mt._SafeRedirect().redirect_request(Request('https://origin.invalid/token'),None,302,'',{},http_url)
        assert not log


def test_https_redirect_preserves_range_not_credentials_and_discards_redirect_body():
    from io import BytesIO
    body = BytesIO(b'unrelated redirect body')
    req = Request('https://origin.invalid/model', headers={'Authorization': 'private', 'Proxy-Authorization': 'private',
                  'Cookie': 'private', 'Range': 'bytes=0-0', 'Accept-Encoding': 'identity'})
    target = mt._SafeRedirect().redirect_request(req,body,302,'',{},'https://cdn.invalid/model')
    assert body.closed
    assert {k.lower(): v for k,v in target.header_items()} == {'range':'bytes=0-0','accept-encoding':'identity'}


def test_never_creates_destination_or_requests_after_precancel(tmp_path):
    missing = tmp_path / 'never-created'
    cancel = threading.Event()
    cancel.set()
    with origin(lambda h,b: reply(h,200,b'x',[])) as (url, log):
        with pytest.raises(InterruptedError):
            run(url, missing, 1, cancel)
        with pytest.raises(FileNotFoundError):
            run(url, missing, 1)
        assert not log
    assert not missing.exists()
