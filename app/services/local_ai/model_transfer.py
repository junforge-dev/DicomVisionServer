"""Bounded HTTP transport for size-pinned models. Verification and cleanup belong to the caller."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager
from http.client import HTTPException, IncompleteRead
from pathlib import Path
import socket
import ssl
from threading import Event, Lock, Thread
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener


PART_SIZE = 4 << 20
_WORKERS = 4
_BLOCK = 256 << 10
_ATTEMPTS = 3


class _BadRange(ValueError):
    pass


class _Transient(OSError):
    pass


class _Stopped(Exception):
    pass


def _scheme(url):
    try:
        parts = urlsplit(url)
        if parts.scheme in ('http', 'https') and parts.hostname and parts.username is None and parts.password is None:
            return parts.scheme
    except ValueError:
        pass
    raise ValueError('Invalid model transfer URL')


class _SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # urllib otherwise drains an unbounded redirect body before following.
        if fp is not None:
            fp.close()
        if _scheme(newurl) == 'http' and _scheme(req.full_url) == 'https':
            raise ValueError('Insecure model redirect')
        redirect = super().redirect_request(req, fp, code, msg, headers, newurl)
        for key, _ in redirect.header_items():
            if key.lower() not in ('range', 'accept-encoding'):
                redirect.remove_header(key)
        return redirect


@contextmanager
def _network(range_request=False):
    # urllib exceptions (including redirect/parser errors) may contain a signed URL.
    try:
        yield
    except HTTPError as exc:
        exc.close()
        if range_request and exc.code == 416:
            raise _BadRange('Model origin refused range') from None
        cls = _Transient if exc.code in (408, 429, 500, 502, 503, 504) else OSError
        raise cls(f'Model transfer returned HTTP {exc.code}') from None
    except (OSError, HTTPException, ValueError) as exc:
        cause = exc.reason if isinstance(exc, URLError) else exc
        if isinstance(cause, ssl.SSLError):
            raise OSError('Model transfer TLS failure') from None
        if isinstance(cause, (TimeoutError, ConnectionError, socket.gaierror, IncompleteRead)):
            raise _Transient('Model connection interrupted') from None
        raise OSError('Model transfer failed') from None


def _validate(response, bounds, size):
    error = _BadRange if bounds is not None else ValueError
    def header(name):
        values = response.headers.get_all(name, [])
        if len(values) > 1:
            raise error('Ambiguous model response header')
        return values[0].strip() if values else None

    if bounds is None:
        expected, content_range, status = size, None, 200
    else:
        start, end = bounds
        expected, content_range, status = end-start+1, f'bytes {start}-{end}/{size}', 206
    length = header('Content-Length')
    encoding = header('Content-Encoding')
    framing = header('Transfer-Encoding')
    if (response.status != status or header('Content-Range') != content_range
            or length is not None and length != str(expected)
            or encoding is not None and encoding.lower() != 'identity'
            or framing is not None and (framing.lower() != 'chunked' or length is not None)):
        raise error('Invalid model response headers')


def _copy(response, length, check, write, error):
    remaining = length
    while remaining:
        check()
        with _network():
            try:
                block = response.read1(min(_BLOCK, remaining))
            except IncompleteRead as exc:
                block = exc.partial
                short = True
            else:
                short = False
        if len(block) > remaining:
            raise error('Model exceeds its advertised bounds')
        if block:
            check()
            write(block)
            remaining -= len(block)
        if not block or short:
            raise _Transient('Incomplete model response')
    check()
    with _network():
        extra = response.read1(1)
    if extra:
        raise error('Model exceeds its pinned size')


@contextmanager
def _interruptible_reads(cancel, check):
    active = set()
    lock, finished = Lock(), Event()

    def wake():
        # BufferedReader.close() can itself wait on the blocked read's lock.
        with lock:
            for sock in active:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # EOF may already have closed this response's socket.

    @contextmanager
    def reading(response):
        # CPython HTTPResponse, including HTTPS via SSLSocket.makefile().
        raw = getattr(getattr(response, 'fp', None), 'raw', None)
        sock = getattr(raw, '_sock', None)
        with lock:
            check()
            if sock is not None:
                active.add(sock)
        try:
            yield
        except OSError:
            check()  # Surface cancellation, not the error from the interrupted read.
            raise
        finally:
            with lock:
                active.discard(sock)

    def monitor():
        while not finished.wait(.05):
            if cancel.is_set():
                wake()
                return

    watcher = Thread(target=monitor, name='model-transfer-cancel')
    watcher.start()
    try:
        yield reading, wake
    finally:
        finished.set()
        watcher.join()


def transfer(url, path, size, context, cancel, on_bytes):
    """Fill an existing private file. Report increasing absolute byte counts on the caller thread."""
    stopped = Event()
    lock = Lock()
    received = reported = 0

    def check():
        if cancel.is_set():
            raise InterruptedError('Installation cancelled')
        if stopped.is_set():
            raise _Stopped()

    def report(count):
        nonlocal reported
        if count > reported:
            on_bytes(count)
            reported = count
        check()

    def open_response(bounds):
        headers = {'Accept-Encoding': 'identity'}
        if bounds is not None:
            headers['Range'] = f'bytes={bounds[0]}-{bounds[1]}'
        check()
        with _network(range_request=bounds is not None):
            opener = build_opener(_SafeRedirect(), HTTPSHandler(context=context))
            return opener.open(Request(url, headers=headers), timeout=8 if bounds == (0, 0) else 20)

    check()
    _scheme(url)
    if type(size) is not int or size <= 0:
        raise ValueError('Invalid pinned model size')
    with Path(path).open('r+b') as output, ExitStack() as responses:
        reading, wake = responses.enter_context(_interruptible_reads(cancel, check))

        def part(start, end):
            pos = start
            def write(block):
                nonlocal pos, received
                with lock:
                    output.seek(pos)
                    output.write(block)
                    pos += len(block)
                    received += len(block)

            for attempt in range(_ATTEMPTS):
                try:
                    response = open_response((pos, end))
                    if response.status == 200:
                        return response  # The coordinator takes ownership and consumes it after join.
                    with closing(response):
                        _validate(response, (pos, end), size)
                        with reading(response):
                            _copy(response, end-pos+1, check, write, _BadRange)
                    return None
                except _Transient:
                    check()
                    if attempt+1 == _ATTEMPTS or pos > end:
                        raise

        def ranged():
            whole = part(0, 0)
            if whole is not None:
                return responses.enter_context(closing(whole))
            if size == 1:
                return None
            report(1)
            starts = iter(range(1, size, PART_SIZE))
            fallback = False
            fatal = None
            with ThreadPoolExecutor(_WORKERS, thread_name_prefix='model-transfer') as pool:
                pending = set()
                def schedule():
                    for _ in range(_WORKERS - len(pending)):
                        start = next(starts, None)
                        if start is not None:
                            pending.add(pool.submit(part, start, min(start + PART_SIZE, size)-1))

                def collect(job):
                    nonlocal whole, fallback, fatal
                    try:
                        response = job.result()
                    except _Stopped:
                        pass
                    except (_BadRange, _Transient):
                        fallback = True
                    except Exception as exc:
                        fatal = exc
                    else:
                        if response is not None:
                            if whole is None:
                                whole = responses.enter_context(closing(response))
                            else:
                                response.close()

                try:
                    schedule()
                    while pending:
                        done, _ = wait(pending, timeout=.05, return_when=FIRST_COMPLETED)
                        for job in done:
                            pending.remove(job)
                            collect(job)
                        if fatal or fallback or whole is not None:
                            break
                        with lock:
                            count = received
                        check()
                        if count < size:  # Reserve completion until all framing checks pass.
                            report(count)
                        schedule()
                finally:
                    stopped.set()
                    wake()
                    # Drain every remaining result, including any ignored-range responses.
                    for job in pending:
                        collect(job)
                    stopped.clear()
                    check()
                    if fatal is not None:
                        raise fatal
            if fallback and whole is None:
                raise _BadRange('Model range transfer unavailable')
            return whole

        try:
            whole = ranged()
        except (_BadRange, _Transient):
            whole = None
        else:
            if whole is None:
                output.truncate(size)
                output.flush()
                report(size)
                return

        def write_whole(block):
            output.write(block)
            if output.tell() < size:
                report(output.tell())

        for attempt in range(_ATTEMPTS):
            check()
            try:
                with closing(whole if whole is not None else open_response(None)) as response:
                    whole = None
                    _validate(response, None, size)
                    output.seek(0)
                    output.truncate()
                    with reading(response):
                        _copy(response, size, check, write_whole, ValueError)
                break
            except _Transient:
                check()
                if attempt+1 == _ATTEMPTS:
                    raise
        output.truncate(size)
        output.flush()
        report(size)
