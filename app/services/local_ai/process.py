"""Bounded process-tree supervision with a host-wide, fail-closed inference slot."""
from dataclasses import dataclass
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from typing import Callable

from .bridge import BRIDGE_SOURCE
from .environment import LocalAiConfig, discover_environment, read_document


ERROR_CODES = frozenset({'invalid_manifest', 'model_unavailable', 'incompatible_api',
    'device_unavailable', 'invalid_organs', 'network_disabled', 'runtime_unavailable',
    'inference_failed', 'invalid_result', 'out_of_memory'})
_STAGES = frozenset({'preparing', 'running', 'validating'})
_QUARANTINED_SLOTS = []
_LOCAL_SLOT_LOCK = threading.Lock()


@dataclass(frozen=True)
class WorkerResult:
    returncode: int
    diagnostic_tail: str


class WorkerCancelled(Exception):
    pass


class WorkerTimeout(TimeoutError):
    pass


class WorkerBusy(RuntimeError):
    pass


class WorkerCleanupError(RuntimeError):
    """The slot remains quarantined; a new worker must not be started."""


class _Slot:
    def __init__(self):
        self.fd = None
        self.mutex = None
        self.ipc_root = None
        self._local_owned = False

    def acquire(self):
        if _QUARANTINED_SLOTS or not _LOCAL_SLOT_LOCK.acquire(blocking=False):
            raise WorkerBusy('busy')
        self._local_owned = True
        try:
            self._acquire_os()
        except BaseException:
            if not any(slot is self for slot, _, _ in _QUARANTINED_SLOTS):
                self._local_owned = False
                _LOCAL_SLOT_LOCK.release()
            raise

    def _acquire_os(self):
        if os.name == 'nt':
            from .windows_process import WindowsSlot
            self.mutex = WindowsSlot()
            try:
                acquired = self.mutex.acquire()
            except BaseException:
                # Win32 mutexes are recursively owned by a thread. Retaining
                # only the handle would not block reentry after abandonment.
                _QUARANTINED_SLOTS.append((self, None, None))
                raise WorkerCleanupError('slot_ownership_failed') from None
            if not acquired:
                self.mutex.close()
                self.mutex = None
                raise WorkerBusy('busy')
            return
        import fcntl
        # Fixed across cwd, runtime, uid and TMPDIR. Never unlink the lock inode.
        fd = os.open('/tmp/dicomvision-local-ai.lock',
                     os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise OSError('invalid_slot')
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise WorkerBusy('busy') from None
        except BaseException:
            os.close(fd)
            raise
        self.fd = fd

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.mutex is not None:
            self.mutex.close()
            self.mutex = None
        # Release last: Windows named mutexes alone permit same-thread reentry.
        # A quarantined slot keeps both layers until ownership is resolved.
        if self._local_owned:
            self._local_owned = False
            _LOCAL_SLOT_LOCK.release()


class WorkerReservation:
    """One supervision, owned from preparation through cleanup by one thread.

    Windows mutex ownership cannot be transferred between request/job threads.
    The job's admission handshake must send only success/error, never this token.
    """
    def __init__(self, slot):
        self._slot = slot
        self._owner = threading.get_ident()
        self._consumed = False
        self._closed = False

    @property
    def quarantined(self):
        return any(slot is self._slot for slot, _, _ in _QUARANTINED_SLOTS)

    def consume(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError('reservation_thread_mismatch')
        if self._consumed or self._closed:
            raise RuntimeError('reservation_consumed')
        self._consumed = True
        return self._slot

    def close(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError('reservation_thread_mismatch')
        if not self._closed:
            self._closed = True
            if not self.quarantined:
                self._slot.close()


@contextmanager
def reserve_worker(*, admission=None):
    slot = _Slot()
    with (admission or nullcontext)():
        slot.acquire()
    reservation = WorkerReservation(slot)
    try:
        yield reservation
    finally:
        reservation.close()


class _Output:
    """Discard arbitrary output (which may contain PHI); retain allowlisted events."""
    def __init__(self, classify_uv_network=False):
        self.stages = queue.Queue(maxsize=16)
        self.reason = None
        self.suppressed = False
        self.classify_uv_network = classify_uv_network
        self.uv_transport_failure = False

    def drain(self, pipe, protocol):
        pending = b''
        dropping = False
        tail = b''
        try:
            while chunk := pipe.read(8192):
                if not protocol:
                    self.suppressed = True
                    if self.classify_uv_network:
                        tail = (tail + chunk)[-1024:]
                    continue
                for part in chunk.splitlines(keepends=True):
                    ended = part.endswith(b'\n')
                    if not dropping:
                        pending += part
                        if len(pending) > 4096:
                            pending = b''
                            dropping = True
                            self.suppressed = True
                    if ended:
                        if not dropping:
                            self.line(pending)
                        pending = b''
                        dropping = False
            if pending and not dropping:
                self.line(pending)
            if tail.strip():
                # Only expose a category, never uv's URLs, paths or proxy diagnostics.
                self.uv_transport_failure = bool(re.fullmatch(
                    rb'caused by: (?:connection refused|connection reset by peer|operation timed out|'
                    rb'connection closed before message completed|temporary failure in name resolution|'
                    rb'nodename nor servname provided, or not known)(?: \(os error [0-9]+\))?',
                    tail.strip().splitlines()[-1].strip().lower()))
        except (OSError, ValueError):
            self.suppressed = True
        finally:
            pipe.close()

    def line(self, line):
        try:
            if not line.startswith(b'DICOMVISION_AI '):
                raise ValueError()
            value = json.loads(line[len(b'DICOMVISION_AI '):])
            if value.get('event') == 'stage' and value.get('stage') in _STAGES:
                try:
                    self.stages.put_nowait(value['stage'])
                except queue.Full:
                    pass
            elif value.get('event') == 'error' and value.get('reason') in ERROR_CODES:
                self.reason = value['reason']
            else:
                self.suppressed = True
        except (ValueError, TypeError, AttributeError, RecursionError):
            self.suppressed = True

    def deliver(self, on_stage):
        # Bound time in callbacks per tick even if a worker floods valid events.
        for _ in range(16):
            try:
                stage = self.stages.get_nowait()
            except queue.Empty:
                return
            on_stage(stage)

    def diagnostic(self):
        if self.uv_transport_failure:
            return 'uv_transport_failure'
        return self.reason or ('worker_output_redacted' if self.suppressed else '')


def _group_exists(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Darwin can transiently report EPERM while killed orphans are reaped.
        # It is not evidence of an empty group; keep ownership and poll again.
        return True


def _signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        # A signal racing group teardown is not proof of exit. The final
        # existence check still has to observe ESRCH before releasing the slot.
        pass


def _stop_unix(process):
    if _group_exists(process.pid):
        _signal_group(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + .2
        while _group_exists(process.pid):
            if time.monotonic() >= deadline:
                _signal_group(process.pid, signal.SIGKILL)
                break
            process.poll()
            time.sleep(.01)
    process.wait(timeout=5)
    # poll()/wait() only accounts for the leader. Retain the slot until the
    # entire process group disappears, including children with closed pipes.
    deadline = time.monotonic() + 5
    while _group_exists(process.pid):
        if time.monotonic() >= deadline:
            raise WorkerCleanupError('process_tree_cleanup_failed')
        time.sleep(.01)


def _run_command(command, *, cancel, on_stage, timeout, cwd, env, admission=None,
                 reservation=None, monitor=None, classify_uv_network=False):
    if cancel.is_set():
        raise WorkerCancelled('cancelled')
    guard = admission or nullcontext
    if reservation is None:
        slot = _Slot()
        with guard():
            slot.acquire()
    else:
        slot = reservation.consume()
    process = None
    job = None
    readers = []
    output = _Output(classify_uv_network)
    cleaned = False
    ipc_identity = None
    try:
        if cancel.is_set():
            raise WorkerCancelled('cancelled')
        if monitor is not None:
            monitor()
        options = {'start_new_session': True}
        if os.name == 'nt':
            from .windows_process import WindowsJob
            job = WindowsJob()
            options = {'creationflags': 0x00000004 | 0x08000000 | 0x00000200}
        started = time.monotonic()
        with guard():
            if cancel.is_set():
                raise WorkerCancelled('cancelled')
            try:
                if os.name != 'nt':
                    # Only socket names live here, never TMPDIR, images or caches.
                    slot.ipc_root = Path(tempfile.mkdtemp(prefix='dvai-', dir='/tmp')).resolve()
                    info = slot.ipc_root.lstat()
                    ipc_identity = (info.st_dev, info.st_ino)
                    env = dict(env, DICOMVISION_AI_IPC_DIR=str(slot.ipc_root))
                process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, **options)
            except OSError:
                return WorkerResult(-1, 'worker_start_failed')
            if job is not None:
                job.attach_and_resume(int(process._handle))
        for pipe, protocol in ((process.stdout, True), (process.stderr, False)):
            thread = threading.Thread(target=output.drain, args=(pipe, protocol), daemon=True)
            thread.start()
            readers.append(thread)
        while True:
            output.deliver(on_stage)
            if monitor is not None:
                monitor()
            if cancel.is_set():
                raise WorkerCancelled('cancelled')
            if time.monotonic() - started >= timeout:
                raise WorkerTimeout('worker_timeout')
            code = process.poll()
            if code is not None:
                break
            cancel.wait(.01)
    finally:
        try:
            if process is not None:
                if job is not None:
                    # Includes already-exited leader and failed job assignment.
                    job.close()
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=5)
                else:
                    _stop_unix(process)
            elif job is not None:
                job.close()
            for reader in readers:
                reader.join(timeout=5)
                if reader.is_alive():
                    raise WorkerCleanupError('process_pipe_cleanup_failed')
            if process is not None:
                # Assignment can fail before either drain thread starts.
                process.stdout.close()
                process.stderr.close()
            if slot.ipc_root is not None:
                try:
                    info = slot.ipc_root.lstat()
                    if ((info.st_dev, info.st_ino) != ipc_identity
                            or not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                            or stat.S_IMODE(info.st_mode) != 0o700):
                        raise OSError('invalid_ipc_directory')
                    shutil.rmtree(slot.ipc_root)
                    slot.ipc_root = None
                except OSError:
                    raise WorkerCleanupError('ipc_cleanup_failed') from None
            cleaned = True
        except WorkerCleanupError:
            raise
        except BaseException:
            # OS/wait failures also leave ownership uncertain. Do not expose
            # command arguments or paths, or let callers treat this as safe.
            raise WorkerCleanupError('process_tree_cleanup_failed') from None
        finally:
            if cleaned and reservation is None:
                slot.close()
            elif not cleaned:
                # Fail closed even if the caller catches the cleanup exception.
                _QUARANTINED_SLOTS.append((slot, job, process))
    output.deliver(on_stage)
    if cancel.is_set():
        raise WorkerCancelled('cancelled')
    return WorkerResult(code, output.diagnostic())


def _worker_environment(root):
    # Allowlist rather than strip: never propagate capability/cloud credentials,
    # packaged PYTHONHOME/loader overrides or user Python customization.
    env = {key: os.environ[key] for key in ('SystemRoot', 'WINDIR', 'COMSPEC', 'LANG', 'LC_ALL')
           if key in os.environ}
    env.update(HOME=str(root), USERPROFILE=str(root), APPDATA=str(root), LOCALAPPDATA=str(root),
        TMPDIR=str(root), TEMP=str(root), TMP=str(root), PYTHONUNBUFFERED='1',
        PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
        PATH=os.defpath, XDG_CONFIG_HOME=str(root), XDG_CACHE_HOME=str(root),
        NUMBA_CACHE_DIR=str(root / 'numba'), MPLCONFIGDIR=str(root / 'matplotlib'),
        PYTORCH_ENABLE_MPS_FALLBACK='0')
    return env


def _materialize_bridge(root):
    path = root / 'bridge.py'
    path.write_text(BRIDGE_SOURCE, encoding='utf-8')
    path.chmod(0o600)
    return path


@contextmanager
def _worker_directory(*, prefix, dir=None):
    # No TemporaryDirectory finalizer: uncertain children may still use this
    # tree after the exception and all Python references have been discarded.
    root = Path(tempfile.mkdtemp(prefix=prefix, dir=dir))
    preserve = False
    try:
        yield root
    except WorkerCleanupError:
        preserve = True
        raise
    finally:
        if not preserve:
            shutil.rmtree(root)


def _launch(config, mode, root, request, cancel, on_stage, admission=None,
            reservation=None, monitor=None):
    if not config.python_path or not config.python_path.is_file():
        raise ValueError('python_unavailable')
    if not config.weights_path or not config.weights_path.is_dir():
        raise ValueError('model_unavailable')
    with _worker_directory(prefix='dicomvision-ai-runtime-', dir=root) as runtime:
        script = _materialize_bridge(runtime)
        manifest = runtime / 'manifest.json'
        manifest.write_text(json.dumps(dict(request, weights_path=str(config.weights_path),
                                            job_root=str(root))), encoding='utf-8')
        manifest.chmod(0o600)
        controls = {}
        if reservation is not None:
            controls['reservation'] = reservation
        if monitor is not None:
            controls['monitor'] = monitor
        return _run_command([str(config.python_path), '-I', '-B', str(script), mode, str(manifest)],
            cancel=cancel, on_stage=on_stage,
            timeout=config.probe_timeout_seconds if mode == 'probe' else config.timeout_seconds,
            cwd=runtime, env=_worker_environment(runtime), admission=admission, **controls)


def _run_probe(config, *, root, cancel=None, admission=None):
    # The caller's result directory may be unconditionally removed. Keep all
    # child-owned paths outside it and publish only a bounded, completed reply.
    with _worker_directory(prefix='dicomvision-ai-probe-worker-') as scratch:
        result = _launch(config, 'probe', scratch,
            {'protocol': 1, 'config_generation': config.generation},
            cancel if cancel is not None else threading.Event(), lambda stage: None, admission)
        if result.returncode == 0:
            info = read_document(scratch / 'result.json')
            (root / 'result.json').write_text(json.dumps(info), encoding='utf-8')
        return result


def run_worker(config: LocalAiConfig, *, manifest_path: Path, cancel: threading.Event,
               on_stage: Callable[[str], None], admission=None, reservation=None, monitor=None) -> WorkerResult:
    """Run a host-created request; the caller owns source/result scratch cleanup.

    Manifest v1: exactly protocol, config_generation, organs, device. Source is
    source.nrrd beside the manifest; result.json and organ.nrrd are written there.
    The caller must use a private, empty-per-job directory, validate source NRRD
    first, enforce disk budgets and reject any incomplete/invalid result batch.
    """
    if cancel.is_set():
        raise WorkerCancelled('cancelled')
    config = discover_environment(config)
    try:
        manifest_path = Path(manifest_path).absolute()
        request = read_document(manifest_path)
        if (set(request) != {'protocol', 'config_generation', 'organs', 'device'}
                or type(request['protocol']) is not int or request['protocol'] != 1
                or type(request['config_generation']) is not int
                or request['config_generation'] != config.generation
                or request['device'] not in ('auto', 'gpu', 'mps', 'cpu')
                or not isinstance(request['organs'], list) or not 1 <= len(request['organs']) <= 128
                or any(not isinstance(organ, str) for organ in request['organs'])
                or len(set(request['organs'])) != len(request['organs'])):
            raise ValueError()
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError('invalid_manifest') from None
    root = manifest_path.parent
    if not (root / 'source.nrrd').is_file() or (root / 'result.json').exists():
        raise ValueError('invalid_manifest')
    controls = {}
    if admission is not None:
        controls['admission'] = admission
    if reservation is not None:
        controls['reservation'] = reservation
    if monitor is not None:
        controls['monitor'] = monitor
    return _launch(config, 'run', root, request, cancel, on_stage, **controls)
