"""Bounded process-tree supervision backed by radforge_ai.process_supervisor."""
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Callable

from radforge_ai.process_supervisor import (
    ERROR_CODES,
    OutputCollector as _Output,
    STAGES as _STAGES,
    InferenceSlot,
    WorkerBusy,
    WorkerCancelled,
    WorkerCleanupError,
    WorkerReservation,
    WorkerResult,
    WorkerTimeout,
    build_worker_environment,
    group_exists as _group_exists,
    run_supervised_command,
    signal_group as _signal_group,
    stop_unix_process_tree as _base_stop_unix,
    worker_directory as _worker_directory,
)

from .bridge import BRIDGE_SOURCE
from .environment import LocalAiConfig, discover_environment, read_document

_QUARANTINED_SLOTS = []
_LOCAL_SLOT_LOCK = threading.Lock()


def _windows_slot():
    from .windows_process import WindowsSlot

    return WindowsSlot()


def _windows_job():
    from .windows_process import WindowsJob

    return WindowsJob()


class _Slot(InferenceSlot):
    def __init__(self) -> None:
        super().__init__(
            posix_lock_path='/tmp/dicomvision-local-ai.lock',
            windows_mutex_name='Global\\DicomVisionLocalAi',
            quarantined_slots=_QUARANTINED_SLOTS,
            local_lock=_LOCAL_SLOT_LOCK,
            windows_slot_factory=_windows_slot,
            is_nt=lambda: os.name == 'nt',
        )


def _make_slot():
    return _Slot()


@contextmanager
def reserve_worker(*, admission=None):
    slot = _make_slot()
    with (admission or nullcontext)():
        slot.acquire()
    reservation = WorkerReservation(slot, quarantined_slots=_QUARANTINED_SLOTS)
    try:
        yield reservation
    finally:
        reservation.close()


def _stop_unix(process):
    if _group_exists(process.pid):
        _signal_group(process.pid, 15)
        deadline = time.monotonic() + .2
        while _group_exists(process.pid):
            if time.monotonic() >= deadline:
                _signal_group(process.pid, 9)
                break
            process.poll()
            time.sleep(.01)
    process.wait(timeout=5)
    deadline = time.monotonic() + 5
    while _group_exists(process.pid):
        if time.monotonic() >= deadline:
            raise WorkerCleanupError('process_tree_cleanup_failed')
        time.sleep(.01)


def _run_command(command, *, cancel, on_stage, timeout, cwd, env, admission=None,
                 reservation=None, monitor=None, classify_uv_network=False):
    return run_supervised_command(
        command,
        cancel=cancel,
        on_stage=on_stage,
        timeout=timeout,
        cwd=cwd,
        env=env,
        slot_factory=_make_slot,
        admission=admission,
        reservation=reservation,
        monitor=monitor,
        classify_uv_network=classify_uv_network,
        stop_unix=lambda proc: _stop_unix(proc),
        windows_job_factory=_windows_job,
        is_nt=lambda: os.name == 'nt',
        popen=lambda *args, **kwargs: subprocess.Popen(*args, **kwargs),
        mkdtemp=lambda *args, **kwargs: tempfile.mkdtemp(*args, **kwargs),
        rmtree=lambda path: shutil.rmtree(path),
        output_factory=lambda **kwargs: _Output(**kwargs),
        quarantined_slots=_QUARANTINED_SLOTS,
    )


def _worker_environment(root):
    return build_worker_environment(root)


def _materialize_bridge(root):
    path = root / 'bridge.py'
    path.write_text(BRIDGE_SOURCE, encoding='utf-8')
    path.chmod(0o600)
    return path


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
