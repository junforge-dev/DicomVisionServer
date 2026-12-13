"""Explicit, transactional provisioning of independent local imaging runtimes."""
from contextlib import contextmanager
import errno
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import ssl
import stat
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import getproxies, urlopen
from uuid import uuid4
import zipfile

from . import nodule_worker
from .environment import MODEL, LocalAiConfig, discover_environment, probe_environment, read_document
from .model_transfer import transfer as _transfer_pinned_model
from .process import WorkerBusy, WorkerCleanupError, WorkerTimeout, _run_command, _worker_environment
from app.models.segmentation import SegmentationValidationError

ASSETS = Path(__file__).with_name('managed_assets')
TRAINER = 'nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres'
MODEL_URL = f'https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/{MODEL}.zip'
MODEL_ZIP_SHA = '0baa2c8de2975600eb31801dd5c1825cd2b356f794498659cf3348714c073394'
MODEL_DIGESTS = {
    'fold_0/checkpoint_final.pth': '1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac',
    'plans.json': 'd1cb3c15f53dc36fdb618e0f9082573d1f50b74a9b5fa73094ac8680845839f1',
    'dataset.json': 'e804e08ad8912e3a6f541741c8c78799d75acbd3f4f3f18ff5f211bbd3da961a',
}
NODULE_BUNDLE = f'https://huggingface.co/MONAI/{nodule_worker.MODEL}/resolve/{nodule_worker.REVISION}/'
NODULE_FILES = {'configs/inference.json': nodule_worker.CONFIG_SHA, 'models/model.pt': nodule_worker.WEIGHT_SHA}
PINNED_MODEL_SIZES = {
    (MODEL_URL, MODEL_ZIP_SHA): 135386075,
    (NODULE_BUNDLE + 'models/model.pt?download=true', nodule_worker.WEIGHT_SHA): 83709381,
}
PYTHON = {'radiomics': '3.9.25', 'totalseg': '3.12.13', 'nodules': '3.12.13'}
MIN_FREE_GIB = {'radiomics': 2, 'totalseg': 10, 'nodules': 4}
PYPI = 'https://files.pythonhosted.org/packages/'
PYPI_MIRROR = 'https://mirrors.tuna.tsinghua.edu.cn/pypi/web/'
UV = {
    'darwin-arm64': ('7b/5e/cf7b94ed3b1932c2a62573dcd388ad6c1da5c52111cd71ab7f20faa4a0aa/uv-0.11.26-py3-none-macosx_11_0_arm64.whl',
                     '7b6d078d2ce83897884c2330c0676f27be4bf3d223fb2a409460f579fb5f0a98'),
    'darwin-x86_64': ('ec/80/525b73c8188e7052343e7109466a08fcd5195055aff4b0346ce3622e48cb/uv-0.11.26-py3-none-macosx_10_12_x86_64.whl',
                      'a58a06e5a4b0035538d3ab4160ad74c716076ea7148eb3317171c6276ac020b4'),
    'windows-amd64': ('d0/13/9c588226d5b478328d739e654944430719f3ffe8999d6a24d425ec9664ab/uv-0.11.26-py3-none-win_amd64.whl',
                      'd95567e9470dc48ff03265f420c3c6973f6437f18a79d5e00b6eb4b2d9379907'),
}
WHEELS = {
    'darwin-arm64': ('pyradiomics-3.1.0-cp39-cp39-macosx_11_0_arm64.whl',
                     '79d48e9484ba14760a2932d4ebcfd45b693be06364ec35ffcdc03125d422e0ff'),
    'darwin-x86_64': ('d0/09/80f28d9dd26e6952d779f2fff6fc37a61a6f5bbfcfc7bd96864a7b84fa9f/pyradiomics-3.1.0-cp39-cp39-macosx_11_0_x86_64.whl',
                      '8552b9cfa77502ff071d7cb8a1aa3388d23abbce5ea0819864128469c9139a1e'),
    'windows-amd64': ('0c/42/9bcefd036d0170295df6a545433548917c71687e029bae9d87e8a720432d/pyradiomics-3.1.0-cp39-cp39-win_amd64.whl',
                      '1411f19206a844404110e31c9a211b0e10ae6e32b04153747c7c139fa466fcec'),
}


class InstallBusy(RuntimeError):
    pass


def target(tool='radiomics'):
    if tool not in PYTHON:
        raise ValueError('unknown managed tool')
    key = f'{platform.system().lower()}-{platform.machine().lower()}'
    if tool != 'radiomics' and key == 'darwin-x86_64':
        return None
    if key.startswith('darwin') and int(platform.mac_ver()[0].split('.')[0]) < (11 if tool == 'radiomics' else 14):
        return None
    return key if key in UV else None


def default_root():
    base = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local')) if os.name == 'nt' else Path.home() / 'Library/Application Support'
    return base / 'DicomVision' / 'AI-tools'


def interpreter(folder):
    return folder / 'venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def _profile(key, tool):
    lock = (ASSETS / f'{tool}-{key}.txt').read_bytes()
    if tool == 'nodules':
        digest = json.dumps([NODULE_BUNDLE, NODULE_FILES], sort_keys=True)
    else:
        digest = WHEELS[key][1] if tool == 'radiomics' else MODEL_ZIP_SHA
    return hashlib.sha256(lock + f'{digest}:cpython-{PYTHON[tool]}:1'.encode()).hexdigest()


def current(root, tool='radiomics'):
    key = target(tool)
    folder = root / tool
    try:
        record = read_document(folder / 'current.json', 4096)
        generation = record['generation']
        if (not key or record.get('target') != key or record.get('profile') != _profile(key, tool)
                or not isinstance(generation, str) or not re.fullmatch('[0-9a-f]{32}', generation)):
            return None
        path = interpreter(folder / generation)
        return path if not (folder / generation).is_symlink() and path.is_file() else None
    except (OSError, ValueError, KeyError):
        return None


@contextmanager
def install_lock(root, tool='radiomics'):
    if tool not in PYTHON:
        raise ValueError('unknown managed tool')
    folder = root / tool
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (folder / '.install-lock').open('a+b') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:
            raise InstallBusy('another installation is active') from exc
        yield


def _check(cancel):
    if cancel.is_set():
        raise InterruptedError('installation cancelled')


def _transient_download_error(exc):
    if isinstance(exc, HTTPError):
        return exc.code in (408, 429, 500, 502, 503, 504)
    cause = exc.reason if isinstance(exc, URLError) else exc
    return isinstance(cause, (TimeoutError, ConnectionError, socket.gaierror, IncompleteRead))


def _download_pinned(url, digest, destination, cancel, size, context, stage, progress):
    last_count, next_update = 0, 0.

    def report(count):
        nonlocal last_count, next_update
        now = monotonic()
        if progress and last_count < count < size and now >= next_update:
            progress(dict(stage=stage, received=count, total=size))
            last_count, next_update = count, now + .4

    stream = destination.open('x+b')
    try:
        with stream:
            if progress:
                progress(dict(stage=stage, received=0, total=size))
            _transfer_pinned_model(url, destination, size, context, cancel, report)
            _check(cancel)
            if stream.seek(0, os.SEEK_END) != size:
                raise ValueError('installer download length mismatch')
            stream.seek(0)
            if _model_digest(stream, cancel) != digest:
                raise ValueError('installer download checksum mismatch')
            _check(cancel)
            if progress:
                progress(dict(stage=stage, received=size, total=size))
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def _download(url, digest, destination, cancel, limit=64 << 20, *, stage='bootstrap', progress=None):
    context = ssl.create_default_context()
    if platform.system() == 'Darwin' and Path('/etc/ssl/cert.pem').is_file():
        context.load_verify_locations('/etc/ssl/cert.pem')
    _check(cancel)
    size = PINNED_MODEL_SIZES.get((url, digest))
    if size is not None:
        if size > limit:
            raise ValueError('installer download exceeds size limit')
        return _download_pinned(url, digest, destination, cancel, size, context, stage, progress)
    out = destination.open('xb')
    try:
        with out:
            for attempt in range(3):
                _check(cancel)
                out.seek(0)
                out.truncate()
                hasher = hashlib.sha256()
                source_url = PYPI_MIRROR + 'packages/' + url[len(PYPI):] if attempt and url.startswith(PYPI) else url
                label = 'download-mirror' if source_url != url else stage
                if attempt and progress:
                    progress(label)
                try:
                    with urlopen(source_url, timeout=30, context=context) as source:
                        length = getattr(source, 'headers', {}).get('Content-Length', '')
                        expected = int(length) if length.isdecimal() else None
                        if expected is not None and expected > limit:
                            raise ValueError('installer download exceeds size limit')
                        fields = {'stage': label, **({'total': expected} if expected else {})}
                        if progress:
                            progress(fields | {'received': 0})
                        next_update = monotonic() + .4
                        while block := source.read(1 << 20):
                            _check(cancel)
                            if out.tell() + len(block) > limit:
                                raise ValueError('installer download exceeds size limit')
                            hasher.update(block)
                            out.write(block)
                            if expected is not None and out.tell() > expected:
                                raise ValueError('installer download exceeds declared length')
                            if progress and out.tell() != expected and monotonic() >= next_update:
                                progress(fields | {'received': out.tell()})
                                next_update = monotonic() + .4
                        if expected is not None and out.tell() < expected:
                            raise IncompleteRead(b'', expected - out.tell())
                except (OSError, IncompleteRead) as exc:
                    if attempt == 2 or not _transient_download_error(exc):
                        raise
                    cancel.wait(attempt + 1)
                    continue
                _check(cancel)
                if hasher.hexdigest() != digest:
                    raise ValueError('installer download checksum mismatch')
                if progress:
                    progress(fields | {'received': out.tell()})
                return
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def _model_digest(stream, cancel, out=None):
    hasher = hashlib.sha256()
    total = 0
    while block := stream.read(1 << 20):
        _check(cancel)
        total += len(block)
        if total > 192 << 20:
            raise ValueError('model file exceeds size limit')
        hasher.update(block)
        if out is not None:
            out.write(block)
    return hasher.hexdigest()


def extract_model(archive, models, cancel):
    with zipfile.ZipFile(archive) as contents:
        for relative, expected in MODEL_DIGESTS.items():
            name = f'{MODEL}/{TRAINER}/{relative}'
            path = models / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with contents.open(name) as src, path.open('xb') as dst:
                if _model_digest(src, cancel, dst) != expected:
                    raise ValueError('model file checksum mismatch')


def verify_model(models, cancel):
    for name, expected in MODEL_DIGESTS.items():
        path = models / MODEL / TRAINER / name
        if path.is_file():
            with path.open('rb') as stream:
                if _model_digest(stream, cancel) == expected:
                    continue
        raise SegmentationValidationError('model_unavailable', 'Managed model is missing or changed.')


def _reuse_weights(source, destination, digests, cancel):
    """Copy from a candidate without linking the new runtime to mutable source files."""
    _check(cancel)
    if not source.is_dir():
        return False
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / 'weights'
        for name, expected in digests.items():
            _check(cancel)
            path = source / name
            try:
                info = path.stat()
                if not stat.S_ISREG(info.st_mode) or info.st_size > 192 << 20:
                    return False
                reader = path.open('rb')
            except (FileNotFoundError, PermissionError, NotADirectoryError, IsADirectoryError):
                return False
            with reader:
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as writer:
                    if _model_digest(reader, cancel, writer) != expected:
                        return False
        _check(cancel)
        staged.rename(destination)
    return True


def _prepare_weights(root, folder, cancel, progress, tool):
    models = folder / 'models'
    stage = 'model-nodules' if tool == 'nodules' else 'model-297'
    progress(stage)
    previous = current(root, tool)
    candidates = [previous.parents[2] / 'models'] if previous else []
    if tool == 'totalseg':
        python = os.environ.get('LOCAL_AI_PYTHON_PATH')
        weights = os.environ.get('LOCAL_AI_WEIGHTS_PATH')
        configured = discover_environment(LocalAiConfig(Path(python) if python else None, Path(weights) if weights else None))
        if configured.weights_path:
            candidates.append(configured.weights_path)
    digests = NODULE_FILES if tool == 'nodules' else {f'{MODEL}/{TRAINER}/{k}': v for k, v in MODEL_DIGESTS.items()}
    for source in dict.fromkeys(candidates):
        if _reuse_weights(source, models, digests, cancel):
            return
    if tool == 'nodules':
        for name, sha in NODULE_FILES.items():
            _check(cancel)
            path = models / name
            path.parent.mkdir(parents=True, exist_ok=True)
            _download(NODULE_BUNDLE + name + '?download=true', sha, path, cancel,
                      limit=(1 if name.endswith('.json') else 512) << 20, stage=stage, progress=progress)
    else:
        archive = folder / 'model.zip'
        _download(MODEL_URL, MODEL_ZIP_SHA, archive, cancel, limit=192 << 20, stage=stage, progress=progress)
        progress('unpacking')
        extract_model(archive, models, cancel)
        archive.unlink()


def _build(root, folder, key, cancel, progress, tool):
    progress('bootstrap')
    uv_wheel = folder / 'uv.whl'
    relative_url, digest = UV[key]
    _download(PYPI + relative_url, digest, uv_wheel, cancel, progress=progress)
    uv = folder / ('uv.exe' if os.name == 'nt' else 'uv')
    with zipfile.ZipFile(uv_wheel) as package, package.open('uv-0.11.26.data/scripts/' + uv.name) as src, uv.open('xb') as dst:
        shutil.copyfileobj(src, dst)
    uv.chmod(0o700)
    uv_wheel.unlink()
    env = _worker_environment(folder)
    env.update({k.upper() + '_PROXY': v for k, v in getproxies().items() if k in ('https', 'http')})
    env.update(UV_PYTHON_INSTALL_DIR=str(folder / 'python'), UV_CACHE_DIR=str(root / 'package-cache'),
               UV_NO_CONFIG='1', UV_NO_PROGRESS='1', UV_PYTHON_NO_REGISTRY='1', UV_SYSTEM_CERTS='1',
               UV_DEFAULT_INDEX='https://pypi.org/simple', UV_LINK_MODE='copy')
    def run(stage, *args):
        _check(cancel)
        progress(stage)
        command = [str(uv), *map(str, args)]
        options = dict(cancel=cancel, on_stage=lambda _: None, timeout=600, cwd=folder)
        result = _run_command(command, **options, env=env, classify_uv_network=stage == 'dependencies')
        if stage == 'dependencies' and result.returncode and result.diagnostic_tail == 'uv_transport_failure':
            _check(cancel)
            progress('dependencies-mirror')
            result = _run_command(command, **options, env=env | {'UV_DEFAULT_INDEX': PYPI_MIRROR + 'simple'})
        if result.returncode:
            raise RuntimeError('installation failed: ' + stage)
    version = PYTHON[tool]
    run('python', 'python', 'install', version, '--no-bin', '--no-registry')
    run('environment', 'venv', '--managed-python', '--python', version, folder / 'venv')
    pip = ('pip', 'install', '--python', interpreter(folder), '--no-deps', '--only-binary', ':all:')
    run('dependencies', *pip, '--require-hashes', '--find-links', ASSETS, '-r', ASSETS / f'{tool}-{key}.txt')
    if tool in ('totalseg', 'nodules'):
        _prepare_weights(root, folder, cancel, progress, tool)
        uv.unlink()
        return
    wheel_url, digest = WHEELS[key]
    if '/' in wheel_url:
        wheel = folder / Path(wheel_url).name
        progress('pyradiomics')
        _download(PYPI + wheel_url, digest, wheel, cancel, stage='pyradiomics', progress=progress)
    else:
        wheel = ASSETS / wheel_url
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != digest:
            raise ValueError('bundled wheel checksum mismatch')
    run('pyradiomics', *pip, '--offline', wheel)
    uv.unlink()


def _verify(python, cancel, tool):
    if tool == 'nodules':
        from .nodules import probe_runtime
        try:
            report = probe_runtime(python=python, bundle=python.parents[2] / 'models', cancel=cancel, admission=None)
        except OSError as exc:
            if exc.errno == errno.ENOEXEC or getattr(exc, 'winerror', None) in (193, 216):
                raise SegmentationValidationError('nodule-runtime-unavailable', 'Invalid managed interpreter.') from None
            raise
        _check(cancel)
        if (not isinstance(report, dict) or report.get('model') != nodule_worker.MODEL
                or report.get('bundle_version') != '0.6.10' or report.get('monai_version') != '1.5.1'
                or report.get('torch_version') not in ('2.15.0', '2.15.0+cpu')
                or report.get('devices') not in (['cpu'], ['cpu', 'cuda'])):
            raise SegmentationValidationError('nodule-version-mismatch', 'Managed nodule runtime verification failed.')
        return
    if tool == 'totalseg':
        models = python.parents[2] / 'models'
        verify_model(models, cancel)
        # On first launch macOS validates the newly installed native libraries before the model probe.
        caps = probe_environment(LocalAiConfig(python, models, probe_timeout_seconds=300), cancel=cancel)
        _check(cancel)
        if caps.reason == 'busy':
            raise WorkerBusy('busy')
        if caps.reason == 'probe_timeout':
            raise WorkerTimeout('probe_timeout')
        if not caps.model_ready or caps.engine_version != '2.18.0' or 'cpu' not in caps.devices or len(caps.organs) != 117:
            raise SegmentationValidationError('model_unavailable', 'Task 297 environment verification failed.')
        return
    from app.services.segmentation.radiomics import probe_runtime
    result = probe_runtime(cancel=cancel, admission=None, python=python)
    if result['versions'] != {'PyRadiomics': '3.1.0', 'SimpleITK': '2.4.1', 'numpy': '1.26.4'}:
        raise SegmentationValidationError('radiomics-version-mismatch', 'Managed runtime versions changed.')


def install(root, *, tool='radiomics', cancel=None, progress=lambda _: None, repair=False):
    key = target(tool)
    if not key:
        raise ValueError(f'unsupported {tool} platform')
    root = Path(root).absolute()
    cancel = cancel or Event()
    _check(cancel)
    with install_lock(root, tool):
        previous = current(root, tool)
        if previous and not repair:
            progress('verification')
            try:
                _verify(previous, cancel, tool)
                return previous
            except SegmentationValidationError as exc:
                _check(cancel)
                if tool == 'nodules' and exc.code not in {
                    'nodule-version-mismatch', 'nodule-self-test-failed', 'nodule-runtime-unavailable',
                    'nodule-worker-failed', 'nodule-invalid-result', 'model_unavailable',
                }:
                    raise
                progress('repair')
        required = MIN_FREE_GIB[tool]
        if shutil.disk_usage(root).free < required * 1024**3:
            raise OSError(f'installation requires {required} GiB free space')
        generation = uuid4().hex
        folder = root / tool / generation
        folder.mkdir(mode=0o700)
        try:
            _build(root, folder, key, cancel, progress, tool)
            progress('verification')
            python = interpreter(folder)
            _verify(python, cancel, tool)
            _check(cancel)
            record = folder / 'complete.json'
            record.write_text(json.dumps(dict(generation=generation, profile=_profile(key, tool), target=key)), encoding='utf-8')
            os.replace(record, folder.parent / 'current.json')
        except WorkerCleanupError:
            # Supervision could not confirm all children exited. Preserve this private tree.
            raise
        except BaseException:
            shutil.rmtree(folder)
            raise
        return python


def cli(argv, tool):
    import argparse
    import signal
    import sys
    from threading import Thread

    parser = argparse.ArgumentParser(description=f'Install a private {tool} runtime')
    parser.add_argument('--root', type=Path, default=default_root())
    parser.add_argument('--repair', action='store_true')
    parser.add_argument('--watch-parent', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    cancel = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: cancel.set())
    if args.watch_parent:
        def watch_pipe():
            try:
                os.read(0, 1)
            finally:
                cancel.set()
        Thread(target=watch_pipe, daemon=True).start()
    def report(update):
        event = {'stage': update} if isinstance(update, str) else update
        try:
            print('DICOMVISION_INSTALL', json.dumps(event, separators=(',', ':')), file=sys.stderr, flush=True)
        except BrokenPipeError:
            raise InterruptedError('installer listener closed') from None

    path = install(args.root, tool=tool, cancel=cancel, repair=args.repair, progress=report)
    print(json.dumps({'generation': path.parent.parent.parent.name}), flush=True)
