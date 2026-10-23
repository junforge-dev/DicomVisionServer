"""Bounded host discovery and generation-bound external runtime probing."""
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import re
import tempfile


MODEL = 'Dataset297_TotalSegmentator_total_3mm_1559subj'


@dataclass(frozen=True)
class LocalAiConfig:
    python_path: Path | None = None
    weights_path: Path | None = None
    generation: int = 0
    timeout_seconds: float = 3600
    probe_timeout_seconds: float = 30

    def __post_init__(self):
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError('invalid_config')
        for value in (self.timeout_seconds, self.probe_timeout_seconds):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError('invalid_config')
        for name in ('python_path', 'weights_path'):
            value = getattr(self, name)
            if value is not None:
                # abspath, not resolve: resolving python's symlink escapes its venv.
                object.__setattr__(self, name, Path(os.path.abspath(Path(value).expanduser())))


@dataclass(frozen=True)
class LocalAiCapabilities:
    config_generation: int
    engine_version: str | None
    devices: tuple[str, ...]
    organs: tuple[str, ...]
    model_ready: bool
    reason: str | None


def discover_environment(config: LocalAiConfig) -> LocalAiConfig:
    home = Path.home()
    roots = [home / 'Applications/TotalSegmentator-Local/venv',
             home / 'TotalSegmentator-Local/venv']
    if os.environ.get('LOCALAPPDATA'):
        roots.append(Path(os.environ['LOCALAPPDATA']) / 'TotalSegmentator-Local/venv')
    roots.extend(Path(os.environ[key]) for key in ('VIRTUAL_ENV', 'CONDA_PREFIX') if os.environ.get(key))
    python = config.python_path
    if python is None:
        suffixes = ('Scripts/python.exe', 'python.exe') if os.name == 'nt' else ('bin/python',)
        python = next((root / suffix for root in roots for suffix in suffixes
                       if (root / suffix).is_file()), None)
    weights = config.weights_path
    if weights is None:
        candidates = []
        if python:
            venv = python.parent.parent if python.parent.name.lower() in {'bin', 'scripts'} else python.parent
            candidates.append(venv.parent / 'models/nnunet/results')
        candidates.extend([home / 'Applications/TotalSegmentator-Local/models/nnunet/results',
                           home / '.totalsegmentator/nnunet/results'])
        weights = next((path for path in candidates if (path / MODEL).is_dir()), None)
    if weights:
        for candidate in (weights, *list(weights.parents)[:3]):
            if candidate.name == MODEL:
                weights = candidate.parent
                break
    return replace(config, python_path=python, weights_path=weights)


def read_document(path: Path, limit: int = 65536) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('invalid_protocol')
            result[key] = value
        return result
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('invalid_protocol')
    try:
        result = json.loads(data, object_pairs_hook=unique)
    except RecursionError:
        raise ValueError('invalid_protocol') from None
    if not isinstance(result, dict):
        raise ValueError('invalid_protocol')
    return result


def probe_environment(config: LocalAiConfig, *, cancel=None, admission=None) -> LocalAiCapabilities:
    from .process import WorkerBusy, WorkerTimeout, _run_probe
    if admission is not None:
        with admission():
            pass
    config = discover_environment(config)

    def unavailable(reason):
        return LocalAiCapabilities(config.generation, None, (), (), False, reason)

    if not config.python_path or not config.python_path.is_file():
        return unavailable('python_unavailable')
    if not config.weights_path or not config.weights_path.is_dir():
        return unavailable('model_unavailable')
    try:
        with tempfile.TemporaryDirectory(prefix='dicomvision-ai-probe-') as directory:
            root = Path(directory)
            controls = {} if admission is None and cancel is None else {'cancel': cancel, 'admission': admission}
            result = _run_probe(config, root=root, **controls)
            if result.returncode:
                from .process import ERROR_CODES
                reason = result.diagnostic_tail.strip()
                return unavailable(reason if reason in ERROR_CODES else 'probe_failed')
            info = read_document(root / 'result.json')
        expected = {'protocol', 'config_generation', 'engine_version', 'devices', 'organs', 'model_ready', 'reason'}
        if (set(info) != expected or type(info['protocol']) is not int or info['protocol'] != 1
                or type(info['config_generation']) is not int or info['config_generation'] != config.generation
                or info['model_ready'] is not True or info['reason'] is not None
                or not isinstance(info['engine_version'], str)
                or not re.fullmatch(r'[0-9][A-Za-z0-9.+_-]{0,63}', info['engine_version'])):
            return unavailable('invalid_protocol')
        devices, organs = info['devices'], info['organs']
        if (not isinstance(devices, list) or not devices or len(devices) > 3
                or any(device not in ('gpu', 'mps', 'cpu') for device in devices)
                or len(set(devices)) != len(devices)
                or not isinstance(organs, list) or not 1 <= len(organs) <= 128
                or any(not isinstance(organ, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', organ) for organ in organs)
                or len(set(organs)) != len(organs)):
            return unavailable('invalid_protocol')
        return LocalAiCapabilities(config.generation, info['engine_version'], tuple(devices), tuple(organs), True, None)
    except WorkerBusy:
        return unavailable('busy')
    except WorkerTimeout:
        return unavailable('probe_timeout')
    except (OSError, ValueError, TypeError, KeyError):
        return unavailable('invalid_protocol')
