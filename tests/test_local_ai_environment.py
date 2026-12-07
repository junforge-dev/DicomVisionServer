import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest


def modules():
    assert importlib.util.find_spec('app.services.local_ai') is not None, 'Task 4 package missing'
    return importlib.import_module('app.services.local_ai.environment')


def bridge_namespace():
    modules()
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    namespace = {'__name__': 'bridge_test'}
    exec(compile(BRIDGE_SOURCE, '<bridge>', 'exec'), namespace)
    return namespace


def model(tmp_path):
    root = tmp_path / 'weights'
    trainer = root / 'Dataset297_TotalSegmentator_total_3mm_1559subj' / 'nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres'
    (trainer / 'fold_0').mkdir(parents=True)
    (trainer / 'fold_0/checkpoint_final.pth').write_bytes(b'fixture only')
    (trainer / 'plans.json').write_text(json.dumps({
        'dataset_name': 'Dataset297_TotalSegmentator_total_3mm_1559subj',
        'plans_name': 'nnUNetPlans', 'configurations': {'3d_fullres': {'spacing': [3, 3, 3]}}
    }))
    (trainer / 'dataset.json').write_text(json.dumps({
        'channel_names': {'0': 'CT'}, 'labels': {'background': 0, 'liver': 1},
        'file_ending': '.nii.gz'
    }))
    return root, trainer


def fake_runtime(monkeypatch, *, bad_api=False, fail=False):
    calls = []

    def inference(input, output, *, task, fast, robust_crop, roi_subset, device,
                  nr_thr_resamp, nr_thr_saving):
        calls.append((device, task, fast, robust_crop, roi_subset))
        if fail:
            raise RuntimeError('GPU failed: /private/patient secret-token')

    api = SimpleNamespace(
        totalsegmentator=(lambda: None) if bad_api else inference,
        get_task_config=lambda *a, **kw: {
            'task_id': 297, 'trainer': 'nnUNetTrainer_4000epochs_NoMirroring',
            'model': '3d_fullres', 'folds': [0], 'resample': 3.0,
        },
        select_device=lambda device: device,
    )
    libs = SimpleNamespace(download_pretrained_weights=lambda *a: None)
    fake_predictor_runtime(monkeypatch)
    for key, value in {
        'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            inference_mode=lambda: (lambda function: function), autocast=lambda *a, **kw: nullcontext()),
        'SimpleITK': SimpleNamespace(), 'nibabel': SimpleNamespace(),
        'totalsegmentator': SimpleNamespace(python_api=api, libs=libs), 'totalsegmentator.python_api': api,
        'totalsegmentator.libs': libs,
        'totalsegmentator.nnunet': SimpleNamespace(),
        'totalsegmentator.map_to_binary': SimpleNamespace(class_map={'total': {1: 'liver'}}),
    }.items():
        monkeypatch.setitem(sys.modules, key, value)
    monkeypatch.setattr(importlib.metadata, 'version', lambda name: '2.18.0')
    return calls, api


def fake_predictor_runtime(monkeypatch):
    class Tensor:
        ndim = 4
        shape = (1, 2, 3, 4)
        def __getitem__(self, index):
            return ('unpadded', index)

    class Predictor:
        def __init__(self, perform_everything_on_device=True, device=None):
            self.perform_everything_on_device = perform_everything_on_device
            self.device = device or SimpleNamespace(type='cuda')
            self.configuration_manager = SimpleNamespace(patch_size=(2, 3, 4))
            self.network = SimpleNamespace(to=lambda device: self.network, eval=lambda: None)

        def _internal_get_sliding_window_slicers(self, image_size):
            return ['fixture-slicer']

        def _internal_predict_sliding_window_return_logits(self, data, slicers, do_on_device=True):
            return Tensor()

        def predict_sliding_window_return_logits(self, input_image):
            # Reproduce the installed predictor's catch, below the public API.
            try:
                return self._internal_predict_sliding_window_return_logits(input_image, [], True)
            except RuntimeError:
                return self._internal_predict_sliding_window_return_logits(input_image, [], False)

        def predict_from_files(self, list_of_lists_or_source_folder,
                               output_folder_or_list_of_truncated_output_files,
                               save_probabilities=False, overwrite=True,
                               num_processes_preprocessing=8, num_processes_segmentation_export=8,
                               folder_with_segs_from_prev_stage=None, num_parts=1, part_id=0,
                               use_cropped_logits_resampling=False):
            return 'parallel'

        def predict_from_files_sequential(self, list_of_lists_or_source_folder,
                                         output_folder_or_list_of_truncated_output_files,
                                         save_probabilities=False, overwrite=True,
                                         folder_with_segs_from_prev_stage=None,
                                         use_cropped_logits_resampling=False):
            self.sequential_calls = getattr(self, 'sequential_calls', 0) + 1
            if hasattr(self, 'failure'):
                raise self.failure
            return (list_of_lists_or_source_folder, output_folder_or_list_of_truncated_output_files,
                    save_probabilities, overwrite, folder_with_segs_from_prev_stage,
                    use_cropped_logits_resampling, self.device)

    predictor_module = SimpleNamespace(nnUNetPredictor=Predictor, empty_cache=lambda device: None,
        dummy_context=nullcontext,
        pad_nd_image=lambda data, *args: (data, (slice(None),) * 4))
    for key, value in {
        'nnunetv2': SimpleNamespace(), 'nnunetv2.inference': SimpleNamespace(predict_from_raw_data=predictor_module),
        'nnunetv2.inference.predict_from_raw_data': predictor_module,
    }.items():
        monkeypatch.setitem(sys.modules, key, value)
    return Predictor, Tensor


def test_venv_symlink_is_not_resolved(tmp_path, monkeypatch):
    env = modules()
    python = tmp_path / 'venv/bin/python'
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    config = env.discover_environment(env.LocalAiConfig(python, tmp_path / 'weights', 7))
    assert config.python_path == python
    assert config.python_path.is_symlink()
    assert config.generation == 7


def test_explicit_paths_override_bounded_discovery(tmp_path, monkeypatch):
    env = modules()
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    explicit = tmp_path / 'does-not-exist/bin/python'
    weights = tmp_path / 'chosen-weights'
    config = env.discover_environment(env.LocalAiConfig(explicit, weights, 2))
    assert config.python_path == explicit
    assert config.weights_path == weights
    discovered = tmp_path / 'Applications/TotalSegmentator-Local/venv/bin/python'
    discovered.parent.mkdir(parents=True)
    discovered.symlink_to(sys.executable)
    assert env.discover_environment(env.LocalAiConfig(None, None, 3)).python_path == discovered


@pytest.mark.parametrize('damage', ['missing', 'empty', 'wrong_model', 'wrong_channel', 'bad_api'])
def test_missing_weights_and_bad_api_fail_offline(tmp_path, monkeypatch, damage):
    ns = bridge_namespace()
    root, trainer = model(tmp_path)
    fake_runtime(monkeypatch, bad_api=damage == 'bad_api')
    if damage == 'missing':
        (trainer / 'fold_0/checkpoint_final.pth').unlink()
    elif damage == 'empty':
        (trainer / 'fold_0/checkpoint_final.pth').write_bytes(b'')
    elif damage == 'wrong_model':
        (trainer / 'plans.json').write_text('{"dataset_name":"Dataset298"}')
    elif damage == 'wrong_channel':
        (trainer / 'dataset.json').write_text('{"channel_names":{"0":"MR"}}')
    with pytest.raises(Exception, match='model_unavailable|incompatible_api'):
        ns['capabilities'](root, 4)


def test_explicit_gpu_failure_has_no_cpu_retry(tmp_path, monkeypatch):
    ns = bridge_namespace()
    root, _ = model(tmp_path)
    calls, api = fake_runtime(monkeypatch, fail=True)
    info = ns['capabilities'](root, 4)
    with pytest.raises(RuntimeError, match='GPU failed'):
        ns['infer'](tmp_path, ['liver'], 'gpu', info, root)
    assert calls == [('gpu', 'total', True, True, ['liver'])]
    assert api.select_device('gpu') == 'cuda'
    with pytest.raises(Exception, match='device_unavailable'):
        ns['infer'](tmp_path, ['liver'], 'gpu', {**info, 'devices': ['cpu']}, root)
    assert len(calls) == 1


def test_model_download_hook_accepts_only_preflighted_297(tmp_path, monkeypatch):
    ns = bridge_namespace()
    root, _ = model(tmp_path)
    _, api = fake_runtime(monkeypatch)
    ns['restrict_inference'](root, 'mps')
    api.download_pretrained_weights(297)
    with pytest.raises(Exception, match='model_unavailable'):
        api.download_pretrained_weights(298)
    assert api.select_device('mps') == 'mps'
    with pytest.raises(Exception, match='device_unavailable'):
        api.select_device('cpu')


@pytest.mark.parametrize('bad_label', [False, True])
def test_renal_inference_keeps_full_context_and_extracts_only_requested_classes(tmp_path, monkeypatch, bad_label):
    import numpy as np
    ns = bridge_namespace()
    _, api = fake_runtime(monkeypatch)
    ns['restrict_inference'] = lambda *args: None
    labels = np.array([[[0, 7, 2, 4 if not bad_label else 222]]], dtype=np.uint8)
    affine = np.diag([-2., 1., 3., 1.])
    calls, saved = [], {}
    def forward(image, output, **kwargs):
        calls.append((output, kwargs))
        return SimpleNamespace(dataobj=labels, affine=affine)
    api.totalsegmentator = forward
    sys.modules['totalsegmentator.map_to_binary'].class_map = {'total':{2:'liver',7:'kidney_cyst_left',4:'kidney_cyst_right'}}
    sys.modules['nibabel'] = SimpleNamespace(Nifti1Image=lambda data, grid:(data,grid),
        save=lambda image,path:saved.update({path.name:image}))
    organs = ['kidney_cyst_left','kidney_cyst_right']
    run = lambda: ns['infer'](tmp_path,organs,'cpu',dict(organs=organs,devices=['cpu']),tmp_path)
    if bad_label:
        with pytest.raises(RuntimeError, match='invalid_result'): run()
        assert not saved
    else:
        run()
        assert set(saved) == {o+'.nii.gz' for o in organs}
        for organ, value in zip(organs,(7,4)):
            data, grid = saved[organ+'.nii.gz']
            np.testing.assert_array_equal(data,labels==value)
            np.testing.assert_array_equal(grid,affine)
    assert len(calls)==1 and calls[0][0] is None
    assert calls[0][1]['ml'] and 'roi_subset' not in calls[0][1]


@pytest.mark.parametrize('message', ['CUDA out of memory', 'predictor kernel failure'])
def test_predictor_first_failure_never_retries_cpu_results(tmp_path, monkeypatch, message):
    ns = bridge_namespace()
    root, _ = model(tmp_path)
    fake_runtime(monkeypatch)
    predictor_class, tensor_class = fake_predictor_runtime(monkeypatch)
    sys.modules['torch'].Tensor = tensor_class
    attempts = []
    failure = RuntimeError(message)
    def attempt(data, slicers, do_on_device=True):
        attempts.append(do_on_device)
        if do_on_device:
            raise failure
        return tensor_class()  # The unwanted retry would otherwise succeed.
    predictor = predictor_class()
    predictor._internal_predict_sliding_window_return_logits = attempt
    ns['restrict_inference'](root, 'gpu')
    with pytest.raises(RuntimeError) as caught:
        predictor.predict_sliding_window_return_logits(tensor_class())
    assert caught.value is failure
    assert attempts == [True]
    assert not (tmp_path / 'result.json').exists()


def test_probe_rejects_unsupported_predictor_signature(tmp_path, monkeypatch):
    ns = bridge_namespace()
    root, _ = model(tmp_path)
    fake_runtime(monkeypatch)
    predictor_class, _ = fake_predictor_runtime(monkeypatch)
    predictor_class._internal_predict_sliding_window_return_logits = lambda self, data: None
    with pytest.raises(RuntimeError, match='incompatible_api'):
        ns['capabilities'](root, 4)


def test_sequential_adapter_preserves_options_device_and_failure(tmp_path, monkeypatch):
    ns = bridge_namespace()
    root, _ = model(tmp_path)
    fake_runtime(monkeypatch)
    predictor_class, _ = fake_predictor_runtime(monkeypatch)
    predictor = predictor_class(device=SimpleNamespace(type='mps'))
    ns['restrict_inference'](root, 'mps')
    inputs, outputs = [['case']], ['result']
    result = predictor.predict_from_files(inputs, outputs, save_probabilities=True,
        overwrite=False, folder_with_segs_from_prev_stage='previous',
        num_processes_preprocessing=2, num_processes_segmentation_export=1,
        use_cropped_logits_resampling=True)
    assert result == (inputs, outputs, True, False, 'previous', True, predictor.device)
    assert predictor.device.type == 'mps'
    predictor.failure = RuntimeError('synthetic sequential failure')
    with pytest.raises(RuntimeError) as caught:
        predictor.predict_from_files(inputs, outputs)
    assert caught.value is predictor.failure
    assert predictor.sequential_calls == 2  # One call per request, never retry.


@pytest.mark.parametrize('parts,part', [(2, 0), (1, 1), (True, 0), (1, False)])
def test_sequential_adapter_rejects_partitions(tmp_path, monkeypatch, parts, part):
    ns = bridge_namespace()
    root, _ = model(tmp_path)
    fake_runtime(monkeypatch)
    predictor_class, _ = fake_predictor_runtime(monkeypatch)
    ns['restrict_inference'](root, 'cpu')
    predictor = predictor_class()
    with pytest.raises(RuntimeError, match='^incompatible_api$'):
        predictor.predict_from_files('input', 'output', num_parts=parts, part_id=part)
    assert not hasattr(predictor, 'sequential_calls')


@pytest.mark.parametrize('damage', ['missing', 'signature', 'parallel_signature'])
def test_probe_rejects_incompatible_sequential_api(tmp_path, monkeypatch, damage):
    ns = bridge_namespace()
    root, _ = model(tmp_path)
    fake_runtime(monkeypatch)
    predictor_class, _ = fake_predictor_runtime(monkeypatch)
    if damage == 'missing':
        del predictor_class.predict_from_files_sequential
    elif damage == 'signature':
        predictor_class.predict_from_files_sequential = lambda self, inputs, outputs: None
    else:
        predictor_class.predict_from_files = lambda self, **kwargs: None
    with pytest.raises(RuntimeError, match='^incompatible_api$'):
        ns['capabilities'](root, 7)


def test_installed_predictor_first_error_is_not_swallowed(tmp_path):
    python = os.environ.get('LOCAL_AI_TEST_PYTHON')
    if not python:
        pytest.skip('Set LOCAL_AI_TEST_PYTHON for installed-runtime boundary validation')
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    from app.services.local_ai.process import _run_command, _worker_environment
    import threading
    # Run the installed predictor's actual public method without a model or GPU
    # kernel. Only the internal first attempt, network and device contexts are
    # synthetic; this exercises the dependency's real RuntimeError catch.
    code = '''import json, sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
namespace = {'__name__':'predictor_boundary_test'}
exec(SOURCE, namespace)
namespace['install_offline_guard']()
import torch
from nnunetv2.inference import predict_from_raw_data as prediction
torch.autocast = lambda *args, **kwargs: nullcontext()
prediction.empty_cache = lambda device: None
predictor = object.__new__(prediction.nnUNetPredictor)
predictor.device = torch.device('cuda')
predictor.network = SimpleNamespace(to=lambda device: predictor.network, eval=lambda: None)
predictor.verbose = False
predictor.perform_everything_on_device = True
predictor.configuration_manager = SimpleNamespace(patch_size=(2,3,4))
predictor._internal_get_sliding_window_slicers = lambda shape: ['synthetic-slicer']
attempts = []
failure = torch.OutOfMemoryError('CUDA out of memory: private patient token')
def attempt(data, slicers, do_on_device=True):
    attempts.append(do_on_device)
    if do_on_device:
        raise failure
    return torch.zeros((1, *data.shape[1:]))
predictor._internal_predict_sliding_window_return_logits = attempt
data = torch.zeros((1,1,2,3))
assert tuple(predictor.predict_sliding_window_return_logits(data).shape) == (1,1,2,3)
assert attempts == [True, False], attempts
attempts.clear()
namespace['restrict_inference'](Path.cwd(), 'gpu')
try:
    predictor.predict_sliding_window_return_logits(data)
    Path('result.json').write_text('incorrect success')
except torch.OutOfMemoryError as error:
    assert error is failure
assert attempts == [True], attempts
assert not Path('result.json').exists()
# Successful single-pass CPU/MPS-style accumulation preserves unpadding.
predictor.device = torch.device('cpu')
predictor.perform_everything_on_device = False
attempts.clear()
assert tuple(predictor.predict_sliding_window_return_logits(data).shape) == (1,1,2,3)
assert attempts == [False], attempts
'''.replace('SOURCE', repr(BRIDGE_SOURCE))
    result = _run_command([python, '-I', '-B', '-c', code], cancel=threading.Event(),
        on_stage=lambda stage: None, timeout=30, cwd=tmp_path, env=_worker_environment(tmp_path))
    assert not (tmp_path / 'result.json').exists(), 'Predictor GPU failure became a successful result'
    assert result.returncode == 0, result.diagnostic_tail


def test_installed_sequential_orchestration_preserves_export_and_no_retry(tmp_path):
    python = os.environ.get('LOCAL_AI_TEST_PYTHON')
    if not python:
        pytest.skip('Set LOCAL_AI_TEST_PYTHON for installed sequential orchestration')
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    from app.services.local_ai.process import _run_command, _worker_environment
    import threading
    code = '''from pathlib import Path
from types import SimpleNamespace
import traceback
namespace = {'__name__': 'sequential_test'}
exec(SOURCE, namespace)
namespace['install_offline_guard']()
import totalsegmentator.nnunet  # Install the dependency's actual runtime patches.
namespace['restrict_inference'](Path.cwd(), 'mps')
import numpy as np
import torch
from nnunetv2.inference import predict_from_raw_data as prediction
from totalsegmentator import nnunet_runtime_patches as patches
cls = prediction.nnUNetPredictor
assert cls.predict_from_files_sequential is patches.predict_from_files_sequential
def forbidden(*args, **kwargs):
    raise AssertionError('parallel preprocessing/export must not start')
prediction.multiprocessing.get_context = forbidden
predictor = object.__new__(cls)
predictor.device = torch.device('mps')
predictor.perform_everything_on_device = False
predictor.verbose = False
predictor.verbose_preprocessing = False
data = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
properties = {'spacing': [1.5, 2.0, 3.0], 'synthetic_orientation': [-1, 1, -1]}
output_path = str(Path.cwd() / 'output')
calls = []
class Preprocessor:
    def __init__(self, verbose): pass
    def run_case(self, inputs, previous, plans, configuration, dataset):
        assert inputs == ['synthetic.nii.gz'] and previous is None
        calls.append('preprocess')
        return data.copy(), None, properties
predictor.configuration_manager = SimpleNamespace(previous_stage_name=None, preprocessor_class=Preprocessor)
predictor.dataset_json = {'labels': {'background': 0, 'organ': 1}}
predictor.plans_manager = SimpleNamespace(plans={'synthetic': True}, get_label_manager=lambda dataset: None)
def manage(inputs, outputs, previous, overwrite, part_id, num_parts, save_probabilities):
    assert inputs == [['synthetic.nii.gz']] and outputs == [output_path]
    assert previous is None and overwrite is False and (part_id, num_parts) == (0, 1)
    return inputs, outputs, [None]
predictor._manage_input_and_output_lists = manage
failure = None
def predict(tensor):
    calls.append('predict')
    assert predictor.device.type == 'mps'
    assert torch.equal(tensor, torch.from_numpy(data))
    if failure is not None:
        raise failure
    return tensor + 2
predictor.predict_logits_from_preprocessed_data = predict
exports = []
def export(logits, props, configuration, plans, dataset, output, save_probabilities,
           use_cropped_logits_resampling=False):
    assert props is properties and configuration is predictor.configuration_manager
    assert plans is predictor.plans_manager and dataset is predictor.dataset_json
    assert torch.equal(logits, torch.from_numpy(data) + 2) and output == output_path
    calls.append('export')
    exports.append((save_probabilities, use_cropped_logits_resampling))
patches.export_prediction_from_logits = export
prediction.empty_cache = lambda device: None
try:
    for probabilities, cropped in [(False, True), (True, False), (False, False)]:
        predictor.predict_from_files([['synthetic.nii.gz']], [output_path],
            save_probabilities=probabilities, overwrite=False,
            num_processes_preprocessing=2, num_processes_segmentation_export=1,
            use_cropped_logits_resampling=cropped)
    assert calls == ['preprocess', 'predict', 'export'] * 3
    assert exports == [(False, True), (True, False), (False, False)]
    failure = RuntimeError('synthetic original prediction failure')
    try:
        predictor.predict_from_files([['synthetic.nii.gz']], [output_path], overwrite=False)
        raise AssertionError('failed prediction returned success')
    except RuntimeError as error:
        assert error is failure
    assert calls[-2:] == ['preprocess', 'predict'] and len(calls) == 11
    assert len(exports) == 3 and predictor.device.type == 'mps'
except BaseException:
    Path('fixture-error.txt').write_text(traceback.format_exc())
    raise
'''.replace('SOURCE', repr(BRIDGE_SOURCE))
    result = _run_command([python, '-I', '-B', '-c', code], cancel=threading.Event(),
        on_stage=lambda stage: None, timeout=30, cwd=tmp_path, env=_worker_environment(tmp_path))
    error = tmp_path / 'fixture-error.txt'
    assert result.returncode == 0, error.read_text() if error.exists() else result.diagnostic_tail


def test_probe_stale_generation_cannot_be_ready(tmp_path, monkeypatch):
    env = modules()
    from app.services.local_ai import process
    def fake_probe(config, *, root):
        (root / 'result.json').write_text(json.dumps({
            'protocol': 1, 'config_generation': 3, 'engine_version': '2.18.0',
            'devices': ['cpu'], 'organs': ['liver'], 'model_ready': True, 'reason': None,
        }))
        return process.WorkerResult(0, '')
    monkeypatch.setattr(process, '_run_probe', fake_probe)
    result = env.probe_environment(env.LocalAiConfig(Path(sys.executable), tmp_path, 4))
    assert not result.model_ready
    assert result.config_generation == 4
    assert result.reason == 'invalid_protocol'


def test_parent_import_has_no_inference_dependencies():
    modules()
    result = subprocess.run([sys.executable, '-c',
        "import sys; import app.services.local_ai.environment; import app.services.local_ai.process; "
        "assert not {'torch', 'SimpleITK', 'nibabel', 'totalsegmentator'} & set(sys.modules)"],
        capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_standalone_bridge_materializes_without_source_files(tmp_path, monkeypatch):
    modules()
    from app.services.local_ai import process
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(process, '__file__', '/missing/bundle/process.pyc')
    script = process._materialize_bridge(tmp_path)
    result = subprocess.run([sys.executable, '-I', '-B', str(script), 'invalid'],
                            capture_output=True, timeout=10)
    assert result.returncode == 1
    assert b'invalid_manifest' in result.stdout
    assert b'Traceback' not in result.stderr


def test_host_config_timeout_defaults_and_validation():
    modules()
    from app.core.config import Settings
    settings = Settings(_env_file=None)
    assert settings.local_ai_timeout_seconds == 3600
    assert settings.local_ai_probe_timeout_seconds == 30
    with pytest.raises(ValueError):
        Settings(_env_file=None, LOCAL_AI_TIMEOUT_SECONDS=0)


def test_model_label_ids_must_match_runtime_mapping(tmp_path, monkeypatch):
    ns = bridge_namespace()
    root, trainer = model(tmp_path)
    fake_runtime(monkeypatch)
    dataset = json.loads((trainer / 'dataset.json').read_text())
    dataset['labels']['liver'] = 2
    (trainer / 'dataset.json').write_text(json.dumps(dataset))
    with pytest.raises(RuntimeError, match='incompatible_api'):
        ns['capabilities'](root, 1)


@pytest.mark.parametrize('damage', ['version_path', 'device_object', 'organs_duplicate', 'extra_key', 'oversized', 'duplicate_json', 'deep_json'])
def test_probe_rejects_malformed_protocol(tmp_path, monkeypatch, damage):
    env = modules()
    from app.services.local_ai import process
    def fake_probe(config, *, root):
        info = {'protocol': 1, 'config_generation': 3, 'engine_version': '2.18.0',
                'devices': ['cpu'], 'organs': ['liver'], 'model_ready': True, 'reason': None}
        if damage == 'version_path': info['engine_version'] = '/private/patient'
        if damage == 'device_object': info['devices'] = [{}]
        if damage == 'organs_duplicate': info['organs'] = ['liver', 'liver']
        if damage == 'extra_key': info['path'] = '/private/patient'
        text = json.dumps(info)
        if damage == 'oversized': text = text + ' ' * 65536
        if damage == 'duplicate_json': text = text[:-1] + ', "protocol":1}'
        if damage == 'deep_json': text = '{"nested":' + '[' * 16000 + '0' + ']' * 16000 + '}'
        (root / 'result.json').write_text(text)
        return process.WorkerResult(0, '')
    monkeypatch.setattr(process, '_run_probe', fake_probe)
    result = env.probe_environment(env.LocalAiConfig(Path(sys.executable), tmp_path, 3))
    assert result.model_ready is False
    assert result.reason == 'invalid_protocol'
    assert '/private' not in repr(result)


def test_bridge_exchange_preserves_returned_geometry(tmp_path, monkeypatch):
    ns = bridge_namespace()
    source, returned_mask = object(), object()
    written = []
    def read(path):
        return source if path.endswith('source.nrrd') else returned_mask
    def write(image, path, *args):
        written.append((image, Path(path).name))
    monkeypatch.setitem(sys.modules, 'SimpleITK', SimpleNamespace(ReadImage=read, WriteImage=write))
    ns['exchange_input'](tmp_path)
    outputs = ns['exchange_outputs'](tmp_path, ['liver'])
    assert written == [(source, 'source.nii.gz'), (returned_mask, 'liver.nrrd')]
    assert outputs == {'liver': 'liver.nrrd'}


def test_bridge_reports_out_of_memory_without_exception_details(tmp_path):
    modules()
    from app.services.local_ai.bridge import BRIDGE_SOURCE
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('{}')
    code = """import sys
class OutOfMemoryError(RuntimeError): pass
def fail(*args, **kwargs):
    raise OutOfMemoryError('GPU out of memory /private/patient token=secret')
import pathlib
pathlib.Path.open = fail
sys.argv=['bridge.py','run',sys.argv[1]]
exec(SOURCE, {'__name__':'__main__'})
""".replace('SOURCE', repr(BRIDGE_SOURCE))
    result = subprocess.run([sys.executable, '-c', code, str(manifest)], capture_output=True, timeout=10)
    assert result.returncode == 1
    assert b'out_of_memory' in result.stdout
    assert b'/private' not in result.stdout + result.stderr
    assert b'secret' not in result.stdout + result.stderr
