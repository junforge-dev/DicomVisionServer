"""Embedded external-interpreter script, also available in source-free frozen builds.

Keep inference imports inside this string: neither the server nor PyInstaller's
import scanner must load/collect torch, SimpleITK or TotalSegmentator.
"""

import sys

from .cpu_memory import CPU_WORKER_SOURCE


OFFLINE_WORKER_SOURCE = r'''
import datetime
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import re
import stat
import sys

MODEL = 'Dataset297_TotalSegmentator_total_3mm_1559subj'
TRAINER = 'nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres'
ERROR_CODES = {'invalid_manifest', 'model_unavailable', 'incompatible_api',
               'device_unavailable', 'invalid_organs', 'network_disabled',
               'runtime_unavailable', 'inference_failed', 'invalid_result', 'out_of_memory'}
_offline_guard_installed = False


def event(kind, **values):
    print('DICOMVISION_AI ' + json.dumps(dict(event=kind, **values)), flush=True)


def read_json(path, limit=65536):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('invalid_manifest')
            result[key] = value
        return result
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('invalid_manifest')
    value = json.loads(data, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError('invalid_manifest')
    return value


def install_offline_guard():
    # Expected Python HTTP clients and native socket connections are blocked in
    # this worker. This is defense in depth, not an OS network sandbox.
    import http.client
    import socket
    import urllib.request
    global _offline_guard_installed
    if _offline_guard_installed:
        return
    ipc = None
    if os.name != 'nt' and os.environ.get('DICOMVISION_AI_IPC_DIR'):
        from multiprocessing import connection
        ipc = Path(os.environ['DICOMVISION_AI_IPC_DIR'])
        try:
            info = ipc.lstat()
            if (not ipc.is_absolute() or ipc.resolve() != ipc or len(os.fsencode(ipc)) > 60
                    or not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o700):
                raise ValueError()
        except (OSError, ValueError):
            raise ValueError('invalid_manifest') from None
        identity = (info.st_dev, info.st_ino)
        original_address = connection.arbitrary_address
        if list(inspect.signature(original_address).parameters) != ['family']:
            raise RuntimeError('incompatible_api')
        def private_address(family):
            if family == 'AF_UNIX':
                return str(ipc / ('listener-' + os.urandom(12).hex()))
            return original_address(family)
        # Do not redirect util.get_temp_dir(): it also backs shared data arenas.
        connection.arbitrary_address = private_address
    def offline(*args, **kwargs):
        raise RuntimeError('network_disabled')
    def private_socket(sock, address, *, binding=False):
        if ipc is None or sock.family != socket.AF_UNIX or sock.type != socket.SOCK_STREAM:
            return False
        try:
            path = Path(os.fsdecode(address))
            info = ipc.lstat()
            if (path.parent != ipc or not re.fullmatch(r'listener-[A-Za-z0-9_-]{1,40}', path.name)
                    or not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700
                    or info.st_uid != os.getuid() or (info.st_dev, info.st_ino) != identity):
                return False
            if binding:
                return not path.exists() and not path.is_symlink()
            info = path.lstat()
            return stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid()
        except (OSError, TypeError, ValueError):
            return False
    def audit(name, args):
        if name in {'socket.connect', 'socket.bind'}:
            if not private_socket(args[0], args[1], binding=name == 'socket.bind'):
                offline()
        elif name in {'socket.getaddrinfo', 'socket.sendto'}:
            offline()
        elif name == 'socket.sendmsg':
            # multiprocessing.resource_sharer passes file descriptors on an
            # accepted private stream with no explicit destination address.
            sock, address = args
            if address is not None or not (private_socket(sock, sock.getsockname())
                    or private_socket(sock, sock.getpeername())):
                offline()
    sys.addaudithook(audit)
    socket.create_connection = offline
    urllib.request.urlopen = offline
    urllib.request.OpenerDirector.open = offline
    http.client.HTTPConnection.connect = offline
    http.client.HTTPSConnection.connect = offline
    try:
        import requests
        requests.sessions.Session.request = offline
    except ImportError:
        pass
    _offline_guard_installed = True


def install_tensor_ipc_guard():
    from multiprocessing.reduction import ForkingPickler
    current = getattr(ForkingPickler, 'reducer_override', None)
    if current is not None:
        if getattr(current, '_dicomvision_no_tensor_ipc', False):
            return
        raise RuntimeError('incompatible_api')

    def reducer_override(self, value):
        # Runs before even subsequently registered Torch reducers. Resolve types
        # lazily so spawn installs this boundary before importing its target.
        torch = sys.modules.get('torch')
        if torch is not None:
            storage = getattr(torch, 'storage', None)
            kinds = tuple(kind for kind in (getattr(torch, 'Tensor', None),
                getattr(torch, 'UntypedStorage', None), getattr(storage, 'TypedStorage', None))
                if isinstance(kind, type))
            if isinstance(value, kinds):
                raise RuntimeError('incompatible_api')
        return NotImplemented

    reducer_override._dicomvision_no_tensor_ipc = True
    ForkingPickler.reducer_override = reducer_override
'''


BRIDGE_SOURCE = OFFLINE_WORKER_SOURCE + (CPU_WORKER_SOURCE if sys.platform == 'darwin' else '') + r'''
def configure(root, weights):
    home = root / 'runtime'
    home.mkdir(mode=0o700, exist_ok=True)
    (home / 'config.json').write_text(json.dumps(dict(
        totalseg_id='dicomvision_local', send_usage_stats=False,
        prediction_counter=0, statistics_disclaimer_shown=True)), encoding='utf-8')
    os.environ.update(TOTALSEG_HOME_DIR=str(home), TOTALSEG_WEIGHTS_PATH=str(weights),
        nnUNet_results=str(weights), nnUNet_raw=str(home), nnUNet_preprocessed=str(home),
        MPLCONFIGDIR=str(home / 'matplotlib'), XDG_CACHE_HOME=str(home / 'cache'),
        TORCH_HOME=str(home / 'torch'), HF_HUB_OFFLINE='1',
        HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1',
        PYTORCH_ENABLE_MPS_FALLBACK='0')


def check_model(weights):
    try:
        folder = weights / MODEL / TRAINER
        checkpoint = folder / 'fold_0/checkpoint_final.pth'
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise ValueError()
        plans = read_json(folder / 'plans.json', 8 * 1024 * 1024)
        dataset = read_json(folder / 'dataset.json', 8 * 1024 * 1024)
        if (plans.get('dataset_name') != MODEL or plans.get('plans_name') != 'nnUNetPlans'
                or plans['configurations']['3d_fullres']['spacing'] != [3, 3, 3]
                or dataset.get('channel_names') != {'0': 'CT'}
                or dataset.get('file_ending') != '.nii.gz'
                or dataset['labels'].get('background') != 0):
            raise ValueError()
        labels = dataset['labels']
        if (len(labels) < 2 or len(labels) > 129
                or any(type(value) is not int or value < 0 for value in labels.values())
                or len(set(labels.values())) != len(labels)):
            raise ValueError()
        return labels
    except (OSError, ValueError, KeyError, TypeError):
        raise RuntimeError('model_unavailable') from None


def capabilities(weights, generation):
    labels = check_model(weights)
    import torch
    import SimpleITK
    import nibabel
    from totalsegmentator.python_api import totalsegmentator, get_task_config
    from totalsegmentator.map_to_binary import class_map
    required = {'input', 'output', 'task', 'fast', 'robust_crop', 'roi_subset',
                'device', 'nr_thr_resamp', 'nr_thr_saving'}
    if not required <= set(inspect.signature(totalsegmentator).parameters):
        raise RuntimeError('incompatible_api')
    config = get_task_config('total', fast=True, quiet=True)
    if (not isinstance(config, dict) or config.get('task_id') != 297
            or config.get('trainer') != 'nnUNetTrainer_4000epochs_NoMirroring'
            or config.get('model') != '3d_fullres' or config.get('folds') != [0]
            or config.get('resample') != 3.0):
        raise RuntimeError('incompatible_api')
    install_sequential_adapter()
    install_predictor_guard()
    organs = list(class_map['total'].values())
    if (not 1 <= len(organs) <= 128 or len(set(organs)) != len(organs)
            or any(labels.get(name) != index for index, name in class_map['total'].items())
            or any(not isinstance(organ, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', organ)
                   or organ not in labels for organ in organs)):
        raise RuntimeError('incompatible_api')
    devices = []
    if torch.cuda.is_available():
        devices.append('gpu')
    if torch.backends.mps.is_available():
        devices.append('mps')
    devices.append('cpu')
    return dict(protocol=1, config_generation=generation,
        engine_version=importlib.metadata.version('TotalSegmentator'),
        devices=devices, organs=organs, model_ready=True, reason=None)


def install_sequential_adapter():
    # TotalSegmentator normally imports this lazily and patches the predictor.
    # Finish that initialization before installing our external-only adapter.
    import totalsegmentator.nnunet
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    common = ('self', 'list_of_lists_or_source_folder',
              'output_folder_or_list_of_truncated_output_files', 'save_probabilities', 'overwrite')
    signatures = {
        'predict_from_files': common + ('num_processes_preprocessing',
            'num_processes_segmentation_export', 'folder_with_segs_from_prev_stage',
            'num_parts', 'part_id', 'use_cropped_logits_resampling'),
        'predict_from_files_sequential': common + ('folder_with_segs_from_prev_stage',
            'use_cropped_logits_resampling'),
    }
    try:
        for name, names in signatures.items():
            parameters = inspect.signature(getattr(nnUNetPredictor, name)).parameters
            if (tuple(parameters) != names or any(parameter.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
                    for parameter in parameters.values())):
                raise ValueError()
    except (AttributeError, TypeError, ValueError):
        raise RuntimeError('incompatible_api') from None
    sequential = nnUNetPredictor.predict_from_files_sequential
    installed = getattr(nnUNetPredictor.predict_from_files, '_dicomvision_sequential_target', None)
    if installed is not None:
        if installed is not sequential:
            raise RuntimeError('incompatible_api')
        return

    def predict_from_files(self, list_of_lists_or_source_folder,
                           output_folder_or_list_of_truncated_output_files,
                           save_probabilities=False, overwrite=True,
                           num_processes_preprocessing=1, num_processes_segmentation_export=1,
                           folder_with_segs_from_prev_stage=None, num_parts=1, part_id=0,
                           use_cropped_logits_resampling=False):
        if type(num_parts) is not int or num_parts != 1 or type(part_id) is not int or part_id != 0:
            raise RuntimeError('incompatible_api')
        # Worker counts deliberately have no effect in the sequential route.
        # The dependency retains all preprocessing/export/geometry algorithms.
        return sequential(self, list_of_lists_or_source_folder,
            output_folder_or_list_of_truncated_output_files, save_probabilities=save_probabilities,
            overwrite=overwrite, folder_with_segs_from_prev_stage=folder_with_segs_from_prev_stage,
            use_cropped_logits_resampling=use_cropped_logits_resampling)

    predict_from_files._dicomvision_sequential_target = sequential
    nnUNetPredictor.predict_from_files = predict_from_files


def install_predictor_guard():
    import torch
    from nnunetv2.inference import predict_from_raw_data as prediction
    predictor = prediction.nnUNetPredictor
    signatures = {
        'predict_sliding_window_return_logits': ('self', 'input_image'),
        '_internal_predict_sliding_window_return_logits': ('self', 'data', 'slicers', 'do_on_device'),
        '_internal_get_sliding_window_slicers': ('self', 'image_size'),
    }
    try:
        if not {'device', 'perform_everything_on_device'} <= set(inspect.signature(predictor.__init__).parameters):
            raise ValueError()
        for name, parameters in signatures.items():
            if tuple(inspect.signature(getattr(predictor, name)).parameters) != parameters:
                raise ValueError()
        if any(not callable(getattr(prediction, name, None)) for name in
               ('empty_cache', 'pad_nd_image', 'dummy_context')):
            raise ValueError()
    except (ValueError, TypeError, AttributeError):
        raise RuntimeError('incompatible_api') from None
    if getattr(predictor.predict_sliding_window_return_logits, '_dicomvision_no_retry', False):
        return

    @torch.inference_mode()
    def predict_sliding_window_return_logits(self, input_image):
        # Keep the supported nnUNet preparation/unpadding, but make exactly one
        # internal attempt. Its upstream RuntimeError handler retries with CPU
        # result arrays even while the model itself stays on the GPU.
        if not isinstance(input_image, torch.Tensor) or input_image.ndim != 4:
            raise RuntimeError('incompatible_api')
        self.network = self.network.to(self.device)
        self.network.eval()
        prediction.empty_cache(self.device)
        context = (torch.autocast(self.device.type, enabled=True)
                   if self.device.type == 'cuda' else prediction.dummy_context())
        with context:
            data, undo_padding = prediction.pad_nd_image(
                input_image, self.configuration_manager.patch_size, 'constant', {'value': 0}, True, None)
            slicers = self._internal_get_sliding_window_slicers(data.shape[1:])
            scope = (_cpu_scope(self, data, slicers) if sys.platform == 'darwin' and self.device.type == 'cpu'
                     else prediction.dummy_context())
            with scope:
                logits = self._internal_predict_sliding_window_return_logits(
                    data, slicers, self.perform_everything_on_device)
            prediction.empty_cache(self.device)
            return logits[(slice(None), *undo_padding[1:])]

    predict_sliding_window_return_logits._dicomvision_no_retry = True
    predictor.predict_sliding_window_return_logits = predict_sliding_window_return_logits


def restrict_inference(weights, device):
    install_sequential_adapter()
    install_predictor_guard()
    import totalsegmentator.python_api as api
    import totalsegmentator.libs as libs
    def existing_only(task_id, *args, **kwargs):
        if type(task_id) is not int or task_id != 297:
            raise RuntimeError('model_unavailable')
        check_model(weights)
    def explicit_device(requested):
        if requested != device:
            raise RuntimeError('device_unavailable')
        return 'cuda' if device == 'gpu' else device
    # The supported API ordinarily falls back to CPU and calls a download helper
    # even for installed weights. Replace both decisions in this worker only.
    api.select_device = explicit_device
    api.download_pretrained_weights = libs.download_pretrained_weights = existing_only


def infer(root, organs, requested_device, info, weights):
    if (not isinstance(organs, list) or not 1 <= len(organs) <= 128
            or any(not isinstance(organ, str) or organ not in info['organs'] for organ in organs)
            or len(set(organs)) != len(organs)):
        raise RuntimeError('invalid_organs')
    device = info['devices'][0] if requested_device == 'auto' else requested_device
    if device not in info['devices']:
        raise RuntimeError('device_unavailable')
    restrict_inference(weights, device)
    from totalsegmentator.python_api import totalsegmentator
    event('stage', stage='running')
    options = dict(task='total', fast=True, device=device, nr_thr_resamp=2, nr_thr_saving=1)
    if {'kidney_cyst_left', 'kidney_cyst_right'}.isdisjoint(organs):
        totalsegmentator(root / 'source.nii.gz', root / 'masks', robust_crop=True, roi_subset=organs, **options)
    else:
        # Cropping around a coarse cyst prediction removes kidney context and can erase the lesion.
        import nibabel as nib
        import numpy as np
        from totalsegmentator.map_to_binary import class_map
        image = totalsegmentator(root / 'source.nii.gz', None, ml=True, **options)
        labels = np.asanyarray(image.dataobj)
        table = class_map['total']
        valid = [0, *table]
        if labels.ndim != 3 or labels.dtype.kind not in 'iu' or any(not np.isin(slab, valid).all() for slab in labels):
            raise RuntimeError('invalid_result')
        output = root / 'masks'
        output.mkdir()
        for index, organ in table.items():
            if organ in organs:
                nib.save(nib.Nifti1Image(np.equal(labels,index,dtype=np.bool_).astype(np.uint8),image.affine),
                         output / (organ + '.nii.gz'))
    return device


def exchange_input(root):
    import SimpleITK as sitk
    # SITK preserves IJK physical direction/origin through LPS NRRD and RAS NIfTI.
    # No numpy ZYX affine is substituted and no display-space transform is used.
    image = sitk.ReadImage(str(root / 'source.nrrd'))
    sitk.WriteImage(image, str(root / 'source.nii.gz'))


def exchange_outputs(root, organs):
    import SimpleITK as sitk
    outputs = {}
    for organ in organs:
        image = sitk.ReadImage(str(root / 'masks' / (organ + '.nii.gz')))
        filename = organ + '.nrrd'
        sitk.WriteImage(image, str(root / filename), True)
        outputs[organ] = filename
    # Do not copy source geometry onto returned images. Task 6 validates every
    # binary mask, shape and eight LPS corners before any atomic publication.
    return outputs


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in {'probe', 'run'}:
        raise ValueError('invalid_manifest')
    mode = sys.argv[1]
    manifest = Path(sys.argv[2])
    request = read_json(manifest)
    keys = {'protocol', 'config_generation', 'weights_path', 'job_root'}
    if mode == 'run':
        keys |= {'organs', 'device'}
    if (set(request) != keys or type(request['protocol']) is not int or request['protocol'] != 1
            or type(request['config_generation']) is not int or request['config_generation'] < 0):
        raise ValueError('invalid_manifest')
    root = Path(request['job_root'])
    weights = Path(request['weights_path'])
    if not root.is_absolute() or not root.is_dir() or not weights.is_absolute():
        raise ValueError('invalid_manifest')
    configure(manifest.parent, weights)
    install_offline_guard()
    info = capabilities(weights, request['config_generation'])
    if mode == 'probe':
        result = info
    else:
        organs = request['organs']
        if (not isinstance(organs, list) or not organs or len(organs) > 128
                or any(not isinstance(organ, str) or organ not in info['organs'] for organ in organs)
                or len(set(organs)) != len(organs) or request['device'] not in {'auto', 'gpu', 'mps', 'cpu'}):
            raise ValueError('invalid_manifest')
        event('stage', stage='preparing')
        exchange_input(root)
        device = infer(root, organs, request['device'], info, weights)
        event('stage', stage='validating')
        result = dict(protocol=1, config_generation=request['config_generation'],
            engine_version=info['engine_version'], device=device, model='total-fast-297',
            completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            outputs=exchange_outputs(root, organs))
    temporary = root / 'result.json.tmp'
    temporary.write_text(json.dumps(result), encoding='utf-8')
    temporary.replace(root / 'result.json')


if __name__ in {'__main__', '__mp_main__'}:
    try:
        # spawn reexecutes this stdlib script before unpickling worker targets.
        # fork inherits the guard; neither path imports inference into FastAPI.
        install_offline_guard()
        install_tensor_ipc_guard()
        if __name__ == '__main__':
            main()
    except Exception as error:
        # Never serialize arbitrary runtime exceptions, paths, identifiers or HU.
        reason = str(error)
        if isinstance(error, MemoryError) or type(error).__name__ == 'OutOfMemoryError' or 'out of memory' in reason.lower():
            reason = 'out_of_memory'
        elif reason not in ERROR_CODES:
            reason = 'runtime_unavailable' if isinstance(error, ImportError) else 'inference_failed'
        event('error', reason=reason)
        sys.exit(1)
'''
