"""Supplement to the external TotalSegmentator worker for one managed CPU build.

Keep all tensor code in the standalone script. The host and frozen application
must not import the worker's dependencies or locate third-party source files.
"""

CPU_WORKER_SOURCE = r'''
from contextlib import nullcontext

# Independently pin the tested generation profile and model. An installer
# update must leave the new release on its own native path until revalidated.
_CPU_PROFILE = '38093e31229c790974a2d28718948ca5407331b91ae1c2c1d32944e7833acd2e'
_CPU_DIGESTS = {
    'fold_0/checkpoint_final.pth': '1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac',
    'plans.json': 'd1cb3c15f53dc36fdb618e0f9082573d1f50b74a9b5fa73094ac8680845839f1',
    'dataset.json': 'e804e08ad8912e3a6f541741c8c78799d75acbd3f4f3f18ff5f211bbd3da961a',
}
_CPU_PATCH = (112, 112, 128)
# Inference order, (input channels, output channels, depth, height, width).
_CPU_TARGETS = (
    (32, 32, 112, 112, 128),
    (64, 64, 56, 56, 64),
    (128, 64, 56, 56, 64),
    (64, 64, 56, 56, 64),
    (64, 32, 112, 112, 128),
    (32, 32, 112, 112, 128),
)


def _cpu_install_matches(executable, weights):
    import hashlib
    root = weights.parent
    if (not weights.is_absolute() or weights.name != 'models'
            or root.parent.name != 'totalseg' or not re.fullmatch('[0-9a-f]{32}', root.name)
            or executable != root / 'venv/bin/python'):
        return False
    try:
        folder = weights / MODEL / TRAINER
        active = root.parent / 'current.json'
        if not executable.is_file():
            return False
        if any(p.is_symlink() for p in (active, root, root / 'venv', executable.parent,
                                        weights, folder.parent, folder, folder / 'fold_0')):
            return False
        record = read_json(active, 4096)
        if (record.get('generation') != root.name or record.get('target') != 'darwin-arm64'
                or record.get('profile') != _CPU_PROFILE):
            return False
        for name, expected in _CPU_DIGESTS.items():
            path = folder / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > (192 << 20):
                return False
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                    return False
        return True
    except (OSError, ValueError):
        return False


def _cpu_runtime_matches(torch, machine):
    return (machine == 'arm64' and sys.version_info[:3] == (3, 12, 13)
            and str(torch.__version__) == '2.14.1'
            and torch.version.git_version == '5c4886908584029761b579af026dcfb627c84070'
            and not torch.backends.mkldnn.is_available()
            and 'BLAS_INFO=accelerate' in torch.__config__.show()
            and torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled('cpu') and torch.get_num_threads() == 8
            and importlib.metadata.version('TotalSegmentator') == '2.18.0'
            and importlib.metadata.version('nnunetv2') == '2.8.1'
            and importlib.metadata.version('dynamic-network-architectures') == '0.4.4')


def _cpu_patch_matches(predictor, slicers):
    net = predictor.network
    return (predictor.device.type == 'cpu' and not predictor.perform_everything_on_device
            and predictor.use_gaussian and not predictor.use_mirroring
            and tuple(predictor.configuration_manager.patch_size) == _CPU_PATCH
            and predictor.label_manager.num_segmentation_heads == 118
            and len(slicers) == 1 and tuple(slicers[0]) == (slice(None), *(slice(0, n) for n in _CPU_PATCH))
            and type(net).__name__ == 'PlainConvUNet' and not net.training
            and type(net).__module__ == 'dynamic_network_architectures.architectures.unet')


def _cpu_scope(predictor, data, slicers):
    # Selection precedes any operator. Unknown combinations keep their native
    # execution. Once selected, failures propagate without retrying inference.
    if (not sys.flags.isolated or not sys.flags.dont_write_bytecode
            or predictor.device.type != 'cpu' or sys.platform != 'darwin'):
        return nullcontext()
    import platform
    import torch
    try:
        if (Path(sys.executable).parent.parent != Path(sys.prefix)
                or not _cpu_runtime_matches(torch, platform.machine())
                or type(data) is not torch.Tensor or data.dtype != torch.float32
                or data.device.type != 'cpu' or tuple(data.shape) != (1, *_CPU_PATCH)
                or not _cpu_patch_matches(predictor, slicers)
                or not _cpu_install_matches(Path(sys.executable), Path(os.environ['TOTALSEG_WEIGHTS_PATH']))):
            return nullcontext()
        return _cpu_operators(predictor.network, _CPU_TARGETS)
    except (ImportError, KeyError, IndexError, AttributeError, TypeError):
        return nullcontext()


def _require_cpu(condition):
    if not condition:
        raise RuntimeError('incompatible_api')


def _bounded_conv3d(x, weight, bias):
    import torch
    from torch.nn import functional as F
    depth, height, width = x.shape[-3:]
    dst = x.new_empty((1, weight.shape[0], depth, height, width))
    # CPU slow_conv3d_forward expands every output plane. Keep the
    # complete channel reduction and one real neighbor on either side of a
    # pair of planes. Only the two physical boundaries receive zero padding.
    for i in range(0, depth, 2):
        slab = x[:, :, max(0, i-1):i+3]
        if i == 0 or i + 2 == depth:
            slab = F.pad(slab, (0, 0, 0, 0, int(i == 0), int(i + 2 == depth)))
        out = F.conv3d(slab, weight, bias, padding=(0, 1, 1))
        _require_cpu(out.shape == dst[:, :, i:i+2].shape and bool(torch.isfinite(out).all()))
        dst[:, :, i:i+2].copy_(out)
        del out, slab

    # Compare both edges and the central seam using native zero padding,
    # independent of slab assembly. The next normalization sees all planes.
    for i in (0, depth // 2 - 2, depth - 4):
        ref = F.conv3d(x[:, :, i:i+4].contiguous(), weight, bias, padding=1)
        lo, hi = (0 if i == 0 else 1), (4 if i+4 == depth else 3)
        _require_cpu(torch.equal(ref[:, :, lo:hi].view(torch.int32),
                                 dst[:, :, i+lo:i+hi].view(torch.int32)))
        del ref
    return dst


def _bounded_add(acc, scores):
    import torch
    # FP16 += FP32 uses two FP32 temporaries. Channels are independent and
    # contiguous. Keep the original add_ (including the sign of rounded zero).
    for i in range(0, 118, 8):
        check = [n for n in (0, 7, 8, 58, 59, 111, 112, 117) if i <= n < i+8]
        refs = [acc[n:n+1].clone().add_(scores[n:n+1]) for n in check]
        acc[i:i+8].add_(scores[i:i+8])
        for n, ref in zip(check, refs):
            _require_cpu(torch.equal(ref.view(torch.int16), acc[n:n+1].view(torch.int16)))
    return acc


def _cpu_operators(net, targets):
    from collections import Counter
    import torch
    from torch.overrides import TorchFunctionMode

    def tensor(t, shape, dtype):
        return (type(t) is torch.Tensor and tuple(t.shape) == shape and t.device.type == 'cpu'
                and t.dtype == dtype and t.layout == torch.strided and t.is_contiguous())

    def supported(layer, kernel, padding):
        return (type(layer) is torch.nn.Conv3d and not layer.training
                and layer.kernel_size == (kernel,) * 3 and layer.padding == (padding,) * 3
                and layer.stride == layer.dilation == (1, 1, 1)
                and layer.groups == 1 and layer.padding_mode == 'zeros'
                and layer.bias is not None
                and tuple(layer.weight.shape) == (layer.out_channels, layer.in_channels, kernel, kernel, kernel)
                and tuple(layer.bias.shape) == (layer.out_channels,)
                and all(t.device.type == 'cpu' and t.dtype == torch.float32
                        and t.layout == torch.strided and t.is_contiguous() for t in (layer.weight, layer.bias)))

    head = net.decoder.seg_layers[-1]
    if not supported(head, 1, 0) or (head.in_channels, head.out_channels) != (32, 118):
        return nullcontext()
    lookup = {shape[:2]: shape for shape in targets}
    layers = {}
    for layer in net.modules():
        if type(layer) is torch.nn.Conv3d and layer.kernel_size == (3, 3, 3):
            shape = lookup.get((layer.in_channels, layer.out_channels))
            if shape:
                if not supported(layer, 3, 1) or id(layer.weight) in layers:
                    return nullcontext()
                layers[id(layer.weight)] = (layer, shape)
    if Counter(shape for _, shape in layers.values()) != Counter(targets):
        return nullcontext()

    remaining = set(layers)
    patch = targets[0][2:]
    dims = (118, *patch)
    signature = ((1, 1, 1), (1, 1, 1), (1, 1, 1), 1)
    native = torch.nn.functional.conv3d

    class Operators(TorchFunctionMode):
        # This thread-local context automatically steps aside for the calls
        # it delegates. No module, tensor parameter or library code changes.
        phase = 'convolutions'
        scores = None

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            if func is native:
                w = args[1] if len(args) > 1 else kw.get('weight')
                if id(w) in layers:
                    _require_cpu(id(w) in remaining)
                    index = len(targets) - len(remaining)
                    remaining.remove(id(w))
                    layer, shape = layers[id(w)]
                    _require_cpu(self.phase == 'convolutions' and shape == targets[index]
                                 and not kw and len(args) == 7 and args[3:] == signature
                                 and w is layer.weight and args[2] is layer.bias
                                 and tensor(args[0], (1, shape[0], *shape[2:]), torch.float32))
                    return _bounded_conv3d(*args[:3])
                if w is head.weight:
                    _require_cpu(self.phase == 'convolutions' and not remaining
                                 and not kw and len(args) == 7 and args[2] is head.bias
                                 and args[3:] == ((1, 1, 1), (0, 0, 0), (1, 1, 1), 1)
                                 and tensor(args[0], (1, 32, *patch), torch.float32))
                    result = func(*args)
                    _require_cpu(tensor(result, (1, *dims), torch.float32))
                    self.scores = result.data_ptr()
                    self.phase = 'scores'
                    return result
            if (func is torch.Tensor.mul_ and args and type(args[0]) is torch.Tensor
                    and (self.phase == 'scores' or tuple(args[0].shape) == dims)):
                _require_cpu(self.phase == 'scores' and not kw and len(args) == 2
                             and tensor(args[0], dims, torch.float32) and args[0].data_ptr() == self.scores
                             and tensor(args[1], patch, torch.float16))
                result = func(*args)
                _require_cpu(result is args[0])
                self.phase = 'weighted'
                return result
            if (func is torch.Tensor.add_ and args and type(args[0]) is torch.Tensor
                    and tuple(args[0].shape) == dims):
                _require_cpu(self.phase == 'weighted' and not kw and len(args) == 2
                             and tensor(args[0], dims, torch.float16) and not args[0].storage_offset()
                             and tensor(args[1], dims, torch.float32) and args[1].data_ptr() == self.scores
                             and args[0].data_ptr() != self.scores)
                self.phase = 'added'
                return _bounded_add(*args)
            return func(*args, **kw)

        def __exit__(self, exc_type, exc, tb):
            result = super().__exit__(exc_type, exc, tb)
            if exc_type is None:
                _require_cpu(self.phase == 'added')
            return result

    return Operators()
'''
