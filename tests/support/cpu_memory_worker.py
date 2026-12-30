"""Run only in an isolated, installed TotalSegmentator interpreter. No checkpoints."""
from contextlib import contextmanager, nullcontext
import json
import os
import platform
from pathlib import Path
import runpy
import sys
import threading
from types import SimpleNamespace

assert __debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode
bridge = runpy.run_path('bridge.py', run_name='worker_test')
bridge['install_offline_guard']()
bridge['install_tensor_ipc_guard']()
for key in ('nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results'):
    os.environ[key] = str(Path.cwd())

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from tqdm import tqdm

# A disabled progress display needs no multiprocessing semaphore on Darwin.
tqdm.set_lock(threading.RLock())
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from dynamic_network_architectures.architectures.unet import PlainConvUNet

SHAPE = (16, 14, 16)
TARGETS = tuple((cin, cout, *(n if depth == 112 else n // 2 for n in SHAPE))
                for cin, cout, depth, _, _ in bridge['_CPU_TARGETS'])


def untrained():
    # Three stages exercise all six production convolutions and the final head.
    return PlainConvUNet(
        input_channels=1, n_stages=3, features_per_stage=[32, 64, 128],
        conv_op=nn.Conv3d, kernel_sizes=[3, 3, 3], strides=[(1, 1, 1), (2, 2, 2), (2, 1, 2)],
        n_conv_per_stage=2, num_classes=118, n_conv_per_stage_decoder=2, conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={'affine': True}, nonlin=nn.LeakyReLU,
    ).eval()


def target_layers(graph):
    return [m for m in graph.modules() if type(m) is nn.Conv3d and m.kernel_size == (3, 3, 3)
            and (m.in_channels, m.out_channels) in {shape[:2] for shape in TARGETS}]


def compare(reference, actual):
    assert reference.dtype == actual.dtype and reference.shape == actual.shape
    assert torch.isfinite(actual).all()
    integer = torch.int32 if reference.dtype == torch.float32 else torch.int16
    assert torch.equal(reference.view(integer), actual.view(integer))
    return actual.numel()


def check_schedule(graph):
    predictor = nnUNetPredictor(use_mirroring=False, use_gaussian=True, device=torch.device('cpu'),
                               perform_everything_on_device=False, allow_tqdm=False)
    predictor.network = graph
    predictor.label_manager = SimpleNamespace(num_segmentation_heads=118)
    patch = bridge['_CPU_PATCH']
    predictor.configuration_manager = SimpleNamespace(patch_size=patch)
    assert bridge['_cpu_patch_matches'](predictor, predictor._internal_get_sliding_window_slicers(patch))
    predictor.configuration_manager = SimpleNamespace(patch_size=SHAPE)
    slicers = predictor._internal_get_sliding_window_slicers(SHAPE)
    weights = [(id(p), p.clone()) for p in graph.parameters()]
    layers = target_layers(graph)
    assert len(layers) == 6
    geometry = {id(layer.weight): [] for layer in layers}
    history = []
    observers = [m.register_forward_hook(lambda _m, _args, y: history.append(y.clone()))
                 for m in [*layers, graph.decoder.seg_layers[-1]]]

    class Observe(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            y = func(*args, **(kwargs or {}))
            if func is nn.functional.conv3d and id(args[1]) in geometry:
                geometry[id(args[1])].append(y.shape[2])
            return y

    totals = [0] * 8
    for case in ('noise', 'edge', 'zero', 'small', 'mixed'):
        x = torch.randn((1, *SHAPE))
        if case == 'edge':
            x.zero_()
            for d in (0, 1, 2, 7, 8, 13, 14, 15):
                x[0, d, d % 14, d] = d - 2.5
        if case == 'zero':
            x.zero_()
        if case == 'small':
            x = x * .0001 + .06
        if case == 'mixed':
            x[:, ::2] *= 8192
            x[:, 1::2] *= .0001
        run = predictor._internal_predict_sliding_window_return_logits
        history.clear()
        ref = run(x, slicers, False)
        before = list(history)
        history.clear()
        with Observe(), bridge['_cpu_operators'](graph, TARGETS):
            out = run(x, slicers, False)
        for i, (a, b) in enumerate(zip([*before, ref], [*history, out], strict=True)):
            totals[i] += compare(a, b)
        assert torch.equal(ref.argmax(dim=0), out.argmax(dim=0))
        for layer, (_, _, depth, _, _) in zip(layers, TARGETS):
            seen = geometry[id(layer.weight)]
            assert seen == [2] * (depth // 2) + [4] * 3
            seen.clear()
    for hook in observers:
        hook.remove()
    for parameter, (identity, copy) in zip(graph.parameters(), weights, strict=True):
        assert identity == id(parameter)
        compare(copy, parameter)
    return totals


def check_add():
    count = 0
    for case in ('negative_zero', 'tie', 'subnormal', 'cancel', 'scores'):
        acc = torch.zeros((118, 3, 14, 16), dtype=torch.float16)
        scores = torch.randn(acc.shape)
        if case == 'negative_zero':
            scores.zero_()
            scores[1::2].neg_()
        if case == 'tie':
            acc.fill_(1)
            scores.fill_(2. ** -11)
            scores[::3] += 2. ** -21
            scores[1::3] -= 2. ** -21
        if case == 'subnormal':
            scores *= 2. ** -26
        if case == 'cancel':
            acc.normal_()
            scores = -acc.float()
        ref = acc.clone().add_(scores)
        assert bridge['_bounded_add'](acc, scores) is acc
        count += compare(ref, acc)
    return count


@contextmanager
def refused():
    try:
        yield
    except RuntimeError as exc:
        assert str(exc) == 'incompatible_api'
    else:
        raise AssertionError('Off-contract operation was accepted')


def check_boundaries(graph):
    operators = bridge['_cpu_operators']
    assert isinstance(operators(graph.train(), TARGETS), nullcontext)
    assert isinstance(operators(graph.eval(), TARGETS[:-1]), nullcontext)
    assert isinstance(operators(untrained().double(), TARGETS), nullcontext)
    assert isinstance(operators(untrained().to(memory_format=torch.channels_last_3d), TARGETS), nullcontext)
    other = untrained()
    target_layers(other)[1].stride = (2, 2, 2)
    first = target_layers(graph)[0]
    assert isinstance(operators(other, TARGETS), nullcontext)
    x = torch.randn((1, 32, *SHAPE))
    for invalid in (x[:, :, 1:], x.half(), x.expand(2, *x.shape[1:]), x.clone().fill_(float('nan')),
                    x.contiguous(memory_format=torch.channels_last_3d)):
        with refused(), operators(graph, TARGETS):
            first(invalid)
    with refused(), operators(graph, TARGETS):
        first(x)
        first(x)
    with refused(), operators(graph, TARGETS):
        graph.decoder.seg_layers[-1](x)
    with refused(), operators(graph, TARGETS):
        pass
    for case in ('no_gaussian', 'extra_gaussian', 'extra_add', 'wrong_scores', 'wrong_precision',
                 'wrong_destination', 'omitted'):
        dst = torch.zeros((118, *SHAPE), dtype=torch.float16)
        with refused(), operators(graph, TARGETS):
            scores = graph(x[:, :1])[0]
            if case != 'no_gaussian':
                scores *= torch.ones(SHAPE, dtype=torch.float16)
            if case == 'extra_gaussian':
                scores *= torch.ones(SHAPE, dtype=torch.float16)
            if case == 'wrong_destination':
                dst = dst.float()
            if case == 'wrong_scores':
                scores = scores.clone()
            if case == 'wrong_precision':
                scores = scores.half()
            if case != 'omitted':
                dst += scores
            if case == 'extra_add':
                dst += scores
        if case != 'extra_add':
            assert not dst.count_nonzero()
    # Preserve the original exception and unwind the dispatch context.
    failure = torch.OutOfMemoryError('synthetic')
    try:
        with operators(graph, TARGETS):
            raise failure
    except torch.OutOfMemoryError as exc:
        assert exc is failure
    else:
        raise AssertionError('worker swallowed failure')
    assert first(x).shape == x.shape


threads = int(sys.argv[1])
assert threads in (1, 8)
torch.set_num_threads(threads)
torch.manual_seed(90047713)
with torch.inference_mode():
    matches = bridge['_cpu_runtime_matches'](torch, platform.machine())
    assert not matches or threads == 8
    graph = untrained()
    totals = check_schedule(graph)
    added = check_add()
    check_boundaries(graph)
    Path('audit.json').write_text(json.dumps(dict(threads=torch.get_num_threads(), totals=totals, added=added,
                                             runtimeMatches=matches)))
