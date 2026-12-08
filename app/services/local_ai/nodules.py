"""Source-bound lung nodule candidates; boxes are not organ segmentations."""
from dataclasses import asdict
import os
from pathlib import Path
from uuid import uuid4

from radforge_ai.nodule_detection import (
    NODULE_BUNDLE_VERSION,
    NODULE_NMS_THRESHOLD,
    NODULE_SCORE_THRESHOLD,
    NODULE_SLIDING_WINDOW_OVERLAP,
    build_nodule_self_test_phantom,
    check_nodule_volume_limits,
    project_ijk_boxes_to_lps,
    validate_nodule_worker_metadata,
    verify_nodule_self_test_candidates,
)
from radforge_core.errors import RadForgeValueError

from app.models.segmentation import SegmentationValidationError, SourceKey, SourceSnapshot
from app.services.segmentation.nrrd import NrrdVolume, write_nrrd
from . import nodule_worker
from .ct_pixels import inference_hu
from .process import _run_command, _worker_directory, _worker_environment, reserve_worker
from .results import LIMITS, check_job_budget, _document


def reject(code):
    raise SegmentationValidationError(code, code)


def exchange_pixels(source):
    data = source.hu_zyx
    try:
        check_nodule_volume_limits(data.shape, source.ijk_to_lps, max_voxels=LIMITS.max_voxels)
    except RadForgeValueError as exc:
        reject(exc.code)
    return inference_hu(source, invalid_code='nodule-invalid-hu')


def candidates(boxes, source):
    try:
        return project_ijk_boxes_to_lps(boxes, source.hu_zyx.shape, source.ijk_to_lps)
    except RadForgeValueError as exc:
        reject(exc.code)


def probe_runtime(*, cancel, admission, python=None, bundle=None):
    """Run a small, off-center lung phantom through the actual offline detection pipeline."""
    with reserve_worker(admission=admission) as slot:
        pixels, affine, center = build_nodule_self_test_phantom()
        source = SourceSnapshot(
            SourceKey('self-test', 'ct', None, '1'),
            'self-test',
            pixels,
            affine,
            '',
            (),
            (),
        )
        report = detect(source, cancel=cancel, admission=admission, slot=slot, python=python, bundle=bundle, timeout=180)
    try:
        verify_nodule_self_test_candidates(report['candidates'], center)
    except RadForgeValueError as exc:
        reject(exc.code)
    return {key: report[key] for key in ('model', 'bundle_version', 'torch_version', 'monai_version')} | {
        'devices': ['cpu', 'cuda'] if report['device'] == 'cuda' else ['cpu']
    }


def detect(source, *, cancel, device='auto', admission=None, slot=None, python=None, bundle=None, timeout=1800):
    if slot is None:
        with reserve_worker(admission=admission) as reserved:
            return detect(
                source,
                cancel=cancel,
                device=device,
                admission=admission,
                slot=reserved,
                python=python,
                bundle=bundle,
                timeout=timeout,
            )
    if (python is None) != (bundle is None):
        reject('nodule-runtime-unavailable')
    python = Path(os.environ.get('DICOMVISION_NODULE_PYTHON', '') if python is None else python)
    bundle = Path(os.environ.get('DICOMVISION_NODULE_BUNDLE', '') if bundle is None else bundle)
    if (
        not python.is_absolute()
        or not python.is_file()
        or not os.access(python, os.X_OK)
        or not bundle.is_absolute()
        or not bundle.is_dir()
    ):
        reject('nodule-runtime-unavailable')
    if device not in ('auto', 'cpu', 'cuda'):
        reject('device_unavailable')
    run_id = uuid4().hex
    with _worker_directory(prefix='dv-nodules-') as root:
        check_job_budget(root, additional_bytes=source.hu_zyx.nbytes + LIMITS.max_header_bytes)
        write_nrrd(root / 'source.nrrd', NrrdVolume(exchange_pixels(source), source.ijk_to_lps, {}), limits=LIMITS)
        worker = root / 'worker.py'
        worker.write_text(nodule_worker.script(), encoding='utf-8')
        env = _worker_environment(root)
        env.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1')
        reply = _run_command(
            [str(python), '-I', '-B', str(worker), str(bundle), device, run_id],
            cwd=root,
            env=env,
            cancel=cancel,
            timeout=timeout,
            on_stage=lambda _: None,
            admission=admission,
            reservation=slot,
            monitor=lambda: check_job_budget(root),
        )
        if reply.returncode:
            if reply.diagnostic_tail in ('model_unavailable', 'device_unavailable', 'out_of_memory', 'network_disabled'):
                reject(reply.diagnostic_tail)
            reject('nodule-worker-failed')
        check_job_budget(root)
        raw_doc = _document(root / 'result.json', limit=256 << 10)
        try:
            doc = validate_nodule_worker_metadata(raw_doc, run_id=run_id, requested_device=device)
        except RadForgeValueError as exc:
            reject(exc.code)
        return dict(
            run_id=run_id,
            source_key=asdict(source.key),
            source_fingerprint=source.fingerprint,
            model=nodule_worker.MODEL,
            bundle_revision=nodule_worker.REVISION,
            bundle_version=NODULE_BUNDLE_VERSION,
            config_sha256=nodule_worker.CONFIG_SHA,
            checkpoint_sha256=nodule_worker.WEIGHT_SHA,
            coordinate_system='LPS',
            units='mm',
            score_threshold=NODULE_SCORE_THRESHOLD,
            nms_threshold=NODULE_NMS_THRESHOLD,
            sliding_window_overlap=NODULE_SLIDING_WINDOW_OVERLAP,
            device=doc['device'],
            infer_patch_size_voxels=doc['infer_patch_size_voxels'],
            sliding_window=doc['sliding_window'],
            torch_version=doc['torch_version'],
            monai_version=doc['monai_version'],
            candidates=candidates(doc.get('boxes'), source),
        )
