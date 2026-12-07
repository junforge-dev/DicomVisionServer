"""Source-bound lung nodule candidates; boxes are not organ segmentations."""
from dataclasses import asdict
from itertools import product
import math
import os
from pathlib import Path
import re
from uuid import uuid4

import numpy as np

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
    if data.ndim != 3 or min(data.shape) < 1 or data.size > LIMITS.max_voxels:
        reject('nodule-volume-limit')
    # Bound the allocation made by the pinned Spacingd transform, not only the
    # input bytes. Its finest output step is 0.703125 mm.
    extent = (np.array(data.shape[::-1])-1) * np.linalg.norm(source.ijk_to_lps[:3,:3], axis=0)
    if not np.isfinite(extent).all() or math.prod(math.ceil(x/.703125)+2 for x in extent) > LIMITS.max_voxels:
        reject('nodule-volume-limit')
    return inference_hu(source, invalid_code='nodule-invalid-hu')


def candidates(boxes, source):
    if not isinstance(boxes, list) or len(boxes) > 300:
        reject('nodule-invalid-result')
    affine, size = source.ijk_to_lps, np.array(source.hu_zyx.shape[::-1])
    result = []
    for row in boxes:
        if (not isinstance(row, list) or len(row) != 7 or any(type(x) not in (float,int)
                or abs(x) > 1e12 or not math.isfinite(x) for x in row)):
            reject('nodule-invalid-result')
        if not 0 <= row[6] <= 1 or np.any(np.less(row[3:6],row[:3])):
            reject('nodule-invalid-result')
        lo, hi = np.maximum(row[:3],-.5), np.minimum(row[3:6],size-.5)
        if np.any(hi <= lo):
            continue
        points = np.array(list(product(*zip(lo,hi)))) @ affine[:3,:3].T + affine[:3,3]
        result.append(dict(score=row[6], corners_lps_mm=points.tolist(), center_lps_mm=points.mean(axis=0).tolist(),
                           box_lps_mm=np.r_[points.min(axis=0),points.max(axis=0)].tolist()))
    return sorted(result,key=lambda item: item['score'],reverse=True)


def probe_runtime(*, cancel, admission, python=None, bundle=None):
    """Run a small, off-center lung phantom through the actual offline detection pipeline."""
    with reserve_worker(admission=admission) as slot:
        k, j, i = np.ogrid[:65, :65, :65]
        center = np.array([45, 22, 43])
        sphere = (i-center[0])**2 + (j-center[1])**2 + (k-center[2])**2 < 36
        source = SourceSnapshot(SourceKey('self-test','ct',None,'1'), 'self-test',
            np.where(sphere,np.float32(50),np.float32(-850)), np.eye(4), '', (), ())
        report = detect(source,cancel=cancel,admission=admission,slot=slot,python=python,bundle=bundle,timeout=180)
    best = next(iter(report['candidates']),None)
    if best is None or best['score'] <= .2 or np.linalg.norm(np.asarray(best['center_lps_mm'])-center) >= 2:
        reject('nodule-self-test-failed')
    return {key:report[key] for key in ('model','bundle_version','torch_version','monai_version')} | {
        'devices':['cpu','cuda'] if report['device']=='cuda' else ['cpu']}


def detect(source, *, cancel, device='auto', admission=None, slot=None, python=None, bundle=None, timeout=1800):
    if slot is None:
        with reserve_worker(admission=admission) as reserved:
            return detect(source,cancel=cancel,device=device,admission=admission,slot=reserved,
                          python=python,bundle=bundle,timeout=timeout)
    if (python is None) != (bundle is None):
        reject('nodule-runtime-unavailable')
    python = Path(os.environ.get('DICOMVISION_NODULE_PYTHON','') if python is None else python)
    bundle = Path(os.environ.get('DICOMVISION_NODULE_BUNDLE','') if bundle is None else bundle)
    if (not python.is_absolute() or not python.is_file() or not os.access(python,os.X_OK)
            or not bundle.is_absolute() or not bundle.is_dir()):
        reject('nodule-runtime-unavailable')
    if device not in ('auto','cpu','cuda'):
        reject('device_unavailable')
    run_id = uuid4().hex
    with _worker_directory(prefix='dv-nodules-') as root:
        check_job_budget(root, additional_bytes=source.hu_zyx.nbytes + LIMITS.max_header_bytes)
        write_nrrd(root/'source.nrrd', NrrdVolume(exchange_pixels(source),source.ijk_to_lps,{}), limits=LIMITS)
        worker = root/'worker.py'
        worker.write_text(nodule_worker.script(),encoding='utf-8')
        env = _worker_environment(root)
        env.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1')
        reply = _run_command([str(python),'-I','-B',str(worker),str(bundle),device,run_id],
            cwd=root,env=env,cancel=cancel,timeout=timeout,on_stage=lambda _: None,admission=admission,reservation=slot,
            monitor=lambda: check_job_budget(root))
        if reply.returncode:
            if reply.diagnostic_tail in ('model_unavailable','device_unavailable','out_of_memory','network_disabled'):
                reject(reply.diagnostic_tail)
            reject('nodule-worker-failed')
        check_job_budget(root)
        doc = _document(root/'result.json', limit=256 << 10)
        patch = doc.get('infer_patch_size_voxels') if isinstance(doc,dict) else None
        if (not isinstance(patch,list) or len(patch)!=3 or any(type(n) is not int or n<=0 or n>limit or n%step
                for n,limit,step in zip(patch,(192,192,96),(16,16,8)))
                or doc.get('run_id') != run_id or doc.get('device') not in ('cpu','cuda')
                or device != 'auto' and doc['device'] != device or type(doc.get('sliding_window')) is not bool
                or any(not isinstance(doc.get(k),str) or not re.fullmatch(r'[0-9][0-9a-zA-Z._+\-]{0,63}',doc[k])
                       for k in ('torch_version','monai_version'))):
            reject('nodule-invalid-result')
        return dict(run_id=run_id,source_key=asdict(source.key),source_fingerprint=source.fingerprint,
                    model=nodule_worker.MODEL,bundle_revision=nodule_worker.REVISION,bundle_version='0.6.10',
                    config_sha256=nodule_worker.CONFIG_SHA,checkpoint_sha256=nodule_worker.WEIGHT_SHA,
                    coordinate_system='LPS',units='mm',score_threshold=.02,nms_threshold=.22,sliding_window_overlap=.25,
                    device=doc['device'],infer_patch_size_voxels=patch,sliding_window=doc['sliding_window'],
                    torch_version=doc['torch_version'],monai_version=doc['monai_version'],
                    candidates=candidates(doc.get('boxes'),source))
