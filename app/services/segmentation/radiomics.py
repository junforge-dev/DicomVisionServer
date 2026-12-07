"""Fixed native-CT feature extraction on a revision-bound, cropped organ mask."""
import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import numpy as np

from app.models.segmentation import MaskProvenance, MaskRecord, SegmentationValidationError, SourceKey, SourceSnapshot
from app.services.local_ai.environment import read_document
from app.services.local_ai.process import (
    _run_command, _worker_directory, _worker_environment, reserve_worker,
)
from app.services.segmentation.nrrd import ExchangeLimits, NrrdVolume, write_nrrd
from app.services.segmentation.store import _validate_mask

PRESET = 'CT-native-25HU-v1'
FEATURES = {
    'shape': dict(VoxelVolume='mm³', MeshVolume='mm³', SurfaceArea='mm²', Sphericity='1'),
    'firstorder': {'Minimum': 'HU', '10Percentile': 'HU', 'Mean': 'HU', 'Median': 'HU',
                   '90Percentile': 'HU', 'Maximum': 'HU', 'Variance': 'HU²', 'Entropy': 'bit'},
    'glcm': dict(Contrast='bin²', JointEnergy='1'),
}
LIMITS = ExchangeLimits(16 * 1024**2, 64 << 20, 65536)

# Executed by an operator-configured isolated interpreter, also in frozen builds.
_SCRIPT = """
import json, sys
from importlib.metadata import version
from pathlib import Path
from radiomics.featureextractor import RadiomicsFeatureExtractor
run_id, selection = sys.argv[1:]
engine = RadiomicsFeatureExtractor(binWidth=25, normalize=False, resampledPixelSpacing=None,
    distances=[1], force2D=False, minimumROIDimensions=3, label=1, correctMask=False,
    symmetricalGLCM=True, weightingNorm=None, voxelArrayShift=0, additionalInfo=False)
engine.disableAllImageTypes()
engine.enableImageTypeByName('Original')
engine.disableAllFeatures()
engine.enableFeaturesByName(**json.loads(selection))
values = engine.execute('source.nrrd', 'mask.nrrd')
result = dict(run_id=run_id, versions={p: version(p) for p in ('PyRadiomics','SimpleITK','numpy')},
              values={k: float(v) for k, v in values.items() if k.startswith('original_')})
Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
"""


def _reject(code):
    raise SegmentationValidationError(code, code)


def prepare(folder, source, mask):
    _validate_mask(source, mask)
    roi = np.asarray(mask.voxels_zyx)
    shape = tuple(n + 2 for n in roi.shape)
    if min(roi.shape) < 2:  # MaskRecord always crops to its occupied extent.
        _reject('radiomics-requires-3d-mask')
    if math.prod(shape) > LIMITS.max_voxels:
        _reject('radiomics-crop-limit')
    offset = mask.offset_zyx
    crop = source.hu_zyx[tuple(slice(start, start + n) for start, n in zip(offset, roi.shape))]
    image = np.zeros(shape, dtype=np.float32)
    low, high = math.inf, -math.inf
    for k, selected in enumerate(roi):
        values = np.asarray(crop[k])[selected]
        if not values.size:
            continue
        pad = source.padding_hu_ranges[offset[0] + k] if source.padding_hu_ranges else None
        if not np.isfinite(values).all() or (pad and np.any((values >= pad[0]) & (values <= pad[1]))):
            _reject('radiomics-invalid-hu')
        low, high = min(low, float(values.min())), max(high, float(values.max()))
        image[k + 1, 1:-1, 1:-1][selected] = values
    if math.floor(high / 25) - math.floor(low / 25) >= 512:
        _reject('radiomics-bin-limit')
    affine = np.array(source.ijk_to_lps)
    affine[:3, 3] = (affine @ [*(n - 1 for n in reversed(offset)), 1])[:3]
    write_nrrd(folder / 'source.nrrd', NrrdVolume(image, affine, {}), limits=LIMITS)
    write_nrrd(folder / 'mask.nrrd', NrrdVolume(np.pad(roi.astype(np.uint8), 1), affine, {}), limits=LIMITS)
    return dict(source_key=asdict(source.key), source_fingerprint=source.fingerprint,
                mask_id=mask.id, mask_revision=mask.revision, voxel_count=int(roi.sum()),
                mask_offset_zyx=offset, mask_shape_zyx=roi.shape,
                mask_sha256=hashlib.sha256(np.packbits(roi).tobytes()).hexdigest(),
                ijk_to_lps=source.ijk_to_lps.tolist())


def _report(doc, run_id, provenance):
    values, versions = doc.get('values'), doc.get('versions')
    keys = {f'original_{group}_{name}' for group, names in FEATURES.items() for name in names}
    if (doc.get('run_id') != run_id or not isinstance(values, dict) or set(values) != keys
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values.values())
            or not isinstance(versions, dict) or set(versions) != {'PyRadiomics', 'SimpleITK', 'numpy'}
            or any(not isinstance(v, str) or not 0 < len(v) <= 128 for v in versions.values())):
        _reject('radiomics-invalid-result')
    return dict(**provenance, run_id=run_id, preset=PRESET, versions=versions,
                features=[dict(group=g, name=n, unit=u, value=values[f'original_{g}_{n}'])
                          for g, names in FEATURES.items() for n, u in names.items()])


def calculate(source, mask, *, cancel, admission=None, python=None):
    with reserve_worker(admission=admission) as slot:
        return calculate_reserved(source, mask, cancel=cancel, admission=admission, slot=slot, python=python)


def probe_runtime(*, cancel, admission, python=None):
    # Four alternating HU planes; nine of the thirteen 3D GLCM directions change bins.
    pixels = np.broadcast_to(np.array([-25, 0, -25, 0], np.float32), (3, 3, 4))
    source = SourceSnapshot(SourceKey('self-test', 'ct', None, '1'), 'self-test', pixels,
                            np.diag([.8, .7, 2.5, 1.]), '', (), ())
    mask = MaskRecord('cube', 'cube', 'Cube', '#ffffff', True, 1, source.key, source.fingerprint,
                      (0, 0, 0), np.ones(pixels.shape, bool), MaskProvenance(
                          'synthetic', 'cube', {}, 'cpu', 'self-test', False))
    report = calculate(source, mask, cancel=cancel, admission=admission, python=python)
    values = {row['name']: row['value'] for row in report['features']}
    expected = {'VoxelVolume': 50.4, 'Mean': -12.5, 'Variance': 156.25, 'Entropy': 1., 'Contrast': 9 / 13}
    if not all(math.isclose(values[name], value, rel_tol=1e-6) for name, value in expected.items()):
        _reject('radiomics-self-test-failed')
    return dict(preset=report['preset'], versions=report['versions'])


def calculate_reserved(source, mask, *, cancel, admission, slot, python=None):
    python = Path(os.environ.get('DICOMVISION_RADIOMICS_PYTHON', '')) if python is None else Path(python)
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        _reject('radiomics-runtime-unavailable')
    with _worker_directory(prefix='dv-radiomics-') as root:
        provenance = prepare(root, source, mask)
        run_id = uuid4().hex
        command = [str(python), '-I', '-c', _SCRIPT, run_id, json.dumps({g: list(n) for g, n in FEATURES.items()})]
        result = _run_command(command, cwd=root, cancel=cancel, timeout=180, on_stage=None,
                              env=_worker_environment(root), admission=admission, reservation=slot)
        if result.returncode:
            _reject('radiomics-worker-failed')
        try:
            doc = read_document(root / 'result.json')
        except (OSError, ValueError):
            _reject('radiomics-invalid-result')
        return _report(doc, run_id, provenance)
