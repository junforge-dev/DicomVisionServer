"""Fixed native-CT feature extraction on a revision-bound, cropped organ mask."""
from dataclasses import asdict
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from isotome_ai.ct_radiomics import (
    build_radiomics_self_test_phantom,
    prepare_radiomics_crop,
    validate_radiomics_worker_result,
    verify_radiomics_self_test,
)
from isotome_ai.radiomics_bridge import FEATURES, PRESET
from isotome_core.errors import IsotomeValueError

from app.models.segmentation import MaskProvenance, MaskRecord, SegmentationValidationError, SourceKey, SourceSnapshot
from app.services.local_ai.environment import read_document
from app.services.local_ai.process import (
    _run_command,
    _worker_directory,
    _worker_environment,
    reserve_worker,
)
from app.services.segmentation.nrrd import ExchangeLimits, NrrdVolume, write_nrrd
from app.services.segmentation.store import _validate_mask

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
    try:
        image, binary, affine, digest, voxel_count = prepare_radiomics_crop(
            source.hu_zyx,
            mask.voxels_zyx,
            mask.offset_zyx,
            source.ijk_to_lps,
            padding_hu_ranges=source.padding_hu_ranges,
            stored_padding_planes=source.stored_padding_planes,
            max_voxels=LIMITS.max_voxels,
        )
    except IsotomeValueError as exc:
        _reject(exc.code)
    write_nrrd(folder / 'source.nrrd', NrrdVolume(image, affine, {}), limits=LIMITS)
    write_nrrd(folder / 'mask.nrrd', NrrdVolume(binary, affine, {}), limits=LIMITS)
    return dict(
        source_key=asdict(source.key),
        source_fingerprint=source.fingerprint,
        mask_id=mask.id,
        mask_revision=mask.revision,
        voxel_count=voxel_count,
        mask_offset_zyx=mask.offset_zyx,
        mask_shape_zyx=tuple(mask.voxels_zyx.shape),
        mask_sha256=digest,
        ijk_to_lps=source.ijk_to_lps.tolist(),
    )


def _report(doc, run_id, provenance):
    try:
        versions, features = validate_radiomics_worker_result(doc, run_id=run_id)
    except IsotomeValueError as exc:
        _reject(exc.code)
    return dict(**provenance, run_id=run_id, preset=PRESET, versions=versions, features=features)


def calculate(source, mask, *, cancel, admission=None, python=None):
    with reserve_worker(admission=admission) as slot:
        return calculate_reserved(source, mask, cancel=cancel, admission=admission, slot=slot, python=python)


def probe_runtime(*, cancel, admission, python=None):
    pixels, affine = build_radiomics_self_test_phantom()
    source = SourceSnapshot(
        SourceKey('self-test', 'ct', None, '1'),
        'self-test',
        pixels,
        affine,
        '',
        (),
        (),
    )
    mask = MaskRecord(
        'cube',
        'cube',
        'Cube',
        '#ffffff',
        True,
        1,
        source.key,
        source.fingerprint,
        (0, 0, 0),
        np.ones(pixels.shape, dtype=bool),
        MaskProvenance('synthetic', 'cube', {}, 'cpu', 'self-test', False),
    )
    report = calculate(source, mask, cancel=cancel, admission=admission, python=python)
    values = {row['name']: row['value'] for row in report['features']}
    try:
        verify_radiomics_self_test(values)
    except IsotomeValueError as exc:
        _reject(exc.code)
    return dict(preset=report['preset'], versions=report['versions'])


def calculate_reserved(source, mask, *, cancel, admission, slot, python=None):
    python = Path(os.environ.get('DICOMVISION_RADIOMICS_PYTHON', '')) if python is None else Path(python)
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        _reject('radiomics-runtime-unavailable')
    with _worker_directory(prefix='dv-radiomics-') as root:
        provenance = prepare(root, source, mask)
        run_id = uuid4().hex
        command = [str(python), '-I', '-c', _SCRIPT, run_id, json.dumps({g: list(n) for g, n in FEATURES.items()})]
        result = _run_command(
            command,
            cwd=root,
            cancel=cancel,
            timeout=180,
            on_stage=None,
            env=_worker_environment(root),
            admission=admission,
            reservation=slot,
        )
        if result.returncode:
            _reject('radiomics-worker-failed')
        try:
            doc = read_document(root / 'result.json')
        except (OSError, ValueError):
            _reject('radiomics-invalid-result')
        return _report(doc, run_id, provenance)
