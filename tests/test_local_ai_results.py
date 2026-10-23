import json
from pathlib import Path

import numpy as np
import pytest

from app.models.segmentation import SourceKey, SourceSnapshot, SegmentationValidationError
from app.services.segmentation.nrrd import ExchangeLimits, NrrdVolume, write_nrrd


LIMITS = ExchangeLimits(256_000_000, 4 * 1024**3, 1024**2)


def source():
    return SourceSnapshot(SourceKey('jobs', 'series', None, 'revision'), 'fingerprint',
                          np.zeros((3, 4, 5), np.float32), np.eye(4), '1.2.3', (), ())


def outputs(root, snapshot, organs=('liver', 'spleen')):
    root.mkdir(exist_ok=True)
    manifest = dict(protocol=1, config_generation=7, engine_version='2.18.0', device='cpu',
                    model='total-fast-297', completed_at='2026-10-13T12:00:00+00:00',
                    outputs={organ: organ + '.nrrd' for organ in organs})
    for organ in organs:
        array = np.zeros(snapshot.hu_zyx.shape, np.uint8)
        array[1, 1:3, 2:4] = 1
        write_nrrd(root / (organ + '.nrrd'), NrrdVolume(array, snapshot.ijk_to_lps, {}), limits=LIMITS)
    (root / 'result.json').write_text(json.dumps(manifest))
    return manifest


def validate(root, snapshot, **kwargs):
    from app.services.local_ai.results import validate_results
    return validate_results(root, snapshot, organs=('liver', 'spleen'), config_generation=7,
                            device='cpu', engine_version='2.18.0', **kwargs)


def test_complete_batch_is_cropped_only_after_validation(tmp_path):
    snapshot = source()
    outputs(tmp_path, snapshot)
    batch = validate(tmp_path, snapshot)
    assert len(batch.masks) == 2
    assert batch.empty_organs == ()
    for mask in batch.masks:
        assert mask.offset_zyx == (1, 1, 2)
        assert mask.voxels_zyx.shape == (1, 2, 2)
        assert mask.source_key == snapshot.key
        assert mask.provenance.device == 'cpu'
        assert mask.provenance.manually_edited is False


def test_default_organ_colors_are_distinct_and_stable_across_selection_order(tmp_path):
    from app.services.local_ai.results import validate_results
    snapshot = source()
    organs = ('liver', 'spleen', 'kidney_left', 'kidney_right', 'brain', 'aorta',
              'lung_upper_lobe_left', 'lung_upper_lobe_right')
    colors = []
    for index, selected in enumerate((organs, tuple(reversed(organs)))):
        root = tmp_path / str(index)
        outputs(root, snapshot, selected)
        batch = validate_results(root, snapshot, organs=selected, config_generation=7,
                                 device='cpu', engine_version='2.18.0')
        colors.append({mask.organ_code: mask.color for mask in batch.masks})
    assert len(set(colors[0].values())) == len(organs)
    assert colors[0] == colors[1]


def test_default_colors_do_not_collide_in_total_fast_catalog():
    from app.services.local_ai.results import _organ_color
    # TotalSegmentator 2.18 total-fast catalog, independent of an installed engine.
    organs = '''spleen kidney_right kidney_left gallbladder liver stomach pancreas
        adrenal_gland_right adrenal_gland_left lung_upper_lobe_left lung_lower_lobe_left
        lung_upper_lobe_right lung_middle_lobe_right lung_lower_lobe_right esophagus
        trachea thyroid_gland small_bowel duodenum colon urinary_bladder prostate
        kidney_cyst_left kidney_cyst_right sacrum vertebrae_S1 heart aorta pulmonary_vein
        brachiocephalic_trunk subclavian_artery_right subclavian_artery_left
        common_carotid_artery_right common_carotid_artery_left brachiocephalic_vein_left
        brachiocephalic_vein_right atrial_appendage_left superior_vena_cava inferior_vena_cava
        portal_vein_and_splenic_vein iliac_artery_left iliac_artery_right iliac_vena_left
        iliac_vena_right spinal_cord brain skull sternum costal_cartilages'''.split()
    organs += [f'{bone}_{side}' for bone in ('humerus', 'scapula', 'clavicula', 'femur', 'hip',
        'gluteus_maximus', 'gluteus_medius', 'gluteus_minimus', 'autochthon', 'iliopsoas')
        for side in ('left', 'right')]
    organs += [f'vertebrae_{section}{i}' for section, count in (('L', 5), ('T', 12), ('C', 7))
               for i in range(1, count + 1)]
    organs += [f'rib_{side}_{i}' for side in ('left', 'right') for i in range(1, 13)]
    assert len(set(organs)) == 117
    assert len({_organ_color(organ) for organ in organs}) == len(organs)


@pytest.mark.parametrize('bad', ['partial', 'missing', 'extra', 'traversal', 'symlink', 'hardlink',
                                'nonbinary', 'float', 'shape', 'affine', 'generation', 'device',
                                'version', 'model', 'timestamp', 'duplicate', 'truncated'])
def test_invalid_full_batch_never_constructs_masks(tmp_path, monkeypatch, bad):
    from app.services.local_ai import results
    snapshot = source()
    manifest = outputs(tmp_path, snapshot)
    path = tmp_path / 'spleen.nrrd'
    if bad == 'partial':
        manifest['outputs'].pop('spleen')
    elif bad == 'missing':
        path.unlink()
    elif bad == 'extra':
        (tmp_path / 'kidney.nrrd').write_bytes(path.read_bytes())
    elif bad == 'traversal':
        manifest['outputs']['spleen'] = '../spleen.nrrd'
    elif bad in ('symlink', 'hardlink'):
        path.unlink()
        if bad == 'symlink':
            path.symlink_to(tmp_path / 'liver.nrrd')
        else:
            path.hardlink_to(tmp_path / 'liver.nrrd')
    elif bad in ('nonbinary', 'float', 'shape', 'affine'):
        array = np.ones((3, 4, 5), np.float32 if bad == 'float' else np.uint8)
        affine = np.eye(4)
        if bad == 'nonbinary':
            array[0, 0, 0] = 2
        if bad == 'shape':
            array = array[:2]
        if bad == 'affine':
            affine[0, 3] = .002
        write_nrrd(path, NrrdVolume(array, affine, {}), limits=LIMITS)
    elif bad == 'generation':
        manifest['config_generation'] = 8
    elif bad == 'device':
        manifest['device'] = 'mps'
    elif bad == 'version':
        manifest['engine_version'] = '2.19.0'
    elif bad == 'model':
        manifest['model'] = 'other'
    elif bad == 'timestamp':
        manifest['completed_at'] = 'not-a-date'
    elif bad == 'truncated':
        path.write_bytes(path.read_bytes()[:-1])
    (tmp_path / 'result.json').write_text(json.dumps(manifest))
    if bad == 'duplicate':
        (tmp_path / 'result.json').write_text('{"protocol":1,"protocol":1}')
    constructed = []
    monkeypatch.setattr(results, 'MaskRecord', lambda *a, **k: constructed.append(a))
    with pytest.raises(SegmentationValidationError):
        validate(tmp_path, snapshot)
    assert not constructed


@pytest.mark.parametrize('empty', [('spleen',), ('liver', 'spleen')])
def test_partly_empty_report_and_all_empty_failure(tmp_path, empty):
    snapshot = source()
    outputs(tmp_path, snapshot)
    for organ in empty:
        write_nrrd(tmp_path / (organ + '.nrrd'),
                   NrrdVolume(np.zeros((3, 4, 5), np.uint8), np.eye(4), {}), limits=LIMITS)
    if len(empty) == 2:
        with pytest.raises(SegmentationValidationError, match='empty'):
            validate(tmp_path, snapshot)
    else:
        batch = validate(tmp_path, snapshot)
        assert batch.empty_organs == ('spleen',)
        assert [mask.organ_code for mask in batch.masks] == ['liver']


def test_aggregate_budgets_precede_mask_construction(tmp_path, monkeypatch):
    from app.services.local_ai import results
    snapshot = source()
    outputs(tmp_path, snapshot)
    constructed = []
    monkeypatch.setattr(results, 'MaskRecord', lambda *a, **k: constructed.append(a))
    for limits in ({'max_decoded_bytes': 119}, {'max_mask_bytes': 7}, {'max_temp_bytes': 100}):
        with pytest.raises(SegmentationValidationError):
            validate(tmp_path, snapshot, **limits)
    assert not constructed


def test_job_budget_counts_nested_staging_and_rejects_unsafe_entries(tmp_path):
    from app.services.local_ai.results import check_job_budget
    nested = tmp_path / 'runtime' / 'cache'
    nested.mkdir(parents=True)
    (nested / 'data').write_bytes(b'x' * 101)
    with pytest.raises(SegmentationValidationError):
        check_job_budget(tmp_path, max_bytes=100)
    (nested / 'data').unlink()
    (nested / 'data').symlink_to(tmp_path.parent)
    with pytest.raises(SegmentationValidationError):
        check_job_budget(tmp_path)


@pytest.mark.parametrize('moment', ['lstat', 'scandir'])
def test_budget_vanished_descendant_directory(tmp_path, monkeypatch, moment):
    from pathlib import Path
    from app.services.local_ai import results
    nested = tmp_path / 'joblib_memmapping_folder_1'
    nested.mkdir()
    (tmp_path / 'retained').write_bytes(b'123')
    original = Path.lstat if moment == 'lstat' else results.os.scandir

    def remove_before_read(path, *args, **kwargs):
        if Path(path) == nested:
            nested.rmdir()
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path if moment == 'lstat' else results.os, moment, remove_before_read)
    assert results.check_job_budget(tmp_path) == 3


@pytest.mark.parametrize('moment', ['lstat', 'scandir'])
@pytest.mark.parametrize('root_change', ['missing', 'replaced', 'symlink'])
def test_budget_fix2_root_loss_after_descendant_discovery(tmp_path, monkeypatch, moment, root_change):
    from pathlib import Path
    from app.services.local_ai import results
    root = tmp_path / 'job'
    root.mkdir()
    nested = root / 'runtime'
    nested.mkdir()
    original = Path.lstat if moment == 'lstat' else results.os.scandir
    changed = False
    def lose_root(path, *args, **kwargs):
        nonlocal changed
        if Path(path) == nested and not changed:
            changed = True
            root.rename(tmp_path / 'retired-job')
            if root_change == 'replaced':
                root.mkdir()
            elif root_change == 'symlink':
                root.symlink_to(tmp_path / 'absent-job', target_is_directory=True)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path if moment == 'lstat' else results.os, moment, lose_root)
    with pytest.raises((FileNotFoundError, SegmentationValidationError)):
        results.check_job_budget(root)
    assert changed


def test_budget_fix2_dangling_symlink_after_lstat_is_not_absence(tmp_path, monkeypatch):
    from pathlib import Path
    from app.services.local_ai import results
    nested = tmp_path / 'runtime'
    nested.mkdir()
    original = results.os.scandir
    def replace_before_scan(path):
        if Path(path) == nested:
            nested.rmdir()
            nested.symlink_to(tmp_path / 'absent-cache', target_is_directory=True)
        return original(path)
    monkeypatch.setattr(results.os, 'scandir', replace_before_scan)
    with pytest.raises(SegmentationValidationError) as error:
        results.check_job_budget(tmp_path)
    assert error.value.code == 'unsafe-job-file'


@pytest.mark.parametrize('denied_path', ['root', 'descendant'])
def test_budget_fix2_permission_failure_during_enoent_recheck(tmp_path, monkeypatch, denied_path):
    from pathlib import Path
    from app.services.local_ai import results
    nested = tmp_path / 'runtime'
    nested.mkdir()
    scan, lstat = results.os.scandir, Path.lstat
    removed = False
    def remove_before_scan(path):
        nonlocal removed
        if Path(path) == nested:
            nested.rmdir()
            removed = True
        return scan(path)
    def denied_recheck(path, *args, **kwargs):
        if removed and path == (tmp_path if denied_path == 'root' else nested):
            raise PermissionError('denied during recheck')
        return lstat(path, *args, **kwargs)
    monkeypatch.setattr(results.os, 'scandir', remove_before_scan)
    monkeypatch.setattr(Path, 'lstat', denied_recheck)
    with pytest.raises(PermissionError):
        results.check_job_budget(tmp_path)


@pytest.mark.parametrize('moment', ['lstat', 'scandir'])
@pytest.mark.parametrize('failure', [FileNotFoundError, PermissionError])
def test_budget_root_errors_are_not_ignored(tmp_path, monkeypatch, moment, failure):
    from pathlib import Path
    from app.services.local_ai import results
    def fail(*args, **kwargs):
        raise failure('root failure')
    monkeypatch.setattr(Path if moment == 'lstat' else results.os, moment, fail)
    with pytest.raises(failure):
        results.check_job_budget(tmp_path)


def test_budget_descendant_permission_error_is_not_ignored(tmp_path, monkeypatch):
    from pathlib import Path
    from app.services.local_ai import results
    nested = tmp_path / 'runtime'
    nested.mkdir()
    original = results.os.scandir
    def denied(path):
        if Path(path) == nested:
            raise PermissionError('denied')
        return original(path)
    monkeypatch.setattr(results.os, 'scandir', denied)
    with pytest.raises(PermissionError):
        results.check_job_budget(tmp_path)


def test_budget_discovered_directory_replaced_with_symlink_is_rejected(tmp_path, monkeypatch):
    from pathlib import Path
    from app.services.local_ai import results
    nested = tmp_path / 'runtime'
    nested.mkdir()
    original = Path.lstat
    def replaced(path, *args, **kwargs):
        if path == nested:
            nested.rmdir()
            nested.symlink_to(tmp_path.parent, target_is_directory=True)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'lstat', replaced)
    with pytest.raises(SegmentationValidationError) as error:
        results.check_job_budget(tmp_path)
    assert error.value.code == 'unsafe-job-file'


def test_budget_file_count_still_rejects_vanished_entries(tmp_path, monkeypatch):
    from app.services.local_ai import results
    class Vanished:
        def stat(self, **kwargs):
            raise FileNotFoundError()
    class Scan:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def __iter__(self):
            return iter([Vanished()] * 100_001)
    monkeypatch.setattr(results.os, 'scandir', lambda path: Scan())
    with pytest.raises(SegmentationValidationError) as error:
        results.check_job_budget(tmp_path)
    assert error.value.code == 'job-file-limit'
