import gzip
import hashlib
from pathlib import Path
import re
import struct

import numpy as np
import pydicom
import pytest

from tests.support.dicom_phantoms import write_ct_series


@pytest.fixture
def inputs(tmp_path):
    sitk = pytest.importorskip('SimpleITK')
    data = np.arange(60, dtype='float64').reshape(3, 4, 5) * .5 - 10
    directory = tmp_path / 'DICOM'
    phantom = write_ct_series(directory, data, rescale_slope=.5, rescale_intercept=-10)
    for path in phantom.paths:
        ds = pydicom.dcmread(path)
        ds.ImageType = ['DERIVED', 'SECONDARY', 'AXIAL']
        ds.RescaleType = 'HU'
        ds.save_as(path, enforce_file_format=True)
    image = sitk.GetImageFromArray(data)
    image.SetSpacing((.5, 1., 2.5))
    return directory, image, tmp_path / 'original.nii.gz'


@pytest.mark.parametrize('reorient', [False, True])
def test_cli_prints_only_verified_digest(inputs, reorient, capsys):
    import SimpleITK as sitk
    from app.cli.verify_derived_ct import main
    directory, image, path = inputs
    if reorient:
        image = sitk.Flip(sitk.PermuteAxes(image, [1, 2, 0]), [True, False, True])
    sitk.WriteImage(image, str(path))
    assert main(['--dicom', str(directory), '--reference', str(path)]) == 0
    assert re.fullmatch('[0-9a-f]{64}\n', capsys.readouterr().out)


@pytest.mark.parametrize('bad', ['tiny-change', 'nan', 'inf', 'origin', 'spacing', 'multiple-series',
                                 'unrepresented', 'hidden-instance', 'truncated', 'trailing', 'oversize',
                                 'dicom-calibration-rounding', 'no-spatial-transform'])
def test_cli_never_prints_digest_for_mismatch(inputs, bad, capsys):
    import SimpleITK as sitk
    from app.cli.verify_derived_ct import main
    directory, image, path = inputs
    if bad == 'tiny-change': image[2, 2, 1] = np.nextafter(image[2, 2, 1], np.inf)
    if bad in ('nan', 'inf'): image[2, 2, 1] = float(bad)
    if bad == 'origin': image.SetOrigin((.0008, .0008, 0))
    if bad == 'spacing': image.SetSpacing((.5004, 1., 2.5))
    if bad == 'multiple-series': write_ct_series(directory / 'extra', np.zeros((3, 2, 2)))
    if bad == 'unrepresented': (directory / 'broken.dcm').write_bytes(b'bad')
    if bad == 'hidden-instance': (directory / '.ignored.dcm').write_bytes(next(directory.glob('*.dcm')).read_bytes())
    if bad == 'dicom-calibration-rounding':
        # The float32 snapshot looks unchanged, but the true decimal HU changed.
        file = sorted(directory.glob('*.dcm'))[0]
        ds = pydicom.dcmread(file)
        ds.RescaleIntercept = '-10.000000000001'
        ds.save_as(file, enforce_file_format=True)
    sitk.WriteImage(image, str(path))
    if bad == 'truncated': path.write_bytes(path.read_bytes()[:-10])
    if bad == 'trailing': path.write_bytes(path.read_bytes() + gzip.compress(b'junk'))
    if bad in ('oversize', 'no-spatial-transform'):
        raw = bytearray(gzip.decompress(path.read_bytes()))
        if bad == 'oversize': struct.pack_into('<3h', raw, 42, 32767, 32767, 32767)
        else: struct.pack_into('<2h', raw, 252, 0, 0)
        path.write_bytes(gzip.compress(raw))
    assert main(['--dicom', str(directory), '--reference', str(path)]) != 0
    assert capsys.readouterr().out == ''


def test_nonlocal_paths_refused_before_open():
    from app.cli.verify_derived_ct import _local
    for path in ('https://example.invalid/image.nii', '//host/share/ct', r'\\host\share\ct'):
        with pytest.raises(ValueError, match='local'):
            _local(path)


def test_geometry_reader_uses_the_same_private_reference_snapshot(inputs, monkeypatch):
    import SimpleITK as sitk
    from app.cli.verify_derived_ct import verify
    directory, image, path = inputs
    sitk.WriteImage(image, str(path))
    original_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    observed = []
    set_file_name = sitk.ImageFileReader.SetFileName
    def capture(reader, name):
        local = Path(name)
        assert local != path
        assert hashlib.sha256(local.read_bytes()).hexdigest() == original_sha
        observed.append(local)
        return set_file_name(reader, name)
    monkeypatch.setattr(sitk.ImageFileReader, 'SetFileName', capture)
    assert verify(str(directory), str(path))
    assert len(observed) == 1 and not observed[0].exists()


@pytest.mark.parametrize(('units', 'attestation', 'ok'), [
    (0, None, False), (0, 'other', False), (0, 'exact', True), (7, 'exact', False),
])
def test_undeclared_spatial_units_need_file_specific_confirmation(inputs, units, attestation, ok, capsys):
    import SimpleITK as sitk
    from app.cli.verify_derived_ct import main
    directory, image, path = inputs
    sitk.WriteImage(image, str(path))
    header = bytearray(gzip.decompress(path.read_bytes()))
    header[123] = units
    path.write_bytes(gzip.compress(header))
    args = ['--dicom', str(directory), '--reference', str(path)]
    if attestation:
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if attestation == 'exact' else '0' * 64
        args += ['--confirm-mm-for', digest]
    assert (main(args) == 0) == ok
    assert bool(re.fullmatch('[0-9a-f]{64}\n', capsys.readouterr().out)) == ok
