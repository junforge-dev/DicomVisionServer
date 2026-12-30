"""Read back the derived PET grid independently, using a known physical gradient."""

import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.uid import PositronEmissionTomographyImageStorage, generate_uid

from app.main import fastapi_app
from tests.support.dicom_phantoms import CT_PATIENT_ID, write_ct_series, write_pet_bqml_series
from tests.test_fusion_registration_source import _open_pair, clean  # noqa: F401


URL = "/api/v1/view/fusion/registration/export"
ZERO = dict(translateRowMm=0., translateColMm=0., rotationDegrees=0.)


def _sources(folder, *, reverse=False, same=False, issue=None):
    frame = generate_uid()
    write_ct_series(folder / "ct", np.zeros((5, 7, 9)), frame_of_reference_uid=frame,
                         spacing_zyx_mm=(2., 1., .5), file_order=(3, 1, 0, 4, 2),
                         origin_patient_mm=(4., 0., 8.) if reverse else (0., 0., 0.),
                         orientation=(-1., 0., 0., 0., 1., 0.) if reverse else (1., 0., 0., 0., 1., 0.))
    z, y, x = np.indices((9, 13, 17))
    write_pet_bqml_series(folder / "pet", 1000 + z*100 + 10*y + x, spacing_zyx_mm=(1., .5, .25),
                          patient_id=CT_PATIENT_ID)
    other = frame if same else generate_uid()
    originals = {}
    for path in sorted(folder.glob("*/*.dcm")):
        ds = dcmread(path)
        if ds.Modality == "PT":
            ds.FrameOfReferenceUID = other
            ds.SliceThickness = 3.75
            ds.PositionReferenceIndicator = "PET-OLD"
            old = Dataset()
            old.ReferencedSOPClassUID = ds.SOPClassUID
            old.ReferencedSOPInstanceUID = generate_uid()
            ds.SourceImageSequence = [old]
        else:
            ds.SliceThickness = 1.25
        if issue == ds.Modality + "-missing":
            del ds.FrameOfReferenceUID
        if issue == ds.Modality + "-mixed" and ds.InstanceNumber == 2:
            ds.FrameOfReferenceUID = generate_uid()
        if issue == ds.Modality + "-placeholder":
            ds.FrameOfReferenceUID = "0.0"
        ds.PatientName = "Test^Pair"
        ds.save_as(path, enforce_file_format=True)
        originals[str(ds.SOPInstanceUID)] = ds
    return _open_pair(folder), frame, originals


def _submit(client, view, dest, local, pose=ZERO):
    body = dict(viewId=view.view_id, mode="newDicom")
    if local:
        body["outputDirectory"] = str(dest)
    if pose is not None:
        body["expectedRegistration"] = pose
    return client.post(URL + ("" if local else "/artifact"), json=body)


def _read(reply, local):
    assert reply.status_code == 200, reply.text[:80]
    if local:
        return [dcmread(f) for f in sorted(Path(reply.json()["directoryPath"]).glob("*.dcm"))]
    with ZipFile(io.BytesIO(reply.content)) as archive:
        return [dcmread(io.BytesIO(archive.read(name))) for name in sorted(archive.namelist())]


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shift", [0., .5])
def test_registered_pt_is_referenced_in_the_ct_grid(tmp_path, local, reverse, shift):
    view, frame, originals = _sources(tmp_path / "src", reverse=reverse)
    view.view_group.fusion_registration.translate_col_mm = shift
    with TestClient(fastapi_app) as client:
        result = _submit(client, view, tmp_path / "out", local, {**ZERO, "translateColMm": shift})
    files = _read(result, local)
    assert len(files) == 5 and len({d.SOPInstanceUID for d in files}) == 5
    assert len({d.SeriesInstanceUID for d in files}) == 1
    old_series = {d.SeriesInstanceUID for d in originals.values()}
    y, x = np.indices((7, 9))
    for index, ds in enumerate(files):
        assert ds.FrameOfReferenceUID == frame and ds.get("PositionReferenceIndicator", "") != "PET-OLD"
        assert ds.SOPClassUID == ds.file_meta.MediaStorageSOPClassUID == PositronEmissionTomographyImageStorage
        assert ds.file_meta.MediaStorageSOPInstanceUID == ds.SOPInstanceUID
        assert ds.SOPInstanceUID not in originals and ds.SeriesInstanceUID not in old_series
        assert ds.ImageType[0] == "DERIVED" and "CT" in ds.DerivationDescription
        assert (ds.Rows, ds.Columns) == (7, 9)
        assert ds.SliceThickness == 1.25 and ds.SpacingBetweenSlices == 2.
        np.testing.assert_allclose(ds.ImageOrientationPatient, [1,0,0,0,1,0], atol=1e-8)
        np.testing.assert_allclose(ds.ImagePositionPatient, [0,0,index*2], atol=1e-8)
        np.testing.assert_allclose(ds.PixelSpacing, [1,.5], atol=1e-8)
        refs = {r.ReferencedSOPInstanceUID:r.ReferencedSOPClassUID for r in ds.SourceImageSequence}
        assert set(refs) == {uid for uid, src in originals.items() if src.ImagePositionPatient[2] == index*2}
        assert all(cls == originals[uid].SOPClassUID for uid, cls in refs.items())
        pixels = ds.pixel_array
        mask = x >= shift*2
        if shift:
            assert np.array_equal(pixels == ds.PixelPaddingValue, ~mask)
        actual = pixels.astype(float) * ds.RescaleSlope + ds.RescaleIntercept
        expect = 1000 + index*200 + y*20 + (x-shift*2)*2
        np.testing.assert_allclose(actual[mask], expect[mask], atol=.01, rtol=0)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("issue", ["CT-missing", "PT-missing", "CT-mixed", "PT-mixed", "CT-placeholder", "PT-placeholder"])
def test_missing_or_inconsistent_frame_never_publishes_dicom(tmp_path, local, issue):
    if issue.endswith("-mixed"):
        with pytest.raises(HTTPException) as exc:
            _sources(tmp_path / "mixed", issue=issue)
        assert exc.value.status_code == 422
        # The normal opening guard already rejects this volume. Independently
        # exercise the export guard on an inconsistent cached record.
        from app.services.series_registry import series_registry
        view, _, _ = _sources(tmp_path / "valid")
        sid = view.series_id if issue.startswith("CT") else view.secondary_series_id
        series_registry.get(sid).instances[1].frame_of_reference_uid = generate_uid()
    else:
        view, _, _ = _sources(tmp_path / "src", issue=issue)
    target = tmp_path / "out"
    with TestClient(fastapi_app) as client:
        response = _submit(client, view, target, local)
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "fusion-registration-geometry"
        assert not target.exists() and not view.view_group.fusion_registration.saved
        if not issue.endswith("-mixed"):
            assert client.post(URL + "/artifact", json=dict(viewId=view.view_id, mode="br")).status_code == 200


@pytest.mark.parametrize("local", [False, True])
def test_registration_outside_pet_coverage_never_publishes(tmp_path, local):
    view, _, _ = _sources(tmp_path / "src")
    view.view_group.fusion_registration.translate_row_mm = 13
    dest = tmp_path / "out"
    with TestClient(fastapi_app) as client:
        result = _submit(client, view, dest, local, {**ZERO, "translateRowMm": 13})
        assert result.status_code == 422 and result.json()["detail"]["code"] == "fusion-registration-geometry"
        assert not dest.exists() and not view.view_group.fusion_registration.saved


@pytest.mark.parametrize("same", [True, False])
def test_cross_frame_requires_acknowledging_current_pose_even_when_saved(tmp_path, same):
    view, _, _ = _sources(tmp_path / "src", same=same)
    view.view_group.fusion_registration.saved = True
    with TestClient(fastapi_app) as client:
        result = _submit(client, view, tmp_path / "out", True, None)
        if same:
            assert result.status_code == 200
        else:
            assert result.status_code == 422
            assert result.json()["detail"]["code"] == "fusion-registration-confirmation-required"
            assert not (tmp_path / "out").exists()
