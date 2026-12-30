"""Require evidence of patient linkage before creating or reusing a PET/CT pair."""

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread
from pydicom.uid import generate_uid

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewCreateRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state


@pytest.fixture(autouse=True)
def clear():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def identify(files, study, patient=None, name=None):
    for path in files:
        ds = dcmread(path)
        if patient and not patient.isascii():
            ds.SpecificCharacterSet = "ISO_IR 192"
        ds.AccessionNumber = "Shared"
        for key, value in (("PatientID", patient), ("PatientName", name), ("StudyInstanceUID", study)):
            if value is None:
                if key in ds:
                    del ds[key]
            else:
                setattr(ds, key, value)
        ds.save_as(path, enforce_file_format=True)


def pair(root, studies, patient=None, names=(None, None)):
    volume = np.full((3, 5, 5), 100)
    ct = write_ct_series(root / "ct", volume).paths
    pt = write_pet_bqml_series(root / "pt", volume).paths
    identify(ct, studies[0], patient, names[0])
    identify(pt, studies[1], patient, names[1])
    return pt


def scan(root):
    result = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)))
    ct, pt = sorted(result.series_list, key=lambda item: item.modality)
    return ct.series_id, pt.series_id


def open_pair(primary, secondary):
    response = view_registry.create(ViewCreateRequest(
        viewType="FusionOverlayAxial", seriesId=primary, secondarySeriesId=secondary,
    ))
    view = view_registry.get(response.view_id)
    view.width = view.height = 64
    return view


def sample(view):
    return request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)


@pytest.mark.parametrize("patient", [None, "  ", "0", "0000", "Unknown", "ANONYMOUS", "anon",
                                     "DE-IDENTIFIED", "deidentified", "n/a", "null", "none", "-", "?",
                                     "未知", "匿名", "不详", "未提供", "DESCONHECIDO", "Anônimo", "Anónimo"])
def test_shared_accession_name_or_placeholder_cannot_link_different_studies(tmp_path, patient):
    pair(tmp_path, [generate_uid(), generate_uid()], patient, ("Example^Same", "Example^Same"))
    ids = scan(tmp_path)
    for order in (ids, ids[::-1]):
        with pytest.raises(HTTPException) as rejected:
            open_pair(*order)
        assert rejected.value.status_code == 422


@pytest.mark.parametrize("studies", [(None, None), (None, "1.2.3"), ("", ""),
                                     ("0", "0"), ("0.0", "0.0"), ("12345", "12345")])
def test_empty_or_placeholder_study_uid_cannot_identify_an_anonymous_pair(tmp_path, studies):
    pair(tmp_path, studies)
    with pytest.raises(HTTPException) as rejected:
        open_pair(*scan(tmp_path))
    assert rejected.value.status_code == 422


@pytest.mark.parametrize("uid", ["1.02.3", "1..3", "x.123", "1." + "2" * 63])
def test_invalid_common_study_is_not_evidence(tmp_path, uid):
    study = generate_uid()
    pair(tmp_path, (study, study))
    ids = scan(tmp_path)
    for sid in ids:
        series_registry.get(sid).study_instance_uid = uid
    with pytest.raises(HTTPException) as rejected:
        open_pair(*ids)
    assert rejected.value.status_code == 422


@pytest.mark.parametrize("patient", [None, "UNKNOWN", "P-0001"])
def test_linked_same_study_or_known_patient_across_studies_still_samples_both_layers(tmp_path, patient):
    study = generate_uid()
    pair(tmp_path, (study, generate_uid() if patient == "P-0001" else study), patient)
    ids = scan(tmp_path)
    for order in (ids, ids[::-1]):
        assert len(sample(open_pair(*order)).header.layers) == 2


@pytest.mark.parametrize("patient", [None, "UNKNOWN"])
def test_common_study_does_not_override_conflicting_names_without_a_usable_id(tmp_path, patient):
    study = generate_uid()
    pair(tmp_path, (study, study), patient, ("Example^One", "Example^Two"))
    with pytest.raises(HTTPException) as rejected:
        open_pair(*scan(tmp_path))
    assert rejected.value.status_code == 422


def test_recheck_warm_anonymous_pair_after_rescan_and_repair(tmp_path):
    study = generate_uid()
    files = pair(tmp_path, (study, study))
    last = files[-1]
    stored = last.read_bytes()
    last.unlink()
    ids = scan(tmp_path)
    view = open_pair(*ids)
    assert len(sample(view).header.layers) == 2
    last.write_bytes(stored)
    identify(files, generate_uid())
    assert scan(tmp_path) == ids
    with pytest.raises(HTTPException) as rejected:
        sample(view)
    assert rejected.value.status_code == 422
    identify(files, study)
    assert scan(tmp_path) == ids
    # A corrected scan may be opened again, but an old window cannot acquire
    # a new pair's coordinates, pose or export rights through a reused ID.
    with pytest.raises(HTTPException) as stale:
        sample(view)
    assert stale.value.status_code == 409
    assert len(sample(open_pair(*ids)).header.layers) == 2


def set_name(path, name):
    ds = dcmread(path)
    ds.PatientName = name
    ds.save_as(path, enforce_file_format=True)


@pytest.mark.parametrize("patient,pet_name", [
    ("ANON", ""), ("ANON", "Synthetic^One"), ("P-0001", "Synthetic^Other"),
])
def test_late_name_allows_compatible_anonymous_study_and_known_cross_study_id(tmp_path, patient, pet_name):
    study = generate_uid()
    pt = pair(tmp_path, (study, generate_uid() if patient == "P-0001" else study), patient)
    set_name(sorted((tmp_path / "ct").iterdir())[1], "Synthetic^One")
    set_name(pt[1], pet_name)
    assert len(sample(open_pair(*scan(tmp_path))).header.layers) == 2


@pytest.mark.parametrize("patient", ["Unknown", "000"])
@pytest.mark.parametrize("incremental", [False, True])
def test_placeholder_cannot_hide_late_patient_conflict_between_series(tmp_path, patient, incremental):
    study = generate_uid()
    pt = pair(tmp_path, (study, study), patient)
    ct = sorted((tmp_path / "ct").iterdir())
    set_name(ct[1], "Synthetic^One")
    set_name(pt[1], "Synthetic^Two")
    if incremental:
        for path in [*ct, *pt]:
            series_registry.load_folder(LoadFolderRequest(folderPath=str(path)))
    else:
        listed = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
        assert "Synthetic^" not in listed.model_dump_json()
    records = sorted(series_registry.list_all(), key=lambda series: series.modality)
    assert len(records) == 2 and all(len(item.instances) == 3 for item in records)
    ids = tuple(item.series_id for item in records)
    for order in (ids, ids[::-1]):
        with pytest.raises(HTTPException) as rejected:
            open_pair(*order)
        assert rejected.value.status_code == 422 and "Synthetic" not in rejected.value.detail


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("side", ["ct", "pt"])
def test_placeholder_rechecks_retained_slices_on_rescan_and_name_correction(tmp_path, incremental, side):
    study = generate_uid()
    pair(tmp_path, (study, study), "ANONYMOUS")
    paths = sorted((tmp_path / side).iterdir())
    set_name(paths[0], "Synthetic^One")
    ids = scan(tmp_path)
    view = open_pair(*ids)
    original = sample(view)

    def reload_middle(name):
        set_name(paths[1], name)
        source = paths[1] if incremental else tmp_path
        series_registry.load_folder(LoadFolderRequest(folderPath=str(source)))
        assert all(len(series_registry.get(sid).instances) == 3 for sid in ids)

    reload_middle("Synthetic^Two")
    for trigger in (lambda: sample(view), lambda: open_pair(*ids)):
        with pytest.raises(HTTPException) as rejected:
            trigger()
        assert rejected.value.status_code == 422

    reload_middle("Synthetic^One")
    with pytest.raises(HTTPException) as stale:
        sample(view)
    assert stale.value.status_code == 409
    repaired = sample(open_pair(*ids))
    assert repaired.header.data_version != original.header.data_version
    assert len(repaired.header.layers) == 2
    assert len(sample(open_pair(*ids)).header.layers) == 2
