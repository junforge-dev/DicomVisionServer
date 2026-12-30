"""Automatic phase ownership is stricter than user-selected PET/CT registration."""

from copy import deepcopy

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydicom import Dataset, dcmread
from pydicom.uid import generate_uid

from app.main import fastapi_app
from app.schemas.dicom import LoadFolderRequest
from app.services.four_d_service import four_d_service
from app.services.series_registry import series_registry
from tests.test_four_d_mpr_sync import sync, view
from tests.test_four_d_series import _create_test_dicom
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state


@pytest.fixture(autouse=True)
def fresh():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def create_cycle(root, issue, single, *, number="UNKNOWN", count=2):
    study, common = generate_uid(), generate_uid()
    for phase in range(count):
        uid = common if single else generate_uid()
        for z in range(3):
            path = root / f"sample-{phase}-{z}.dcm"
            _create_test_dicom(
                path, study_uid=study, series_uid=uid,
                series_description="Temporal cycle" if single else f"4D Lung {phase * 30}%",
                instance_number=phase * 3 + z + 1, slice_index=z, pixel_value=100 * phase,
                temporal_position_identifier=phase + 1 if single else None,
            )
            ds = dcmread(path)
            ds.PatientID, ds.PatientName, ds.IssuerOfPatientID = number, "Sample^First", "LOCAL"
            if issue == "missing-study":
                del ds.StudyInstanceUID
            if issue == "zero-study":
                ds.StudyInstanceUID = "0.0"
            if issue == "invalid-frame":
                ds.FrameOfReferenceUID = "0.0"
            if issue == "invalid-study":
                ds.StudyInstanceUID = "1.02.3"
            if issue == "no-names":
                del ds.PatientName
            if phase == count - 1:
                if issue == "name" or (issue == "late" and z == 2):
                    ds.PatientName = "Sample^Other"
                elif issue == "partial" and z == 2:
                    del ds.PatientName
                elif issue == "no-name":
                    del ds.PatientName
                elif issue == "issuer":
                    ds.IssuerOfPatientID = "OTHER"
                elif issue == "scope":
                    item = Dataset()
                    item.UniversalEntityIDType, item.UniversalEntityID = "ISO", "1.2.3.4"
                    ds.IssuerOfPatientIDQualifiersSequence = [item]
                elif issue == "id":
                    ds.PatientID = "NEW"
            ds.save_as(path, enforce_file_format=True)


def register(root):
    response = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)))
    return sorted(response.series_list, key=lambda s: s.series_description)


def verify_hidden(rows):
    client = TestClient(fastapi_app)
    for row in rows:
        assert row.view_capabilities["stack"].supported
        assert not row.is_four_d_series and not row.four_d_phases
        result = client.post("/api/v1/dicom/fourD/phases", json={
            "seriesId": row.series_id, "includePreviewImages": True, "previewPhaseIndex": 1,
        })
        assert result.status_code == 200 and not result.json()["fourDPhases"]
        assert client.get("/api/v1/dicom/fourD/preview", params={
            "seriesId": row.series_id, "phaseIndex": 1, "viewportKey": "mpr-ax",
        }).status_code == 404
    assert not any(record.is_virtual for record in series_registry.list_all())


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("issue", [
    "name", "late", "partial", "no-name", "missing-study", "zero-study", "invalid-study", "invalid-frame",
])
def test_inconsistent_series_cannot_supply_a_phase_or_preview(tmp_path, issue, single):
    create_cycle(tmp_path, issue, single)
    rows = register(tmp_path)
    assert len(rows) == (1 if single else 2)
    verify_hidden(rows)


@pytest.mark.parametrize("issue", ["name", "late", "partial", "no-name", "invalid-frame", "zero-study"])
@pytest.mark.parametrize("number", ["00001", "UNKNOWN"])
def test_direct_phase_sync_cannot_bypass_identity_check(tmp_path, issue, number):
    # Bind a valid target first, including for a mixture that now prevents
    # creating a new volume at all. A re-scan must revoke an old sync too.
    warm = issue == "late" and number == "UNKNOWN"
    create_cycle(tmp_path, None if warm else issue, False, number=number)
    a, b = register(tmp_path)
    source, target = view(a), view(b, "COR")
    if warm:
        path = tmp_path / "sample-1-2.dcm"
        ds = dcmread(path)
        ds.PatientName = "Sample^Other"
        ds.save_as(path, enforce_file_format=True)
        assert register(tmp_path)[1].series_id == b.series_id
    state = deepcopy(target.view_group)
    with pytest.raises(HTTPException) as error:
        sync(source, target)
    assert error.value.status_code == 422
    assert target.view_group == state


@pytest.mark.parametrize("issue", ["id", "issuer", "scope", "name", "partial", "late"])
def test_no_partial_group_when_one_phase_has_a_different_owner(tmp_path, issue):
    create_cycle(tmp_path, issue, False, number="00001", count=3)
    rows = register(tmp_path)
    assert len(rows) == 3
    verify_hidden(rows)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("number", ["", "UNKNOWN", "00001"])
def test_matching_phase_owners_allow_deidentified_studies(tmp_path, single, number):
    create_cycle(tmp_path, "no-names", single, number=number)
    rows = register(tmp_path)
    assert all(row.is_four_d_series and row.four_d_phase_count == 2 for row in rows)
    assert all(member.stable_phase_key for row in rows for member in row.four_d_phases)


@pytest.mark.parametrize("single", [False, True])
def test_phase_repair_requires_rereading_a_verified_cycle(tmp_path, single):
    create_cycle(tmp_path, None, single)
    root = register(tmp_path)[0]
    client = TestClient(fastapi_app)
    result = client.post("/api/v1/dicom/fourD/phases", json={
        "seriesId": root.series_id, "includePreviewImages": True, "previewPhaseIndex": 1,
    }).json()
    member = result["fourDPhases"][1]
    preview = member["viewportImages"]["mpr-ax"]
    assert client.get(preview).content.startswith(b"\x89PNG")
    path = tmp_path / "sample-1-2.dcm"
    ds = dcmread(path)
    for name, expected in (("Sample^Other", False), ("Sample^First", True)):
        ds.PatientName = name
        ds.save_as(path, enforce_file_format=True)
        rows = register(tmp_path)
        assert rows[0].series_id == root.series_id
        assert all(row.is_four_d_series is expected for row in rows)
        assert client.get(preview).status_code == (200 if expected else 404)
        records = series_registry.list_all()
        key = four_d_service.resolve_stable_phase_key(root.series_id, member["seriesId"], records)
        assert key == (member["stablePhaseKey"] if expected else None)


def test_incremental_replacement_reports_the_retained_phases_too(tmp_path):
    create_cycle(tmp_path, None, False, count=3)
    rows = register(tmp_path)
    ids = {row.series_id for row in rows}
    assert len(ids) == 3 and all(row.four_d_phase_count == 3 for row in rows)
    client = TestClient(fastapi_app)
    path = tmp_path / "sample-2-2.dcm"
    ds = dcmread(path)
    for name, expected in (("Sample^Other", False), ("Sample^First", True)):
        ds.PatientName = name
        ds.save_as(path, enforce_file_format=True)
        response = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(path)})
        assert response.status_code == 200, response.text
        update = response.json()
        assert set(update["changedSeriesIds"]) == ids
        assert {v["seriesId"] for v in update["seriesList"]} == ids
        assert all(v["isFourDSeries"] is expected for v in update["seriesList"])
        assert all(len(v["fourDPhases"] or []) == (3 if expected else 0) for v in update["seriesList"])


@pytest.mark.parametrize("field", ["SeriesInstanceUID", "SOPInstanceUID"])
def test_zero_uid_cannot_create_stable_phase_references(tmp_path, field):
    create_cycle(tmp_path, None, False)
    for path in sorted(tmp_path.glob("sample-1-*.dcm")):
        ds = dcmread(path)
        setattr(ds, field, "0.0")
        if field == "SOPInstanceUID":
            ds.file_meta.MediaStorageSOPInstanceUID = "0.0"
        ds.save_as(path, enforce_file_format=True)
        if field == "SOPInstanceUID":
            break
    rows = register(tmp_path)
    assert len(rows) == 2
    assert all(row.view_capabilities["stack"].supported for row in rows)
    assert all(p.stable_phase_key is None for row in rows for p in row.four_d_phases or ())
    assert four_d_service.resolve_stable_phase_key(
        rows[0].series_id, rows[1].series_id, series_registry.list_all(),
    ) is None
