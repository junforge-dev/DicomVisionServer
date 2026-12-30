"""Sidebar association is scoped to a workspace and never grants access to source data."""

import re

import pytest
from fastapi.testclient import TestClient
from pydicom import Dataset, dcmread
from pydicom.uid import generate_uid

from app.main import fastapi_app
from app.services.series_registry import series_registry
from tests.test_four_d_series import _create_test_dicom


@pytest.fixture(autouse=True)
def clean():
    series_registry.clear()
    yield
    series_registry.clear()


def image(path, study, patient="00078", name="Example^Subject", *, issuer="Hospital",
          authority=None, uid=None, index=0):
    _create_test_dicom(
        path, study_uid=study, series_uid=uid or generate_uid(), series_description="Routine",
        instance_number=index + 1, slice_index=index, pixel_value=300,
    )
    ds = dcmread(path)
    ds.SpecificCharacterSet = "ISO_IR 192"
    ds.PatientID, ds.PatientName, ds.IssuerOfPatientID = patient, name, issuer
    if authority:
        item = Dataset()
        item.UniversalEntityID = authority
        if authority != "malformed":
            item.UniversalEntityIDType = "ISO"
        ds.IssuerOfPatientIDQualifiersSequence = [item]
    ds.save_as(path, enforce_file_format=True)
    return str(ds.SeriesInstanceUID)


def scan(path, workspace="sidebar-a"):
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": workspace})
    r = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(path)})
    assert r.status_code == 200, r.text
    return r.json()


def groups(path, workspace="sidebar-a"):
    rows = scan(path, workspace)["seriesList"]
    assert all("patientGroupId" in row for row in rows)
    return {row["seriesInstanceUid"]: row["patientGroupId"] for row in rows}


@pytest.mark.parametrize("pid", [
    "", "000", "unknown", "N/a", "Anonymous", "ANON", "DE-IDENTIFIED", "未提供", "DESCONHECIDO", "Anónimo",
    "Ano\u0302nimo", "Ano\u0301nimo",
])
def test_nonidentifying_values_are_study_local(tmp_path, pid):
    study = generate_uid()
    x = image(tmp_path / "x.dcm", study, pid)
    y = image(tmp_path / "y.dcm", study, pid)
    z = image(tmp_path / "z.dcm", generate_uid(), pid)
    keys = groups(tmp_path)
    assert keys[x] and keys[x] == keys[y]
    assert keys[z] and keys[z] != keys[y]


@pytest.mark.parametrize("study", ["", "0", "0.0", "1", "0.0.0"])
def test_no_number_or_valid_study_means_do_not_group(tmp_path, study):
    image(tmp_path / "x.dcm", study, "UNKNOWN")
    image(tmp_path / "y.dcm", study, "UNKNOWN")
    assert list(groups(tmp_path).values()) == [None, None]


@pytest.mark.parametrize("pid", ["00078", "ANON-786"])
def test_qualified_identifier_crosses_studies_but_never_workspaces(tmp_path, pid):
    authority = "1.2.840.777"
    x = image(tmp_path / "x.dcm", generate_uid(), pid, authority=authority)
    y = image(tmp_path / "y.dcm", generate_uid(), pid, authority=authority)
    first = groups(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{32}", first[x]) and first[x] == first[y]
    assert first == groups(tmp_path)
    second = groups(tmp_path, "sidebar-b")
    assert second[x] == second[y] and first[x] != second[x]
    rows = scan(tmp_path)["seriesList"]
    assert all(not any(key in str(row) for key in ("Hospital", authority, "IssuerOfPatientID")) for row in rows)


@pytest.mark.parametrize(("issuer", "authority", "same"), [
    ("Hospital", None, True), ("", "1.2.3", True), ("", None, False),
    ("", "type-only", False), ("unknown", None, False),
])
def test_only_an_explicit_issuer_links_a_real_number_across_studies(tmp_path, issuer, authority, same):
    study = generate_uid()
    ids = []
    for i in range(3):
        path = tmp_path / f"{i}.dcm"
        ids.append(image(path, study if i < 2 else generate_uid(), issuer=issuer))
        ds = dcmread(path)
        if authority == "type-only":
            ds.TypeOfPatientID = "RFID"
        elif authority:
            qualifier = Dataset()
            qualifier.UniversalEntityID = authority
            qualifier.UniversalEntityIDType = "ISO"
            ds.IssuerOfPatientIDQualifiersSequence = [qualifier]
        ds.save_as(path, enforce_file_format=True)
    mapped = groups(tmp_path)
    a, b, c = (mapped[uid] for uid in ids)
    assert a and a == b and c and (a == c) is same


@pytest.mark.parametrize(("scheme", "value", "linked"), [
    ("ISO", "1.2.3.4", True),
    ("ISO", "0.0", False),
    ("ISO", "000", False),
    ("ISO", "1.02.7", False),
    ("ISO", "invalid", False),
    ("ISO", "1." + "2" * 63, False),
    ("URI", "https://id.example.invalid/hospital", True),
    ("URI", "Unknown", False),
    ("UNKNOWN", "1.2.3", False),
])
@pytest.mark.parametrize("local", ["", "Hospital"])
def test_an_explicit_but_unusable_global_authority_rules_out_cross_study_grouping(
    tmp_path, local, scheme, value, linked,
):
    ids = []
    study = generate_uid()
    for i in range(3):
        path = tmp_path / f"input-{i}.dcm"
        ids.append(image(path, study if i < 2 else generate_uid(), issuer=local))
        ds = dcmread(path)
        item = Dataset()
        item.UniversalEntityID = value
        item.UniversalEntityIDType = scheme
        ds.IssuerOfPatientIDQualifiersSequence = [item]
        ds.save_as(path, enforce_file_format=True)
    mapping = groups(tmp_path)
    a, b, c = (mapping[uid] for uid in ids)
    assert a and a == b and c and (a == c) is linked


@pytest.mark.parametrize("pid", ["00078", "UNKNOWN", ""])
def test_study_cannot_hide_authority_or_name_conflicts(tmp_path, pid):
    study = generate_uid()
    keys = {}
    for i, kwargs in enumerate((
        {}, {"issuer": "Other"}, {"issuer": ""}, {"authority": "1.2.3"},
        {"authority": "1.2.4"}, {"name": "Other^Subject"}, {"name": ""},
        {"authority": "malformed"},
    )):
        uid = image(tmp_path / f"{i}.dcm", study, pid, **kwargs)
        keys[i] = uid
    mapping = groups(tmp_path)
    assert mapping[keys[7]] is None
    assert all(mapping[keys[i]] for i in range(7))
    assert len({mapping[keys[i]] for i in range(7)}) == 7


@pytest.mark.parametrize("pid", ["00078", "unknown"])
def test_retained_slices_retract_and_restore_grouping_on_rescan(tmp_path, pid):
    study = generate_uid()
    a = image(tmp_path / "a.dcm", study, pid)
    b = image(tmp_path / "b.dcm", study, pid)
    first = groups(tmp_path)
    assert first[a] == first[b] and first[b]
    late = tmp_path / "late.dcm"
    image(late, study, pid, uid=b, index=1)
    stable, = scan(late)["seriesList"]
    assert stable["instanceCount"] == 2
    assert stable["patientGroupId"] == first[b]
    ds = dcmread(late)
    ds.PatientName = "Other^Subject"
    ds.save_as(late, enforce_file_format=True)
    changed = scan(late)
    blocked, = changed["seriesList"]
    assert blocked["seriesId"] == stable["seriesId"] and blocked["instanceCount"] == 2
    assert blocked["seriesId"] in changed["changedSeriesIds"]
    assert blocked["patientGroupId"] is None
    assert "Other^Subject" not in str(blocked.get("patientGroupId"))
    ds.PatientName = "Example^Subject"
    ds.save_as(late, enforce_file_format=True)
    assert groups(late) == {b: first[b]}
