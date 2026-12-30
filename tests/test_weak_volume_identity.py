"""A weak identifier cannot tie conflicting names into a reconstructed volume."""
from fastapi import HTTPException
from pydicom import dcmread
import numpy as np
import pytest

from tests.test_interleaved_unclassified import make_series, register
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import apply, drawing, present
from tests.test_remote_structured_geometry import post
from tests.test_volume_registration_refresh import client, unpack


def assign(path, number, name):
    ds = dcmread(path)
    ds.SpecificCharacterSet = "ISO_IR 192"
    ds.PatientID = number
    ds.PatientName = name
    ds.save_as(path, enforce_file_format=True)


@pytest.mark.parametrize("number", ["UNKNOWN", "000", "n/A", "未知", "Ano\u0302nimo"])
@pytest.mark.parametrize("folder", [True, False])
def test_late_patient_conflict_stops_cached_volume_and_recovers(client, tmp_path, number, folder):
    paths = make_series(tmp_path)
    for p in paths:
        assign(p, number, "Example^First")
    row, = register(client, tmp_path)["seriesList"]
    sid = row["seriesId"]
    active = create_view(sid, "AX")
    req = {"viewId": active.view_id}
    volume = {"seriesId": sid}
    assert unpack(client.post("/api/v1/view/volume", json=volume))[0]["fullShapeKji"] == [3, 24, 32]
    initial = present(active)
    points = [dict(x=.4, y=.45), dict(x=.6, y=.45), dict(x=.6, y=.55), dict(x=.4, y=.55)]
    apply(drawing(initial, subOpType="freeform", points=points))
    frame = present(active)
    assert post(active, "dicom-sr", frame, frame.measurements).status_code == 200
    assert client.post("/api/v1/view/slice", json=req).status_code == 200

    assign(paths[-1], number, "Example^Other")
    row, = register(client, tmp_path if folder else paths[-1])["seriesList"]
    assert row["seriesId"] == sid and row["instanceCount"] == 3
    assert row["patientGroupId"] is None
    assert row["viewCapabilities"]["stack"]["supported"]
    stack = create_view(sid, "Stack")
    for z in range(3):
        _, samples = unpack(client.post("/api/v1/view/slice", json={"viewId": stack.view_id, "sliceIndex": z}))
        assert samples[0] == z * 24 * 32 + 1
    assert {
        "slice": client.post("/api/v1/view/slice", json=req).status_code,
        "volume": client.post("/api/v1/view/volume", json=volume).status_code,
        "sr": post(active, "dicom-sr", frame, frame.measurements).status_code,
    } == {"slice": 422, "volume": 422, "sr": 409}
    with pytest.raises(HTTPException) as invalid:
        present(active)
    assert invalid.value.status_code == 422
    for key in ("mpr", "3d", "fusion"):
        assert row["viewCapabilities"][key]["blockedCode"] == "conflicting-patient-names"
    for key in ("AX", "3D"):
        with pytest.raises(HTTPException) as error:
            create_view(sid, key)
        assert error.value.status_code == 422

    assign(paths[-1], number, "Example^First")
    repaired, = register(client, tmp_path if folder else paths[-1])["seriesList"]
    assert repaired["seriesId"] == sid and repaired["viewCapabilities"]["mpr"]["supported"]
    assert client.post("/api/v1/view/slice", json=req).status_code == 200
    _, values = unpack(client.post("/api/v1/view/volume", json=volume))
    np.testing.assert_array_equal(values, np.arange(1, 3 * 24 * 32 + 1))


@pytest.mark.parametrize(("number", "name"), [
    ("ANON-2", "Example^Other"), ("00003", "Example^Other"),
    ("UNKNOWN", ""), ("UNKNOWN", "Example^First"),
])
def test_same_source_or_a_known_identifier_still_allows_reconstruction(client, tmp_path, number, name):
    paths = make_series(tmp_path)
    for p in paths:
        assign(p, number, "Example^First")
    assign(paths[-1], number, name)
    row, = register(client, tmp_path)["seriesList"]
    assert row["viewCapabilities"]["mpr"]["supported"]
    assert client.post("/api/v1/view/volume", json={"seriesId": row["seriesId"]}).status_code == 200


@pytest.mark.parametrize("modality", ["CT", "MR"])
@pytest.mark.parametrize("names", [
    ("Example^Other", "Example^First", "Example^First"),
    ("", "Example^Other", "Example^First"),
    ("Example^First", "", "Example^Other"),
])
def test_unreported_first_or_middle_name_cannot_bridge_patient_conflict(client, tmp_path, modality, names):
    paths = make_series(tmp_path, modality)
    for path, name in zip(paths, names, strict=True):
        assign(path, "Anonymous", name)
    row, = register(client, tmp_path)["seriesList"]
    assert row["instanceCount"] == 3 and row["viewCapabilities"]["stack"]["supported"]
    assert row["viewCapabilities"]["mpr"]["blockedCode"] == "conflicting-patient-names"
    assert client.post("/api/v1/view/volume", json={"seriesId": row["seriesId"]}).status_code == 422
