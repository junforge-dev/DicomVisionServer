"""An identified 2-D image may still have an unclassified layer between two of its planes."""
import json
import struct

from fastapi.testclient import TestClient
import numpy as np
from pydicom import dcmread
from pydicom.uid import generate_uid
import pytest

from app.api.routes.dicom import dicom_upload_service
from app.main import fastapi_app
from tests.support.dicom_phantoms import write_ct_series, write_mr_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture
def client(tmp_path, monkeypatch):
    _clear_viewer_state()
    monkeypatch.setattr(dicom_upload_service, "_upload_root", tmp_path / "uploads")
    yield TestClient(fastapi_app)
    _clear_viewer_state()


def make_series(folder, modality="CT", count=3):
    volume = np.arange(1, 1 + count * 24 * 32, dtype=np.int16).reshape(count, 24, 32)
    if modality == "MR":
        return write_mr_series(folder, volume, slope=1)
    return write_ct_series(folder, volume, spacing_zyx_mm=(2., 1., 1.)).paths


def without_modality(path, alternate=None):
    ds = dcmread(path)
    del ds.Modality
    if alternate == "other-plane":
        ds.ImagePositionPatient[0] += 60
    elif alternate == "rotated":
        ds.ImageOrientationPatient = [0, 1, 0, -1, 0, 0]
    elif alternate:
        setattr(ds, alternate, generate_uid() if alternate.endswith("UID") else "OTHER")
    ds.save_as(path, enforce_file_format=True)


def register(client, path):
    response = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(path)})
    assert response.status_code == 200, response.text
    return response.json()


def create(client, series_id, mode):
    return client.post("/api/v1/view/create", json={"seriesId": series_id, "viewType": mode})


def check_incomplete(client, known):
    caps = known["viewCapabilities"]
    assert caps["stack"]["supported"] and caps["montage"]["supported"]
    for key in ("mpr", "3d", "fusion"):
        assert not caps[key]["supported"]
        assert caps[key]["blockedCode"] == "unclassified-slice"
    for mode in ("MPR", "3D"):
        assert create(client, known["seriesId"], mode).status_code == 422


@pytest.mark.parametrize("modality", ["CT", "MR"])
@pytest.mark.parametrize("entry", ["folder", "upload"])
@pytest.mark.parametrize("count", [3, 5])
def test_regular_looking_subset_with_unclassified_middle_planes(client, tmp_path, entry, modality, count):
    paths = make_series(tmp_path / "study", modality, count)
    for path in paths[1::2]:
        without_modality(path)
    if entry == "folder":
        summaries = register(client, paths[0].parent)["seriesList"]
    else:
        result = client.post("/api/v1/dicom/upload", files=[
            ("files", (p.name, p.read_bytes(), "application/dicom")) for p in reversed(paths)
        ])
        assert result.status_code == 200, result.text
        summaries = result.json()["seriesList"]
    known, unidentified = sorted(summaries, key=lambda s: not s["modality"])
    assert known["modality"] == modality and unidentified["modality"] is None
    for summary, sources in [(known, paths[::2]), (unidentified, paths[1::2])]:
        assert summary["instanceCount"] == len(sources)
        tab = create_view(summary["seriesId"], "Stack")
        for i, path in enumerate(sources):
            result = client.post("/api/v1/view/slice", json={"viewId": tab.view_id, "sliceIndex": i})
            assert result.status_code == 200
            n, = struct.unpack_from("<I", result.content)
            header = json.loads(result.content[4:4+n])
            original = dcmread(path)
            assert header["metadata"]["sourceSopInstanceUid"] == original.SOPInstanceUID
            assert result.content[4+n:] == original.pixel_array.astype("<f4").tobytes()
            if not summary["modality"]:
                assert header["layers"][0]["unit"] is None
    check_incomplete(client, known)


@pytest.mark.parametrize("unidentified_first", [False, True])
def test_late_single_file_and_repaired_folder_invalidate_old_volume_state(client, tmp_path, unidentified_first):
    first, middle, last = make_series(tmp_path / "ct")
    original = middle.read_bytes()
    without_modality(middle)
    if unidentified_first:
        register(client, middle)
    register(client, first)
    before = register(client, last)
    known = next(s for s in before["seriesList"] if s["modality"])
    sid = known["seriesId"]
    if not unidentified_first:
        assert known["viewCapabilities"]["mpr"]["supported"]
        change = register(client, middle)
        assert sid in change["changedSeriesIds"]
        known = next(s for s in change["seriesList"] if s["seriesId"] == sid)
    check_incomplete(client, known)

    middle.write_bytes(original)
    repair = register(client, middle.parent)
    fixed, = repair["seriesList"]
    assert fixed["seriesId"] == sid and fixed["instanceCount"] == 3
    assert fixed["viewCapabilities"]["mpr"]["supported"]
    assert create(client, sid, "MPR").status_code == 200


@pytest.mark.parametrize("unrelated", [
    "StudyInstanceUID", "SeriesInstanceUID", "PatientID", "FrameOfReferenceUID", "rotated", "other-plane",
])
def test_unrelated_file_does_not_poison_a_valid_grid(client, tmp_path, unrelated):
    paths = make_series(tmp_path / "ct")
    without_modality(paths[1], unrelated)
    summary = next(s for s in register(client, paths[0].parent)["seriesList"] if s["modality"])
    assert summary["viewCapabilities"]["mpr"]["supported"]
    assert create(client, summary["seriesId"], "MPR").status_code == 200


@pytest.mark.parametrize("at", [0, 2])
def test_unknown_outside_the_registered_extent_cannot_create_an_interleaved_position(client, tmp_path, at):
    paths = make_series(tmp_path / "ct")
    without_modality(paths[at])
    summary = next(s for s in register(client, paths[0].parent)["seriesList"] if s["modality"])
    assert summary["viewCapabilities"]["mpr"]["supported"]


@pytest.mark.parametrize("shift", [0., .75, -.5])
def test_unclassified_position_follows_a_reversed_or_sheared_grid(client, tmp_path, shift):
    paths = make_series(tmp_path / "tilted")
    for i, path in enumerate(paths):
        ds = dcmread(path)
        ds.ImagePositionPatient = [10 + shift * i, 7, 43 - 2 * i]
        ds.save_as(path, enforce_file_format=True)
    without_modality(paths[1])
    summary = next(s for s in register(client, paths[0].parent)["seriesList"] if s["modality"])
    check_incomplete(client, summary)


@pytest.mark.parametrize("mixed", [False, True])
def test_partial_phase_cannot_expose_a_four_d_grid(client, tmp_path, mixed):
    study = generate_uid()
    frame = generate_uid()
    for phase in (0, 50):
        paths = make_series(tmp_path / f"phase-{phase}")
        for i, p in enumerate(paths):
            ds = dcmread(p)
            ds.SeriesDescription = f"4D Lung {phase}%"
            ds.FrameOfReferenceUID = frame
            ds.StudyInstanceUID = study
            if mixed and phase == 0 and i == 1:
                del ds.Modality
            ds.save_as(p, enforce_file_format=True)
    summaries = register(client, tmp_path)["seriesList"]
    known = [s for s in summaries if s["modality"] == "CT"]
    assert len(known) == 2
    if mixed:
        check_incomplete(client, next(s for s in known if s["instanceCount"] == 2))
        assert not any(s["viewCapabilities"]["4d"]["supported"] for s in known)
    else:
        assert all(s["viewCapabilities"]["4d"]["supported"] for s in known)


def test_a_different_phase_does_not_block_a_complete_source(client, tmp_path):
    paths = make_series(tmp_path / "separate")
    for i, p in enumerate(paths):
        ds = dcmread(p)
        ds.SeriesDescription = "4D Lung 50%" if i == 1 else "4D Lung 0%"
        ds.save_as(p, enforce_file_format=True)
    without_modality(paths[1])
    summary = next(s for s in register(client, paths[0].parent)["seriesList"] if s["modality"])
    assert summary["viewCapabilities"]["mpr"]["supported"]


def test_restoring_a_known_spacing_with_an_independent_duplicate_plane(client, tmp_path):
    paths = make_series(tmp_path / "other")
    extra = paths[1].parent / "extra.dcm"
    ds = dcmread(paths[1])
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    del ds.Modality
    ds.save_as(extra, enforce_file_format=True)
    summary = next(s for s in register(client, paths[0].parent)["seriesList"] if s["modality"])
    assert summary["instanceCount"] == 3
    assert summary["viewCapabilities"]["mpr"]["supported"]
