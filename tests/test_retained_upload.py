"""Partial multipart reselection is opt-in and restricted to live workspace sources."""

import json
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydicom import dcmread

from app.api.routes import dicom
from app.api.routes.dicom import dicom_upload_service
from app.main import fastapi_app
from app.services.segmentation import store as store_module
from app.services.segmentation.source import capture_source
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_phase_patient_evidence import create_cycle
from tests.test_segmentation_store import _mask, _publish


@pytest.fixture
def files(tmp_path, monkeypatch):
    _clear_viewer_state()
    monkeypatch.setattr(dicom_upload_service, "_upload_root", tmp_path / "uploads")
    source = tmp_path / "input"
    create_cycle(source, "", False, count=3)
    yield sorted(source.glob("*.dcm"))
    _clear_viewer_state()


def upload(paths, *, retained=None, revision="0", sequence=1, workspace="owner",
           prefix="", extra=(), expected=200):
    parts = [("files", (p.name, p.read_bytes(), "application/dicom")) for p in paths]
    parts.extend(("relativePaths", (None, prefix + p.name)) for p in paths)
    if retained is not None:
        text = retained if isinstance(retained, str) else json.dumps(retained)
        parts.append(("retainedSeriesIds", (None, text)))
    parts.extend(extra)
    headers = {"X-DicomVision-Workspace-Id": workspace}
    if revision is not None:
        headers["X-DicomVision-Registration"] = f"viewer:{sequence}:{revision}"
    client = TestClient(fastapi_app, headers=headers)
    response = client.post("/api/v1/dicom/upload", files=parts)
    assert response.status_code == expected, response.text[:200]
    return response.json()


def initial(files, **kwargs):
    result = upload(files, **kwargs)
    uid = dcmread(files[-1]).SeriesInstanceUID
    row = next(s for s in result["seriesList"] if s["seriesInstanceUid"] == uid)
    return row["seriesId"], result["registrationRevision"]


def registered(sid, workspace="owner"):
    return series_registry.get(sid, workspace_id=workspace)


@pytest.mark.parametrize("selection", [[-3], [-2], [-1], [-1, -3]])
@pytest.mark.parametrize("prefix", ["", "folder/"])
def test_exact_subset_stays_complete(files, selection, prefix):
    sid, revision = initial(files, prefix=prefix)
    old = registered(sid)
    original = [i.path for i in old.instances]
    root = dicom_upload_service._upload_root
    dirs = {p for p in root.iterdir() if p.is_dir()}
    response = upload([files[i] for i in selection], retained=[sid], revision=revision,
                      sequence=2, prefix=prefix)
    assert registered(sid) is old
    assert response["seriesId"] == sid
    assert response["seriesList"][0]["seriesId"] == sid
    assert response["registrationRevision"] != revision
    assert not response["changedSeriesIds"]
    assert not response["retiredMaskSeriesIds"]
    assert original == [i.path for i in registered(sid).instances]
    assert [p.read_bytes() for p in original] == [p.read_bytes() for p in files[-3:]]
    assert {p for p in root.iterdir() if p.is_dir()} == dirs
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": "owner"})
    manifest = client.post("/api/v1/dicom/fourD/phases", json={"seriesId": sid}).json()
    assert manifest["viewCapability"]["supported"]
    phases = manifest["fourDPhases"]
    assert len(phases) == 3
    for p in phases:
        response = client.post("/api/v1/view/create", json={
            "seriesId": p["seriesId"], "viewType": "AX", "fourDSourceSeriesId": sid,
            "expectedStablePhaseKey": p["stablePhaseKey"],
        })
        assert response.status_code == 200, response.text[:100]


@pytest.mark.parametrize("retained", [None, [], [str(uuid4())]])
def test_legacy_or_removed_series_obeys_explicit_selection(files, retained):
    sid, revision = initial(files)
    result = upload(files[-1:], retained=retained, revision=revision, sequence=2)
    assert result["seriesId"] == sid
    assert sid in result["retiredMaskSeriesIds"]
    assert len(registered(sid).instances) == 1


@pytest.mark.parametrize("bad", [pytest.param("[]\n" + " " * 65536, id="byte-limit"),
                                 "", "not-json", "{}", "null", "[true]", ["hidden.invalid"],
                                 [str(uuid4())] * 1025])
def test_hint_is_a_bounded_uuid_array(files, bad):
    result = upload(files[-1:], retained=bad, expected=422)
    assert "hidden.invalid" not in json.dumps(result)
    assert not series_registry.list_all("owner")


@pytest.mark.parametrize("stale", [
    "lost", "zero", "newer", "cleared", "foreign", "modified", "deleted", "selected", "lease",
])
def test_stale_reselection_cannot_revive_prior_siblings(files, stale):
    sid, revision = initial(files)
    old = registered(sid)
    path = old.instances[0].path
    workspace = "owner"
    if stale == "lost":
        revision = None
    if stale == "zero":
        revision = "0"
    if stale == "newer":
        upload(files[-2:], revision=revision, sequence=2)
    if stale == "cleared":
        series_registry.clear(workspace_id=workspace)
    if stale == "foreign":
        workspace = "other"
    if stale == "modified":
        path.write_bytes(files[0].read_bytes())
    if stale == "deleted":
        path.unlink()
    if stale == "selected":
        old.instances[-1].path.write_bytes(files[1].read_bytes())
    if stale == "lease":
        old.source_lease.close()
    upload(files[-1:], retained=[sid], sequence=3, revision=revision, workspace=workspace, expected=409)
    if stale in {"cleared", "foreign"}:
        assert not series_registry.list_all(workspace)
    elif stale == "newer":
        assert len(registered(sid).instances) == 2
    else:
        assert registered(sid) is old


def test_hint_is_single_and_does_not_reduce_file_or_path_limit(files, monkeypatch):
    sid, revision = initial(files)
    upload(files[-1:], retained=[sid], revision=revision, sequence=2, expected=422,
           extra=(("retainedSeriesIds", (None, "[]")),))
    monkeypatch.setattr(dicom, "get_settings", lambda: SimpleNamespace(web_upload_max_files=1))
    upload(files[-1:], retained=[sid], revision=revision, sequence=2, expected=413,
           extra=(("relativePaths", (None, "extra.dcm")),))
    upload(files[-1:], retained=[sid], revision=revision, sequence=2)
    assert len(registered(sid).instances) == 3


def test_subset_retains_original_lease_when_another_series_is_new(files):
    sid, revision = initial(files[-3:])
    old = registered(sid)
    response = upload([files[-1], *files[:3]], retained=[sid], revision=revision, sequence=2)
    assert registered(sid) is old
    other, = [s for s in series_registry.list_all("owner") if s.series_id != sid]
    assert other.source_lease is not old.source_lease
    assert {s["seriesId"] for s in response["seriesList"]} == {sid, other.series_id}
    assert all(i.path.exists() for row in (other, old) for i in row.instances)
    assert len(other.instances) == len(old.instances) == 3


@pytest.mark.parametrize("alternate", ["filename", "folder", "archive", "full", "local"])
def test_other_selection_does_not_reuse_the_registered_files(files, alternate, tmp_path):
    if alternate == "local":
        response = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": "owner"}).post(
            "/api/v1/dicom/loadFolder", json={"folderPath": str(files[-1].parent)},
            headers={"X-DicomVision-Registration": "viewer:1:0"},
        )
        revision = response.json()["registrationRevision"]
        sid = next(s.series_id for s in series_registry.list_all("owner")
                   if s.series_instance_uid == dcmread(files[-1]).SeriesInstanceUID)
    else:
        sid, revision = initial(files)
    old = registered(sid)
    chosen = files[-1:]
    if alternate == "full":
        chosen = files[-3:]
    if alternate == "filename":
        chosen = [files[-1].rename(tmp_path / "renamed.dcm")]
    if alternate == "archive":
        archive = tmp_path / "input.zip"
        with ZipFile(archive, "w") as z:
            z.write(files[-1], files[-1].name)
        chosen = [archive]
    result = upload(chosen, retained=[sid], revision=revision, sequence=2,
                    prefix="other/" if alternate == "folder" else "")
    latest = registered(result["seriesId"])
    assert latest is not old
    assert len(latest.instances) == len(chosen)
    if alternate in {"archive", "folder"}:
        assert registered(sid) is old


def test_changed_sop_bytes_keep_the_conflict_and_never_reuse_a_subset(files):
    sid, revision = initial(files)
    old = registered(sid)
    ds = dcmread(files[-1])
    uid = ds.SOPInstanceUID
    ds.PixelData = bytes(len(ds.PixelData))
    ds.save_as(files[-1], enforce_file_format=True)
    result = upload(files[-1:], retained=[sid], revision=revision, sequence=2)
    other = registered(result["seriesId"])
    assert other.series_id != sid
    assert uid in old.ambiguous_sop_instance_uids
    assert uid in other.ambiguous_sop_instance_uids
    assert len(registered(sid).instances) == 3
    assert len(other.instances) == 1
    upload(files[-2:-1], retained=[sid], revision=revision, sequence=3, expected=409)
    assert uid in registered(sid).ambiguous_sop_instance_uids


def test_removed_then_reuploaded_file_cannot_be_promoted_by_late_hint(files):
    sid, revision = initial(files)
    upload(files[-1:], retained=[], revision=revision, sequence=3)
    upload(files[-2:-1], retained=[sid], revision=revision, sequence=2, expected=409)
    assert [i.path.name for i in registered(sid).instances] == [files[-1].name]


def test_retained_upload_keeps_warm_source_and_mask_history(files, tmp_path, monkeypatch):
    store = store_module.SegmentationStore()
    monkeypatch.setattr(store_module, "segmentation_store", store)
    root = tmp_path / "study"
    data = np.arange(120).reshape(4, 5, 6)
    write_ct_series(root, data)
    sources = sorted(root.glob("*.dcm"))
    sid, revision = initial(sources)
    volume = viewer_service._get_series_volume(registered(sid))
    np.testing.assert_array_equal(volume, data)
    snapshot = capture_source(registered(sid), phase_id=None)
    _publish(store, snapshot, _mask(snapshot))
    masks = store.list(snapshot.key)
    before = store.history_info("owner")
    upload(sources[1:2], retained=[sid], revision=revision, sequence=2)
    assert viewer_service._get_series_volume(registered(sid)) is volume
    assert store.list(snapshot.key) is masks
    assert store.history_info("owner") == before
    store.release("owner")


def conflicting_uploads(files, tmp_path):
    sid, revision = initial(files)
    copy = tmp_path / files[-1].name
    ds = dcmread(files[-1])
    ds.PixelData = bytes(len(ds.PixelData))
    ds.save_as(copy, enforce_file_format=True)
    bad = upload([copy], retained=[sid], revision=revision, sequence=2)
    other = bad["seriesId"]
    assert other != sid
    assert registered(sid).ambiguous_sop_instance_uids == {ds.SOPInstanceUID}
    assert registered(other).ambiguous_sop_instance_uids == {ds.SOPInstanceUID}
    return sid, other, copy, bad["registrationRevision"]


def current_sources():
    return {
        s.series_id: (id(s), frozenset(s.ambiguous_sop_instance_uids),
                      [(i.path, i.path.read_bytes()) for i in s.instances])
        for s in series_registry.list_all("owner")
    }


@pytest.mark.parametrize("mode", [
    "middle", "last", "old", "empty", "both", "no-cursor", "name", "digest", "larger", "mixed",
])
def test_another_selection_cannot_overwrite_conflict_evidence(files, tmp_path, mode):
    sid, other, _, revision = conflicting_uploads(files, tmp_path)
    before = current_sources()
    selected = files[-2:-1]
    if mode == "last":
        selected = files[-1:]
    if mode == "name":
        selected = [*files[-3:-1], files[-1].rename(tmp_path / "renamed.dcm")]
    if mode == "digest":
        ds = dcmread(files[-2])
        ds.PixelData = bytes(len(ds.PixelData))
        ds.save_as(files[-2], enforce_file_format=True)
        selected = files[-3:]
    if mode == "larger":
        extra = tmp_path / "extra.dcm"
        ds = dcmread(files[-1])
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = "1.2.840.101.50.18"
        ds.save_as(extra, enforce_file_format=True)
        selected = [*files[-3:], extra]
    if mode == "mixed":
        selected = [*files[:3], files[-2]]
    if mode == "no-cursor":
        revision = None
    keep = {"old": None, "no-cursor": None, "empty": [], "both": [sid, other]}.get(mode, [sid])
    response = upload(selected, retained=keep, revision=revision, sequence=3, expected=409)
    assert response["detail"] == {"code": "upload-source-conflict"}
    assert current_sources() == before
    assert len([p for p in dicom_upload_service._upload_root.iterdir() if p.is_dir()]) == 2


@pytest.mark.parametrize("original", [True, False])
def test_exact_full_reselection_returns_the_matching_conflicted_entry(files, tmp_path, original):
    sid, other, copy, revision = conflicting_uploads(files, tmp_path)
    before = current_sources()
    result = upload(files[-3:][::-1] if original else [copy], retained=[sid], revision=revision, sequence=3)
    assert result["seriesId"] == (sid if original else other)
    assert not result["changedSeriesIds"] and not result["retiredMaskSeriesIds"]
    assert current_sources() == before
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": "owner"})
    view = client.post("/api/v1/view/create", json={"seriesId": result["seriesId"], "viewType": "Stack"})
    assert view.status_code == 200
    token = view.json()["viewId"]
    size = client.post("/api/v1/view/setSize", json={
        "viewId": token, "opType": "setSize", "size": {"width": 320, "height": 240}, "imageFormat": "png",
    })
    assert size.status_code == 200, size.text[:200]
    for index, path in enumerate(files[-3:] if original else [copy]):
        response = client.post("/api/v1/view/slice", json={"viewId": token, "sliceIndex": index})
        assert response.status_code == 200, response.text[:200]
        offset = 4 + int.from_bytes(response.content[:4], "little")
        header = json.loads(response.content[4:offset])
        if path.name == files[-1].name:
            assert not header["metadata"].get("supportsSourceGeometryExport")
        assert response.content[offset:] == dcmread(path).pixel_array.astype("<f4").tobytes()


def test_conflict_does_not_follow_selected_files_into_an_independent_workspace(files, tmp_path):
    conflicting_uploads(files, tmp_path)
    before = current_sources()
    sid, _ = initial(files, workspace="clean")
    assert len(registered(sid, "clean").instances) == 3
    assert not registered(sid, "clean").ambiguous_sop_instance_uids
    assert current_sources() == before
