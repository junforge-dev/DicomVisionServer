"""A conflicting copy of one phase must not silently redefine the whole cycle."""

from shutil import copyfile

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.main import fastapi_app
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.test_archive_conflicts import altered, local
from tests.test_four_d_mpr_sync import sync
from tests.test_phase_patient_evidence import create_cycle
from tests.test_retained_upload import files, registered, upload  # noqa: F401


@pytest.fixture
def client():
    c = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": "owner"})
    yield c
    c.close()


def manifest(client, sid):
    result = client.post("/api/v1/dicom/fourD/phases", json={
        "seriesId": sid, "includePreviewImages": True, "previewPhaseIndex": 2,
    })
    assert result.status_code == 200
    return result.json()


def ordered_ids(result):
    return [s["seriesId"] for s in sorted(result["seriesList"], key=lambda s: s["seriesDescription"])]


def blocked(capability):
    assert not capability["supported"]
    assert capability["blockedCode"] == "phase-source-conflict"
    assert "conflict" in capability["blockedReason"].lower()


def open_view(client, sid, root=None, key=None, pane="AX", status=200):
    result = client.post("/api/v1/view/create", json={
        "seriesId": sid, "viewType": pane, "fourDSourceSeriesId": root, "expectedStablePhaseKey": key,
    })
    assert result.status_code == status, result.text[:150]
    if status == 422:
        assert "conflict" in result.json()["detail"].lower()
        return
    vid = result.json()["viewId"]
    assert client.post("/api/v1/view/setSize", json={
        "viewId": vid, "opType": "setSize", "size": {"width": 120, "height": 100},
    }).status_code == 200
    return vid


def sample(client, vid):
    return client.post("/api/v1/view/slice", json={"viewId": vid}).status_code


@pytest.mark.parametrize("prefix", ["", "alternate/"])
def test_reupload_does_not_choose_the_last_phase_by_root_or_folder(files, tmp_path, client, prefix):
    first = upload(files)
    ids = ordered_ids(first)
    member = ids[-1]
    ordinary = open_view(client, member)
    phases = manifest(client, ids[0])["fourDPhases"]
    preview = phases[2]["viewportImages"]["mpr-ax"]
    assert client.get(preview).status_code == 200
    active = [open_view(client, p["seriesId"], ids[0], p["stablePhaseKey"]) for p in phases]
    assert [sample(client, vid) for vid in active] == [200] * 3
    queued = viewer_service.snapshot_view_by_id_for_render(active[0], workspace_id="owner")

    replacement = altered(files[-1], tmp_path)
    update = upload([*files[-3:-1], replacement], sequence=2, revision=first["registrationRevision"], prefix=prefix)
    newer = update["seriesId"]
    assert newer not in ids
    assert set(ids) <= set(update["changedSeriesIds"])
    assert set(ordered_ids(update)) == {*ids, newer}
    for row in update["seriesList"]:
        blocked(row["viewCapabilities"]["4d"])
        assert not row["isFourDSeries"] and row["fourDPhaseCount"] == 0 and row["fourDPhases"] == []
        current = manifest(client, row["seriesId"])
        blocked(current["viewCapability"])
        assert not current["isFourDSeries"] and not current["fourDPhases"]
    assert client.get(preview).status_code == 404
    assert [sample(client, vid) for vid in active] == [422] * 3
    blocked_resize = client.post("/api/v1/view/setSize", json={
        "viewId": active[0], "opType": "setSize", "size": {"width": 240, "height": 180},
    })
    assert blocked_resize.status_code == 422
    with pytest.raises(HTTPException) as rejected:
        viewer_service.render_view_snapshot(queued, image_format="png")
    assert rejected.value.status_code == 422
    root_view, second_view, _ = [view_registry.get(vid, "owner") for vid in active]
    with pytest.raises(HTTPException) as exc:
        sync(root_view, second_view)
    assert exc.value.status_code == 422 and "conflict" in str(exc.value.detail).lower()
    for phase, vid in zip(phases, active):
        old = view_registry.get(vid, "owner")
        assert view_registry.phase_key_for_sample(old, registered(phase["seriesId"]))[1] is None
        for pane in ("AX", "COR", "SAG"):
            open_view(client, phase["seriesId"], ids[0], phase["stablePhaseKey"], pane, 422)
        open_view(client, phase["seriesId"], ids[0], None, status=422)
        assert view_registry.delete(vid, "owner").view_id == vid
    assert sample(client, ordinary) == 200
    for selected in (member, newer):
        assert sample(client, open_view(client, selected)) == 200
        assert sample(client, open_view(client, selected, pane="Stack")) == 200
    clean = upload([*files[:-1], replacement], workspace="separate")
    assert all(s["isFourDSeries"] and s["viewCapabilities"]["4d"]["supported"] for s in clean["seriesList"])


def test_identical_full_duplicate_keeps_browsing(files, client):
    first = upload(files)
    ids = ordered_ids(first)
    second = upload(files[-3:], prefix="copy/", sequence=2, revision=first["registrationRevision"])
    assert second["seriesId"] not in ids
    for sid in [*ids, second["seriesId"]]:
        assert not registered(sid).ambiguous_sop_instance_uids
        assert manifest(client, sid)["viewCapability"]["supported"]


@pytest.mark.parametrize("single", [False, True])
def test_conflict_clears_only_after_corrected_rescan(files, tmp_path, client, single):
    path = tmp_path / "owned"
    create_cycle(path, "", single, count=3)
    paths = sorted(path.glob("*.dcm"))
    first = local(path, "0", 1)
    root = ordered_ids(first)[0]
    cycle = manifest(client, root)["fourDPhases"]
    assert len(cycle) == 3
    keys = [p["stablePhaseKey"] for p in cycle]
    original = altered(paths[-1], tmp_path)
    alias = path / "conflict.dcm"
    copyfile(original, alias)
    update = local(path, first["registrationRevision"], 2)
    blocked(manifest(client, root)["viewCapability"])
    assert root in update["changedSeriesIds"]
    assert not any(r.is_virtual for r in series_registry.list_all("owner"))
    alias.unlink()
    restored = local(path, update["registrationRevision"], 3)
    assert root in restored["changedSeriesIds"]
    new = manifest(client, root)
    assert new["viewCapability"]["supported"]
    assert [p["stablePhaseKey"] for p in new["fourDPhases"]] == keys
    assert sample(client, open_view(client, new["fourDPhases"][1]["seriesId"], root, keys[1])) == 200


def test_conflict_uploaded_alongside_a_live_virtual_cycle_retires_only_its_phases(files, tmp_path, client):
    unrelated = upload(files)
    other_ids = ordered_ids(unrelated)
    tree = tmp_path / "temporal"
    create_cycle(tree, "", True, count=3)
    paths = sorted(tree.glob("*.dcm"))
    original = upload(paths, sequence=2, revision=unrelated["registrationRevision"])
    root = original["seriesId"]
    phases = manifest(client, root)["fourDPhases"]
    virtual = {p["seriesId"] for p in phases}
    assert len(virtual) == 3 and root not in virtual
    first = phases[0]
    vid = open_view(client, first["seriesId"], root, first["stablePhaseKey"])
    assert sample(client, vid) == 200
    update = upload([altered(paths[-1], tmp_path)], prefix="other/", sequence=3,
                    revision=original["registrationRevision"])
    assert set(update["removedSeriesIds"]) == virtual
    assert virtual <= set(update["retiredMaskSeriesIds"])
    assert root in update["changedSeriesIds"]
    assert set(other_ids).isdisjoint(update["changedSeriesIds"])
    blocked(manifest(client, root)["viewCapability"])
    assert not any(s.series_id in virtual for s in series_registry.list_all("owner"))
    assert sample(client, vid) == 404
    assert view_registry.delete(vid, "owner").view_id == vid
    assert sample(client, open_view(client, root, pane="Stack")) == 200
    assert manifest(client, other_ids[0])["viewCapability"]["supported"]
