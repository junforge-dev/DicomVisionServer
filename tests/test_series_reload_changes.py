from functools import partial
from io import BytesIO

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient
from pydicom.uid import generate_uid

from app.main import fastapi_app
from app.services.series_registry import series_registry
from tests.support.dicom_phantoms import write_ct_series
from tests.test_gsps_import import _create_gsps


def _register(client, path, sequence, revision="0"):
    result = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(path)},
                         headers={"X-DicomVision-Registration": f"viewer:{sequence}:{revision}"})
    assert result.status_code == 200, result.text
    return result.json()


def test_missed_registration_recovers_detached_gsps_without_reloading_other_series(tmp_path):
    from tests.test_patient_authority import _qualify, A, B

    owner = "retry-standalone-gsps"
    load = partial(_register, TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": owner}))

    try:
        paths = write_ct_series(tmp_path / "image", np.ones((3, 5, 6))).paths
        source = [_qualify(path, A) for path in paths]
        doc = paths[0].parent / "state.dcm"
        _create_gsps(doc, source[0])
        other = write_ct_series(tmp_path / "other", np.ones((2, 5, 6))).paths[0]
        first = load(paths[0].parent, 1)
        image_id = first["seriesId"]
        assert series_registry.get(image_id, owner).presentation_states_by_sop_uid
        before = load(other, 2, first["registrationRevision"])
        assert not before.get("registrationRecovery")
        applied = before["registrationRevision"]
        _qualify(doc, B)
        lost = load(doc, 3, applied)
        assert lost["changedSeriesIds"] == [image_id]
        assert not series_registry.get(image_id, owner).presentation_states_by_sop_uid
        # The client never received this response. Repeating the import alone has no new delta.
        retry = load(doc, 4, applied)
        assert retry["changedSeriesIds"] == [image_id]
        assert image_id not in retry["retiredMaskSeriesIds"]
        recovery = retry["registrationRecovery"]
        assert set(recovery["activeSeriesIds"]) == {image_id, before["seriesId"], retry["seriesId"]}
        assert [(s["seriesId"], s["instanceCount"]) for s in recovery["seriesList"]] == [(image_id, 3)]
        assert retry["seriesId"] == lost["seriesId"]
        repeat = load(doc, 5, retry["registrationRevision"])
        assert not repeat["changedSeriesIds"] and not repeat.get("registrationRecovery")

        # Losing the reverse change must also retire the prior unattached document's tag tab.
        _qualify(doc, A)
        load(doc, 6, repeat["registrationRevision"])
        attached = load(doc, 7, repeat["registrationRevision"])
        assert retry["seriesId"] not in attached["registrationRecovery"]["activeSeriesIds"]
        assert image_id in attached["changedSeriesIds"]
    finally:
        series_registry.clear(owner)


def test_missed_registration_before_first_acknowledgement_and_shared_import_paths(tmp_path, monkeypatch):
    from app.api.routes import dicom as routes
    from app.services.dicom_upload_service import DicomUploadService

    owner = "retry-unacknowledged"
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": owner})
    monkeypatch.setattr(routes, "dicom_upload_service", DicomUploadService(upload_root=tmp_path / "files"))
    path = write_ct_series(tmp_path / "image", np.ones((1, 4, 5))).paths[0]
    doc = tmp_path / "state.dcm"
    _create_gsps(doc, pydicom.dcmread(path))
    folder = "/api/v1/dicom/loadFolder"
    try:
        # A previous registration through another entry point, e.g. a PACS download.
        legacy = client.post(folder, json={"folderPath": str(path)}).json()
        assert "registrationRevision" not in legacy and "registrationRecovery" not in legacy
        image = legacy["seriesId"]
        assert _register(client, doc, 1)["changedSeriesIds"] == [image]
        monkeypatch.setattr(routes, "_resolve_sample_dicom_path", lambda: str(doc))
        sample = client.post("/api/v1/dicom/loadSample", headers={"X-DicomVision-Registration": "viewer:2:0"}).json()
        assert sample["changedSeriesIds"] == [image]
        revision = sample["registrationRevision"]
        # An identical image rescan retires mask state only. A separate new series must
        # not be treated as a replacement if the caller has since opened it for editing.
        rescan = client.post(folder, json={"folderPath": str(path)})
        assert rescan.json()["retiredMaskSeriesIds"] == [image]
        other = write_ct_series(tmp_path / "other", np.zeros((1, 4, 5))).paths[0]
        added = client.post(folder, json={"folderPath": str(other)}).json()
        upload = write_ct_series(tmp_path / "upload", np.zeros((1, 4, 5))).paths[0]
        result = client.post("/api/v1/dicom/upload", files={"files": ("i.dcm", upload.read_bytes())},
                             headers={"X-DicomVision-Registration": f"viewer:3:{revision}"}).json()
        assert image in result["retiredMaskSeriesIds"]
        assert not result["changedSeriesIds"]
        assert not result["registrationRecovery"]["seriesList"]
        assert added["seriesId"] in result["registrationRecovery"]["activeSeriesIds"]
    finally:
        series_registry.clear(owner)


def test_registration_order_and_recovery_are_scoped_to_one_live_workspace(tmp_path):
    owners = ("retry-owner", "retry-independent")
    path = write_ct_series(tmp_path, np.ones((1, 4, 5))).paths[0]
    client = TestClient(fastapi_app)

    def load(owner, sequence, revision="0"):
        return client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(path)}, headers={
            "X-DicomVision-Workspace-Id": owner, "X-DicomVision-Registration": f"viewer:{sequence}:{revision}"})

    try:
        previous = load(owners[0], 3).json()
        old = series_registry.get(previous["seriesId"], owners[0])
        assert load(owners[0], 2).status_code == 409
        assert series_registry.get(old.series_id, owners[0]) is old
        revision = previous["registrationRevision"]
        other = load(owners[1], 2, revision).json()
        assert other["registrationRevision"] != revision
        assert old.series_id not in other["registrationRecovery"]["activeSeriesIds"]
        assert load(owners[0], 4, revision).json().get("registrationRecovery") is None
        series_registry.clear(owners[0])
        reopened = load(owners[0], 1, revision).json()
        assert reopened["registrationRevision"] != revision
        assert old.series_id not in reopened["registrationRecovery"]["activeSeriesIds"]
        assert not load(owners[1], 3, other["registrationRevision"]).json().get("registrationRecovery")
    finally:
        for owner in owners:
            series_registry.clear(owner)


def test_missed_registration_invalidates_a_reappearing_tag_under_its_existing_id(tmp_path):
    owner = "retry-reappearing-tag"
    load = partial(_register, TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": owner}))
    image = write_ct_series(tmp_path, np.ones((1, 4, 5))).paths[0]
    doc = tmp_path / "state.dcm"
    _create_gsps(doc, pydicom.dcmread(image))

    try:
        first = load(doc, 1)
        tag_id = first["seriesId"]
        revision = first["registrationRevision"]
        hidden = load(image, 2, revision)
        assert hidden["removedSeriesIds"] == [tag_id]
        # The hidden state was never seen by the viewer. Its tag tab is still open.
        state = pydicom.dcmread(doc)
        state.ReferencedSeriesSequence[0].SeriesInstanceUID = generate_uid()
        state.save_as(doc, enforce_file_format=True)
        visible = load(doc, 3, revision)
        assert visible["seriesId"] == tag_id
        assert tag_id in visible["changedSeriesIds"]
        assert tag_id not in load(doc, 4, visible["registrationRevision"])["changedSeriesIds"]
    finally:
        series_registry.clear(owner)


@pytest.mark.parametrize("conflict", ["PatientID", "IssuerOfPatientID", "StudyInstanceUID", "Modality"])
def test_reused_series_uid_does_not_mix_cases_or_replace_another_selection(tmp_path, conflict):
    from app.schemas.dicom import LoadFolderRequest
    from app.services.series_registry import SeriesRegistry

    paths = write_ct_series(tmp_path, np.arange(36).reshape(3, 3, 4)).paths
    ds = pydicom.dcmread(paths[-1])
    setattr(ds, conflict, generate_uid() if conflict == "StudyInstanceUID" else "OTHER")
    ds.save_as(paths[-1], enforce_file_format=True)
    expected = {frozenset(paths[:2]), frozenset(paths[2:])}
    for selection in ((tmp_path,), (paths[0], paths[2], paths[1])):
        registry = SeriesRegistry()
        for target in selection:
            registry.load_folder(LoadFolderRequest(folderPath=str(target)))
        actual = {frozenset(i.path for i in s.instances) for s in registry.list_all()}
        assert actual == expected


def test_single_file_import_keeps_only_selected_current_siblings_and_folder_refresh_replaces(tmp_path):
    from app.schemas.dicom import LoadFolderRequest
    from app.services.series_registry import SeriesRegistry

    registry = SeriesRegistry()
    paths = write_ct_series(tmp_path, np.arange(5 * 12).reshape(5, 3, 4)).paths

    def select(path, owner="desktop"):
        result = registry.load_folder(LoadFolderRequest(folderPath=str(path)), workspace_id=owner)
        return result, {i.path for i in registry.get(result.series_id, owner).instances}

    first, _ = select(paths[2])
    second, selected = select(paths[0])
    assert selected == {paths[0], paths[2]}
    assert second.changed_series_ids == [first.series_id]
    again, selected = select(paths[2])
    assert selected == {paths[0], paths[2]} and not again.changed_series_ids
    assert select(paths[1], "other")[1] == {paths[1]}
    paths[0].unlink()
    replacement = pydicom.dcmread(paths[2])
    replacement.PatientID = "NOT-SELECTED"
    replacement.save_as(paths[2], enforce_file_format=True)
    assert select(paths[3])[1] == {paths[3]}
    paths[2].unlink()
    assert select(tmp_path)[1] == {paths[1], paths[3], paths[4]}
    paths[3].unlink()
    assert select(tmp_path)[1] == {paths[1], paths[4]}


def test_single_file_import_keeps_conflicting_sops_and_collapses_identical_copies(tmp_path):
    from shutil import copyfile
    from app.schemas.dicom import LoadFolderRequest
    from app.services.series_registry import SeriesRegistry

    registry = SeriesRegistry()
    def select(path):
        result = registry.load_folder(LoadFolderRequest(folderPath=str(path)), workspace_id="desktop")
        return registry.get(result.series_id, "desktop")

    first, second = write_ct_series(tmp_path, np.ones((2, 3, 4))).paths
    copy = tmp_path / "duplicate.dcm"
    copyfile(first, copy)
    select(first)
    select(second)
    same = select(copy)
    assert len(same.instances) == 2 and not same.ambiguous_sop_instance_uids
    changed = pydicom.dcmread(copy)
    changed.PixelData = (changed.pixel_array + 10).astype("<i2").tobytes()
    changed.save_as(copy, enforce_file_format=True)
    conflict = select(copy)
    assert conflict.ambiguous_sop_instance_uids == {changed.SOPInstanceUID}
    assert len(conflict.instances) == 3
    copy.unlink()
    assert not select(tmp_path).ambiguous_sop_instance_uids


@pytest.mark.parametrize("entry", ["loadFolder", "loadSample"])
def test_folder_reload_reports_only_changed_and_removed_registered_ids(tmp_path, monkeypatch, entry):
    from app.api.routes import dicom as dicom_routes

    owner = "reload-changes"
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": owner})

    def load(folder):
        monkeypatch.setattr(dicom_routes, "_resolve_sample_dicom_path", lambda: str(folder))
        payload = {"folderPath": str(folder)} if entry == "loadFolder" else None
        response = client.post(f"/api/v1/dicom/{entry}", json=payload)
        assert response.status_code == 200, response.text
        return response.json()

    first = write_ct_series(tmp_path / "first", np.ones((2, 3, 4), dtype=np.int16))
    second = write_ct_series(tmp_path / "second", np.zeros((2, 3, 4), dtype=np.int16))
    try:
        initial = load(tmp_path)
        ids = {s["seriesInstanceUid"]: s["seriesId"] for s in initial["seriesList"]}
        a, b = (ids[str(pydicom.dcmread(p.paths[0]).SeriesInstanceUID)] for p in (first, second))
        assert initial["changedSeriesIds"] == initial["removedSeriesIds"] == []
        assert initial["retiredMaskSeriesIds"] == []
        # A byte-identical replacement at the same path must preserve viewer state.
        original = first.paths[0].read_bytes()
        first.paths[0].write_bytes(original)
        same = load(tmp_path)
        assert same["changedSeriesIds"] == same["removedSeriesIds"] == []
        assert set(same["retiredMaskSeriesIds"]) == {a, b}
        ds = pydicom.dcmread(first.paths[0])
        ds.PixelData = (ds.pixel_array + 1).astype("<i2").tobytes()
        ds.save_as(first.paths[0], enforce_file_format=True)
        for path in second.paths:
            path.unlink()
        changed = load(tmp_path)
        assert changed["changedSeriesIds"] == [a]
        assert changed["removedSeriesIds"] == [b]
        assert set(changed["retiredMaskSeriesIds"]) == {a, b}
        assert [s["seriesId"] for s in changed["seriesList"]] == [a]
        for path in first.paths:
            path.unlink()
        empty = load(tmp_path)
        assert empty["seriesId"] is None and not empty["seriesList"]
        assert empty["removedSeriesIds"] == [a] and not empty["changedSeriesIds"]
        assert empty["retiredMaskSeriesIds"] == [a]
    finally:
        series_registry.clear(owner)


def test_separately_loaded_gsps_changes_the_image_and_retires_the_document_card(tmp_path, monkeypatch):
    from app.services.segmentation import store as store_module
    from app.services.segmentation.source import capture_source
    from tests.test_segmentation_store import _mask

    owner = "reload-attachments"
    store = store_module.SegmentationStore()
    monkeypatch.setattr(store_module, "segmentation_store", store)
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": owner})
    ct = write_ct_series(tmp_path / "ct", np.ones((2, 3, 4), dtype=np.int16))
    path = tmp_path / "state.dcm"
    _create_gsps(path, pydicom.dcmread(ct.paths[0]))

    def load(target):
        response = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(target)})
        assert response.status_code == 200, response.text
        return response.json()

    try:
        pr = load(path)["seriesId"]
        attached = load(ct.paths[0].parent)
        image = attached["seriesId"]
        assert attached["removedSeriesIds"] == [pr]
        assert not attached["changedSeriesIds"]
        assert attached["retiredMaskSeriesIds"] == []
        source = capture_source(series_registry.get(image, owner), phase_id=None)
        store.publish(source, (_mask(source),), expected_collection_revision=store.list(source.key).revision,
                      idempotency_key="before-reimport")
        old_collection = store.list(source.key)
        history = store.history_info(owner)
        assert old_collection.masks and history["undo_count"] == history["replay_count"] == 1
        same_pr = load(path)
        assert [s["seriesId"] for s in same_pr["seriesList"]] == [image]
        assert same_pr["changedSeriesIds"] == same_pr["removedSeriesIds"] == []
        assert same_pr["retiredMaskSeriesIds"] == [pr]
        assert store.list(source.key) is old_collection
        assert store.history_info(owner) == history
        same_ct = load(ct.paths[0].parent)
        assert same_ct["changedSeriesIds"] == same_ct["removedSeriesIds"] == []
        assert same_ct["retiredMaskSeriesIds"] == [image]
        assert store.list(source.key).masks == ()
        assert store.history_info(owner)["undo_count"] == store.history_info(owner)["replay_count"] == 0
        ds = pydicom.dcmread(path)
        ds.GraphicAnnotationSequence[0].GraphicObjectSequence[0].GraphicData = [1., 2., 3., 4.]
        ds.save_as(path, enforce_file_format=True)
        changed = load(path)
        assert changed["changedSeriesIds"] == [image]
        assert changed["retiredMaskSeriesIds"] == [pr]
        assert [s["seriesId"] for s in changed["seriesList"]] == [image]
    finally:
        series_registry.clear(owner)


def test_individually_selected_gsps_instances_and_empty_document_reload(tmp_path):
    from app.schemas.dicom import LoadFolderRequest
    from app.services.series_registry import SeriesRegistry

    registry = SeriesRegistry()
    def load(path):
        return registry.load_folder(LoadFolderRequest(folderPath=str(path)))

    source = write_ct_series(tmp_path / "ct", np.ones((2, 3, 4)))
    docs = tmp_path / "states"
    docs.mkdir()
    files = [docs / "a.dcm", docs / "b.dcm"]
    series_uid = generate_uid()
    images = [pydicom.dcmread(p) for p in source.paths]
    image_id = load(tmp_path / "ct").series_id
    for path, image in zip(files, images):
        _create_gsps(path, image)
        state = pydicom.dcmread(path)
        state.SeriesInstanceUID = series_uid
        state.save_as(path, enforce_file_format=True)
        assert load(path).changed_series_ids == [image_id]
    assert set(registry.get(image_id).presentation_states_by_sop_uid) == {i.SOPInstanceUID for i in images}
    for path in files:
        path.unlink()
    assert load(docs).changed_series_ids == [image_id]
    assert not registry.get(image_id).presentation_states_by_sop_uid


def test_registered_file_stamp_tracks_windows_change_time_when_stat_is_unchanged(tmp_path, monkeypatch):
    from app.core import source_file
    from isotome_core.source_identity import file_revision

    path = tmp_path / "bytes"
    path.write_bytes(b"data")
    revision = file_revision(path)
    change = 100
    monkeypatch.setattr(source_file, "_WINDOWS", True, raising=False)
    monkeypatch.setattr(source_file, "file_revision", lambda _: revision._replace(change=change), raising=False)
    with path.open("rb") as stream:
        first = source_file.FileStamp.from_path(path)
        assert first == source_file.FileStamp.from_stream(path, stream)
        change = 200
        assert first != source_file.FileStamp.from_path(path)
        assert first != source_file.FileStamp.from_stream(path, stream)


def test_virtual_phase_revisions_and_removals_follow_their_registered_frames(tmp_path):
    owner = "reload-virtual"
    study, series_uid, frame_uid = (generate_uid() for _ in range(3))
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": owner})

    def load():
        result = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)})
        assert result.status_code == 200, result.text
        return result.json()

    for phase in (1, 2):
        data = write_ct_series(tmp_path / str(phase), np.full((2, 3, 4), phase),
                               study_uid=study, series_uid=series_uid, frame_of_reference_uid=frame_uid,
                               temporal_position_identifier=phase)
        for path in data.paths:
            path.rename(tmp_path / f"temporal-{phase}-{path.name}")
    try:
        initial = load()
        parent = initial["seriesId"]
        one, two = (p["seriesId"] for p in initial["seriesList"][0]["fourDPhases"])
        same = load()
        assert not same["changedSeriesIds"]
        assert set(same["retiredMaskSeriesIds"]) == {parent, one, two}
        path = series_registry.get(two, owner).instances[0].path
        source = pydicom.dcmread(path)
        source.PixelData = (source.pixel_array + 10).astype("<i2").tobytes()
        source.save_as(path, enforce_file_format=True)
        changed = load()
        assert set(changed["changedSeriesIds"]) == {parent, two}
        assert not changed["removedSeriesIds"]
        for i in series_registry.get(two, owner).instances:
            i.path.unlink()
        removed = load()
        assert removed["changedSeriesIds"] == [parent]
        assert set(removed["removedSeriesIds"]) == {one, two}
    finally:
        series_registry.clear(owner)


def test_reload_rejects_cached_digest_when_file_changes_during_header_scan(tmp_path, monkeypatch):
    from app.services.series_registry import SeriesRegistry

    owner = "reload-during-scan"
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": owner})
    target = write_ct_series(tmp_path, np.ones((2, 3, 4))).paths[0]
    payload = {"folderPath": str(tmp_path)}
    url = "/api/v1/dicom/loadFolder"
    try:
        sid = client.post(url, json=payload).json()["seriesId"]
        old = series_registry.get(sid, owner)
        read = SeriesRegistry._read_dataset_header

        def replacing_reader(path):
            if path == target:
                ds = pydicom.dcmread(path)
                ds.PixelData = (ds.pixel_array + 1).astype("<i2").tobytes()
                ds.save_as(path, enforce_file_format=True)
            return read(path)

        with monkeypatch.context() as patch:
            patch.setattr(SeriesRegistry, "_read_dataset_header", staticmethod(replacing_reader))
            assert client.post(url, json=payload).status_code == 409
        assert series_registry.get(sid, owner) is old
        assert client.post(url, json=payload).json()["changedSeriesIds"] == [sid]
    finally:
        series_registry.clear(owner)


def test_mutated_duplicate_cannot_be_dropped_during_publication(tmp_path, monkeypatch):
    from shutil import copyfile
    from app.services.series_registry import SeriesRegistry

    owner = "reload-changing-duplicate"
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": owner})
    path = write_ct_series(tmp_path, np.ones((1, 3, 4))).paths[0]
    duplicate = tmp_path / "z-copy.dcm"
    copyfile(path, duplicate)
    payload = {"folderPath": str(tmp_path)}
    url = "/api/v1/dicom/loadFolder"
    try:
        sid = client.post(url, json=payload).json()["seriesId"]
        before = series_registry.get(sid, owner)
        assert len(before.instances) == 1
        scan = SeriesRegistry._collect_grouped_series

        def replacing_scan(*args, **kwargs):
            result = scan(*args, **kwargs)
            ds = pydicom.dcmread(duplicate)
            ds.PixelData = (ds.pixel_array + 1).astype("<i2").tobytes()
            ds.save_as(duplicate, enforce_file_format=True)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(SeriesRegistry, "_collect_grouped_series", replacing_scan)
            assert client.post(url, json=payload).status_code == 409
        assert series_registry.get(sid, owner) is before
        assert client.post(url, json=payload).json()["changedSeriesIds"] == [sid]
        assert len(series_registry.get(sid, owner).ambiguous_sop_instance_uids) == 1
    finally:
        series_registry.clear(owner)


@pytest.mark.parametrize("change", ["removed", "replaced"])
def test_first_resize_rejects_changed_registered_slice_and_recovers_after_reload(tmp_path, change):
    owner = "resize-stale-files"
    client = TestClient(fastapi_app, raise_server_exceptions=False,
                        headers={"X-DicomVision-Workspace-Id": owner})
    paths = write_ct_series(tmp_path, np.arange(36).reshape(3, 3, 4)).paths
    folder = {"folderPath": str(tmp_path)}
    try:
        sid = client.post("/api/v1/dicom/loadFolder", json=folder).json()["seriesId"]
        view = client.post("/api/v1/view/create", json={"seriesId": sid, "viewType": "Stack"}).json()["viewId"]
        payload = {"viewId": view, "opType": "setSize", "size": {"width": 128, "height": 96}}
        if change == "removed":
            paths[-1].unlink()
        else:
            replacement = pydicom.dcmread(paths[-1])
            replacement.PixelData = (replacement.pixel_array + 100).astype("<i2").tobytes()
            replacement.save_as(paths[-1], enforce_file_format=True)
        result = client.post("/api/v1/view/setSize", json=payload)
        assert result.status_code == 409, result.text
        assert str(tmp_path) not in result.text
        assert client.post("/api/v1/dicom/loadFolder", json=folder).json()["changedSeriesIds"] == [sid]
        assert client.post("/api/v1/view/setSize", json=payload).status_code == 200
    finally:
        series_registry.clear(owner)


@pytest.mark.parametrize("entry", ["tags", "modifyTag"])
def test_tag_operations_never_use_a_new_patient_under_the_old_registration(tmp_path, entry):
    owner = "tags-stale-files"
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": owner})
    source = write_ct_series(tmp_path, np.ones((1, 3, 4))).paths[0]
    folder = {"folderPath": str(tmp_path)}
    try:
        sid = client.post("/api/v1/dicom/loadFolder", json=folder).json()["seriesId"]
        payload = {"seriesId": sid, "index": 0}
        original = client.post("/api/v1/dicom/tags", json=payload).json()
        if entry == "modifyTag":
            row = next(t for t in original["items"] if t["keyword"] == "PatientID")
            payload.update(tagPath=row["tagPath"], scope="current", value="TEST-ID")
        ds = pydicom.dcmread(source)
        ds.PatientID = "REPLACED-PATIENT"
        ds.save_as(source, enforce_file_format=True)
        response = client.post(f"/api/v1/dicom/{entry}", json=payload)
        assert response.status_code == 409
        assert "REPLACED-PATIENT" not in response.text
        reloaded = client.post("/api/v1/dicom/loadFolder", json=folder)
        assert reloaded.status_code == 200
        new_id = reloaded.json()["seriesId"]
        assert new_id and new_id != sid and reloaded.json()["removedSeriesIds"] == [sid]
        stale = client.post(f"/api/v1/dicom/{entry}", json=payload)
        assert stale.status_code == 404 and "REPLACED-PATIENT" not in stale.text
        # Only a new selection may access a replacement patient.
        result = client.post(f"/api/v1/dicom/{entry}", json={**payload, "seriesId": new_id})
        assert result.status_code == 200
        if entry == "tags":
            assert result.json()["seriesId"] == new_id
            assert next(t["value"] for t in result.json()["items"] if t["keyword"] == "PatientID") == "REPLACED-PATIENT"
        else:
            assert pydicom.dcmread(BytesIO(result.content)).PatientID == "TEST-ID"
            assert pydicom.dcmread(source).PatientID == "REPLACED-PATIENT"
    finally:
        series_registry.clear(owner)
