from dataclasses import replace

import numpy as np
from fastapi.testclient import TestClient
from pydicom.uid import generate_uid

from app.schemas.slice import SliceRequest
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewCreateRequest
from app.services.four_d_service import four_d_service
from app.services.series_registry import series_registry
from app.services.segmentation.source import read_source_key
from app.services.slice_service import request_slice
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.test_segmentation_sampling import confirmed, payload_for, request, volume_series
from tests.support.dicom_phantoms import write_ct_series


def publish(record):
    with series_registry.publication_guard(), series_registry._lock:
        series_registry._publish_registration(record)


def test_verified_key_on_published_mask_slice(confirmed, monkeypatch):
    _, ordinary, source, *_ = confirmed
    member = series_registry.get(ordinary.series_id)
    root = replace(member, series_id="root")
    foreign = replace(root, series_id="foreign", workspace_id="other")
    for record in (root, foreign):
        publish(record)
    key = "manifest-key"
    current = key
    calls = []

    def resolve(root_id, member_id, records):
        calls.append((root_id, member_id))
        assert all(record.workspace_id == ordinary.workspace_id for record in records)
        return current if (root_id, member_id) == (root.series_id, member.series_id) else None

    monkeypatch.setattr(four_d_service, "resolve_stable_phase_key", resolve)

    def create(root_id, expected):
        created = view_registry.create(ViewCreateRequest(
            seriesId=member.series_id, viewType="AX", viewGroupKey="numeric",
            fourDSourceSeriesId=root_id, expectedStablePhaseKey=expected), ordinary.workspace_id)
        view = view_registry.get(created.view_id)
        view.width, view.height = 320, 240
        return view

    def sample(view):
        frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        payload = dict(payload_for(confirmed, frame), view_id=view.view_id, mask_ids=[])
        response = request(confirmed, payload)
        assert response.status_code == 200, response.text
        assert response.json()["source_fingerprint"] == source.fingerprint
        return response.json().get("stable_phase_key")

    bound = create("root", key)
    assert sample(bound) == key
    publish(replace(foreign))
    assert sample(bound) == key
    assert len(calls) == 1
    # A render clone may retain the view ID, and a retarget may retain the view object.
    assert view_registry.phase_key_for_sample(replace(bound), member)[1] is None
    with monkeypatch.context() as context:
        context.setattr(bound, "series_id", root.series_id)
        assert view_registry.phase_key_for_sample(bound, root)[1] is None
    for view in (ordinary, create("root", "wrong"), create("foreign", key), create(None, key),
                 create("root", None)):
        assert sample(view) is None
    current = "changed"
    sibling = replace(member, series_id="sibling")
    publish(sibling)
    before = len(calls)
    assert sample(bound) is None
    assert sample(bound) is None
    assert len(calls) == before + 1
    current = key
    publish(replace(sibling))
    assert sample(bound) == key
    # Even if the same manifest key resolves after replacement, the root registration changed.
    publish(replace(root))
    assert sample(bound) is None


def test_virtual_manifest_key_survives_rematerialization_and_is_pinned_at_publication(
        confirmed, tmp_path, monkeypatch):
    mod, ordinary, _, _, _, _, app = confirmed
    workspace = ordinary.workspace_id
    directory = tmp_path / "temporal"
    study, series, reference = (generate_uid() for _ in range(3))
    for phase in (1, 2):
        data = write_ct_series(directory / str(phase), np.full((3, 4, 5), phase), study_uid=study,
                               series_uid=series, frame_of_reference_uid=reference,
                               temporal_position_identifier=phase)
        for path in data.paths:
            path.rename(directory / f"{phase}-{path.name}")
    root = series_registry.load_folder(LoadFolderRequest(folderPath=str(directory)), workspace).series_id
    client = TestClient(app)
    headers = {"X-DicomVision-Workspace-Id": workspace}
    manifest = client.post("/api/v1/dicom/fourD/phases", json={"seriesId": root}, headers=headers).json()
    item = manifest["fourDPhases"][0]
    member, key = item["seriesId"], item["stablePhaseKey"]
    assert key
    created = client.post("/api/v1/view/create", json=dict(seriesId=member, viewType="COR",
                          fourDSourceSeriesId=root, expectedStablePhaseKey=key), headers=headers)
    view = view_registry.get(created.json()["viewId"], workspace)
    view.width, view.height = 320, 240
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), workspace)
    source = read_source_key(series_registry.get(member), phase_id=member)
    payload = dict(payload_for(confirmed, frame), view_id=view.view_id,
                   expected_collection_revision=mod.mask_sampling.store.list(source).revision,
                   expected_source_revision=source.data_revision)
    def republish():
        # Ordinary reads retain the child records. Force the publication path
        # here to exercise the old-view guard during an actual replacement.
        with series_registry.publication_guard(), series_registry._lock:
            series_registry._register_virtual_four_d_phase_series([series_registry.get(root, workspace)])

    republish()
    response = request(confirmed, payload)
    assert response.status_code == 200, response.text
    assert response.json()["stable_phase_key"] == key
    fingerprint = response.json()["source_fingerprint"]

    resolve = four_d_service.resolve_stable_phase_key
    def race(*args):
        result = resolve(*args)
        republish()
        return result

    monkeypatch.setattr(four_d_service, "resolve_stable_phase_key", race)
    republish()
    response = request(confirmed, payload)
    assert response.status_code == 200, response.text
    assert "stable_phase_key" not in response.json()
    assert response.json()["source_fingerprint"] == fingerprint


def test_folder_load_invalidates_cached_group_key(confirmed, tmp_path, monkeypatch):
    mod, ordinary, _, _, _, _, _ = confirmed
    workspace = ordinary.workspace_id
    study, reference = generate_uid(), generate_uid()
    directory = tmp_path / "group"

    def write(phase):
        path = directory / str(phase)
        write_ct_series(path, np.full((3, 4, 5), phase), study_uid=study, frame_of_reference_uid=reference,
                        series_description=f"Lung Phase {phase}")
        return path

    write(0)
    write(1)
    root = series_registry.load_folder(LoadFolderRequest(folderPath=str(directory)), workspace).series_id
    manifest = four_d_service.get_four_d_phases(root, series_registry.list_all(workspace))
    item = manifest.four_d_phases[0]
    key = item.stable_phase_key
    assert key
    calls = []
    original = four_d_service.resolve_stable_phase_key

    def counted(*args):
        calls.append(args[:2])
        return original(*args)

    monkeypatch.setattr(four_d_service, "resolve_stable_phase_key", counted)
    created = view_registry.create(ViewCreateRequest(seriesId=item.series_id, viewType="SAG",
                                   fourDSourceSeriesId=root, expectedStablePhaseKey=key), workspace)
    view = view_registry.get(created.view_id, workspace)
    view.width, view.height = 320, 240
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), workspace)
    source = read_source_key(series_registry.get(item.series_id), phase_id=None)
    payload = dict(payload_for(confirmed, frame), view_id=view.view_id, expected_source_revision=source.data_revision,
                   expected_collection_revision=mod.mask_sampling.store.list(source).revision)

    def sample():
        response = request(confirmed, payload)
        assert response.status_code == 200, response.text
        return response.json().get("stable_phase_key")

    assert sample() == sample() == key
    assert len(calls) == 1
    series_registry.load_folder(LoadFolderRequest(folderPath=str(write(2))), workspace)
    assert sample() is None
    assert sample() is None
    assert len(calls) == 2
