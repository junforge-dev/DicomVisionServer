"""A valid cached volume or plane must not outlive its source evidence."""

from io import BytesIO
import json
import struct
from weakref import ref

from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
import numpy as np
from pydicom import dcmread
import pytest

from app.main import fastapi_app
from app.services.series_registry import series_registry
from app.services.viewer import operations
from app.services.viewer_service import viewer_service
from tests.test_interleaved_unclassified import make_series, register, without_modality
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture
def client():
    _clear_viewer_state()
    yield TestClient(fastapi_app)
    _clear_viewer_state()


def unpack(response):
    assert response.status_code == 200, response.text[:200]
    n, = struct.unpack_from("<I", response.content)
    return json.loads(response.content[4:4 + n]), np.frombuffer(response.content[4 + n:], dtype="<f4")


@pytest.mark.parametrize("modality", ["CT", "MR"])
@pytest.mark.parametrize("rescan", ["folder", "file"])
def test_warm_volume_revalidates_late_unclassified_plane_and_recovers(client, tmp_path, modality, rescan):
    first, middle, last = make_series(tmp_path, modality)
    original = middle.read_bytes()
    without_modality(middle)
    register(client, first)
    sid = register(client, last)["seriesId"]
    view = create_view(sid, "AX")
    plane = {"viewId": view.view_id}
    before, _ = unpack(client.post("/api/v1/view/slice", json=plane))
    volume = {"seriesId": sid}
    assert unpack(client.post("/api/v1/view/volume", json=volume))[0]["fullShapeKji"] == [2, 24, 32]
    live = viewer_service.render_view_by_id(view.view_id, image_format="png")
    export = {**plane, "expectedFrameId": live.meta.frame_id}
    response = register(client, middle if rescan == "file" else tmp_path)
    assert sid in response["changedSeriesIds"]
    known = next(s for s in response["seriesList"] if s["seriesId"] == sid)
    assert known["viewCapabilities"]["mpr"]["blockedCode"] == "unclassified-slice"
    # Enumerate every request before asserting to expose independent hot-cache paths.
    statuses = {
        "slice": client.post("/api/v1/view/slice", json=plane).status_code,
        "volume": client.post("/api/v1/view/volume", json=volume).status_code,
        **{fmt: client.post("/api/v1/view/export", json={**export, "exportFormat": fmt}).status_code
           for fmt in ("png", "dicom")},
    }
    assert statuses == {"slice": 422, "volume": 422, "png": 422, "dicom": 422}
    stack = create_view(sid, "Stack")
    assert client.post("/api/v1/view/slice", json={"viewId": stack.view_id}).status_code == 200

    middle.write_bytes(original)
    restored = register(client, tmp_path)
    assert restored["seriesId"] == sid
    current, values = unpack(client.post("/api/v1/view/volume", json=volume))
    assert current["fullShapeKji"] == [3, 24, 32]
    assert current["dataVersion"] != before["dataVersion"]
    np.testing.assert_array_equal(values, np.arange(1, 3 * 24 * 32 + 1))
    after, _ = unpack(client.post("/api/v1/view/slice", json=plane))
    assert after["dataVersion"] == current["dataVersion"]
    assert viewer_service.render_view_by_id(view.view_id, image_format="png").meta.frame_id != live.meta.frame_id


@pytest.mark.parametrize("mode", ["AX", "COR", "SAG"])
def test_same_uid_rescan_rebuilds_live_mpr_and_exports(client, tmp_path, mode):
    paths = make_series(tmp_path)

    def replace_pixels(value):
        for path in paths:
            ds = dcmread(path)
            ds.PixelData = np.full((24, 32), value, dtype="<i2").tobytes()
            ds.save_as(path, enforce_file_format=True)
        return register(client, tmp_path)["seriesId"]

    sid = replace_pixels(-640)
    view = create_view(sid, mode)
    old_source = series_registry.get(sid)
    old = viewer_service.render_view_by_id(view.view_id, image_format="png")
    assert np.asarray(Image.open(BytesIO(old.image_bytes)))[120, 160].max() < 60

    assert replace_pixels(640) == sid
    _, raw = unpack(client.post("/api/v1/view/slice", json={"viewId": view.view_id}))
    assert raw[raw.size // 2] == 640
    current = viewer_service.render_view_by_id(view.view_id, image_format="png")
    assert current.meta.frame_id != old.meta.frame_id
    assert np.asarray(Image.open(BytesIO(current.image_bytes)))[120, 160].min() > 190
    payload = {"viewId": view.view_id, "exportFormat": "dicom"}
    assert client.post("/api/v1/view/export", json={**payload, "expectedFrameId": old.meta.frame_id}).status_code == 409
    result = client.post("/api/v1/view/export", json={**payload, "expectedFrameId": current.meta.frame_id})
    assert result.status_code == 200
    np.testing.assert_array_equal(dcmread(BytesIO(result.content)).pixel_array,
                                  np.asarray(Image.open(BytesIO(current.image_bytes)).convert("RGB")))
    with pytest.raises(HTTPException) as superseded:
        viewer_service._get_series_volume(old_source)
    assert superseded.value.status_code == 409


@pytest.mark.parametrize("warm", [True, False])
def test_registration_during_volume_load_cannot_return_old_pixels(client, tmp_path, warm):
    first, middle, last = make_series(tmp_path)
    without_modality(middle)
    register(client, first)
    sid = register(client, last)["seriesId"]
    series = series_registry.get(sid)
    if warm:
        viewer_service._get_series_volume(series)
    revisions = []

    def register_late_plane(progress):
        if progress.get("loadedCount") and not revisions:
            revisions.append(register(client, middle))

    with pytest.raises(HTTPException) as error:
        viewer_service._get_series_volume(series, progress_callback=register_late_plane)
    assert sid in revisions[0]["changedSeriesIds"]
    assert error.value.status_code == 422


def test_registration_check_is_once_per_revision_and_keeps_cross_workspace_cache(client, tmp_path, monkeypatch):
    first, middle, last = make_series(tmp_path)
    without_modality(middle)
    register(client, first)
    default = register(client, last)["seriesId"]
    for path in (first, last):
        result = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(path)},
                             headers={"X-DicomVision-Workspace-Id": "separate"})
        assert result.status_code == 200
    separate = series_registry.get(result.json()["seriesId"], workspace_id="separate")
    calls = []
    check = operations.get_series_volume_block_reason

    def count(series):
        calls.append(series)
        return check(series)

    monkeypatch.setattr(operations, "get_series_volume_block_reason", count)
    source = series_registry.get(default)
    volume = viewer_service._get_series_volume(source)
    for _ in range(100):
        assert viewer_service._get_series_volume(source) is volume
    assert calls == [source]
    assert viewer_service._get_series_volume(separate) is volume
    register(client, middle)
    with pytest.raises(HTTPException, match="Modality"):
        viewer_service._get_series_volume(source)
    assert viewer_service._get_series_volume(separate) is volume
    assert calls == [source, separate, source]


def test_cached_plane_does_not_own_evicted_volume(client, tmp_path):
    make_series(tmp_path)
    sid = register(client, tmp_path)["seriesId"]
    view = create_view(sid, "AX")
    viewer_service.render_view_by_id(view.view_id, image_format="png")
    source = ref(viewer_service._get_series_volume(series_registry.get(sid)))
    assert source() is not None
    assert viewer_service._mpr_plane_cache
    viewer_service._series_volume_cache.clear()
    assert source() is None


@pytest.mark.parametrize("event", ["manifest", "preview", "rescan"])
def test_virtual_phase_distinguishes_timeline_reads_from_rescans(client, tmp_path, event):
    paths = make_series(tmp_path, count=6)
    for i, path in enumerate(paths):
        ds = dcmread(path)
        ds.TemporalPositionIdentifier = (i // 3) + 1
        ds.NumberOfTemporalPositions = 2
        ds.ImagePositionPatient[2] = (i % 3) * 2
        ds.save_as(path, enforce_file_format=True)
    owner = register(client, tmp_path)["seriesId"]
    manifest = {"seriesId": owner, "includePreviewImages": True, "previewPhaseIndex": 0}
    phases = client.post("/api/v1/dicom/fourD/phases", json=manifest).json()["fourDPhases"]
    sid = phases[0]["seriesId"]
    phase = series_registry.get(sid)
    assert phase.is_virtual and len(phase.instances) == 3
    actual = viewer_service._get_series_volume(phase)
    assert actual[1, 0, 0] == 769
    observed = []

    def reload_during_lookup(progress):
        if event == "preview":
            observed.append(client.get(phases[0]["viewportImages"]["mpr-ax"]).status_code)
        elif event == "manifest":
            observed.append(client.post("/api/v1/dicom/fourD/phases", json=manifest).status_code)
        else:
            changed = dcmread(paths[1])
            changed.PixelData = np.full((24, 32), 1111, dtype="<i2").tobytes()
            changed.save_as(paths[1], enforce_file_format=True)
            register(client, tmp_path)
            observed.append(200)

    if event == "rescan":
        with pytest.raises(HTTPException) as error:
            viewer_service._get_series_volume(phase, progress_callback=reload_during_lookup)
        assert error.value.status_code == 409
        assert viewer_service._get_series_volume(series_registry.get(sid))[1, 0, 0] == 1111
    else:
        assert viewer_service._get_series_volume(phase, progress_callback=reload_during_lookup) is actual
    assert observed == [200]
