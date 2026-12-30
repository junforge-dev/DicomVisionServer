"""When a scan adds images, keep the same original image or physical MPR point."""
from io import BytesIO

from fastapi import HTTPException
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from pydicom import dcmread
from pydicom.uid import generate_uid
import pytest

from app.main import fastapi_app
from app.schemas.slice import SliceRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice, sample_view
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series
from tests.test_drawing_registration import export
from tests.test_interleaved_unclassified import register, without_modality
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_mpr_rotation import operate as rotate_model
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import apply, drawing, opened, present
from tests.test_scalar_domains import series_with


@pytest.fixture
def client():
    _clear_viewer_state()
    yield TestClient(fastapi_app)
    _clear_viewer_state()


def partial(client, root, *, pet=False, reverse=False, tilt=False):
    pixels = np.arange(13, dtype=np.int16)[:, None, None] * 100 + np.zeros((13, 39, 41), np.int16)
    writer = write_pet_bqml_series if pet else write_ct_series
    paths = writer(root, pixels, spacing_zyx_mm=(2, 1, 1)).paths
    if reverse or tilt:
        for i, path in enumerate(paths):
            ds = dcmread(path)
            if reverse:
                ds.ImagePositionPatient[2] = 24 - 2 * i
            if tilt:
                ds.ImagePositionPatient[0] = i * .25
            ds.save_as(path, enforce_file_format=True)
    skipped = {p: p.read_bytes() for p in paths[1::2]}
    for p in skipped:
        p.unlink()
    sid = register(client, root)["seriesId"]

    def complete():
        for p, data in skipped.items():
            p.write_bytes(data)
        assert register(client, root)["seriesId"] == sid

    return sid, complete


@pytest.mark.parametrize("kind", ["Stack", "PET"])
@pytest.mark.parametrize("reverse", [False, True])
def test_current_original_insert_at_front_and_between_files(client, tmp_path, kind, reverse):
    sid, complete = partial(client, tmp_path, pet=kind == "PET", reverse=reverse)
    view, _ = opened(sid, kind)
    view.current_index = 2
    frame = present(view)
    apply(drawing(frame, op="annotation", name="arrow"))
    saved = present(view)
    original = series_registry.get(sid).instances[2].sop_instance_uid
    complete()
    updated = present(view)
    assert updated.slice_info.current == 4
    assert view.current_index == 4
    assert updated.mtf_plane.sop_instance_uid == original
    assert updated.annotations[0].slice_index == 4
    assert export(client, saved, {}, "dicom").status_code == 409
    sc = export(client, updated, {}, "dicom")
    assert sc.status_code == 200
    png = export(client, updated, {}, "png")
    np.testing.assert_array_equal(
        dcmread(BytesIO(sc.content)).pixel_array, np.asarray(Image.open(BytesIO(png.content)).convert("RGB"))
    )


@pytest.mark.parametrize("reverse,tilt", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("first", ["bitmap", "numeric", "scroll", "metadata"])
def test_shared_cursor_tracks_physical_coordinates_after_repair(client, tmp_path, reverse, tilt, first):
    sid, complete = partial(client, tmp_path, reverse=reverse, tilt=tilt)
    ax, _ = opened(sid, "AX")
    others = [create_view(sid, mode) for mode in ("COR", "SAG")]
    for other in others:
        present(other)
    apply(dict(viewId=ax.view_id, opType="scroll", delta=-1))
    before = present(ax)
    center = np.array(before.mpr_plane.cursor_center_world)
    if not tilt:
        assert center[2] == pytest.approx(8)
    assert before.slice_info.current == 2
    complete()
    if first == "numeric":
        request_slice(viewer_service, SliceRequest(viewId=ax.view_id), ax.workspace_id)
    elif first == "metadata":
        metadata = viewer_service.build_mpr_state_update_payload(ax.view_id)
        np.testing.assert_allclose(metadata["mprPlane"]["cursorCenterWorld"], center, atol=1e-6)
        assert metadata["slice_info"]["current"] == 4
    elif first == "scroll":
        apply(dict(viewId=ax.view_id, opType="scroll", delta=1))
        # In the repaired phantom, x = column + (tilt ? .25 : 0) * k,
        # y = row and z = 2 * k. A wheel step is one voxel along the normal.
        x, y, z = before.mpr_plane.normal_world
        step = np.linalg.norm([x - (.125 * z if tilt else 0.), y, z / 2])
        center += np.array([x, y, z]) / step
    else:
        present(others[0])
    for pane in [ax, *others]:
        result = present(pane)
        np.testing.assert_allclose(result.mpr_plane.cursor_center_world, center, atol=1e-6)
        assert pane.view_group.axial_index == (5 if first == "scroll" else 4)
    numeric = request_slice(viewer_service, SliceRequest(viewId=ax.view_id), ax.workspace_id)
    np.testing.assert_allclose(numeric.header.metadata["mprPlane"]["cursorCenterWorld"], center, atol=1e-6)
    assert numeric.header.metadata["slice_info"]["current"] == (5 if first == "scroll" else 4)
    if not tilt:
        values = np.frombuffer(numeric.pixels, dtype="<f4")
        truth = 50 * ((24 - center[2]) if reverse else center[2])
        assert np.unique(values[np.isfinite(values)]) == pytest.approx([truth])
    assert export(client, before, {}, "dicom").status_code == 409
    assert export(client, present(ax), {}, "dicom").status_code == 200


@pytest.mark.parametrize("first", ["bitmap", "numeric", "metadata"])
@pytest.mark.parametrize("axis,step,patient,expected", [
    ("AX", 4, [12, 19, 12], [12, 19, 12]),
    ("SAG", 8, [20, 19, 20], [20, 19, 8]),
])
def test_rescan_bounds_follow_the_patient_after_model_rotation(
    client, tmp_path, first, axis, step, patient, expected,
):
    # Rotate the model 90 degrees around Y at (20, 19, 12). Display z=20
    # then still samples patient z=12, and display x=28 samples z=20.
    pixels = np.broadcast_to(np.arange(13, dtype=np.int16)[:, None, None] * 100, (13, 39, 41))
    paths = write_ct_series(tmp_path, pixels.copy(), spacing_zyx_mm=(2, 1, 1)).paths
    sid = register(client, tmp_path)["seriesId"]
    panes = {name: create_view(sid, name) for name in ("AX", "COR", "SAG")}

    def numeric(pane):
        return request_slice(viewer_service, SliceRequest(viewId=pane.view_id), pane.workspace_id)

    for pane in panes.values():
        pane.width = pane.height = 400
        numeric(pane)
    cor = panes["COR"]
    original = numeric(cor)
    rotate_model(cor, original, "start", 0)
    rotate_model(cor, original, "end", np.pi / 2)
    target = panes[axis]
    apply(dict(viewId=target.view_id, opType="scroll", delta=step))
    assert numeric(target).header.metadata["crosshairPatient"]["center"] == pytest.approx(patient)

    # The replacement covers z=0..14 mm. An unsupported patient point must
    # reset to its central plane, while a supported one stays in place.
    for path in paths[8:]:
        path.unlink()
    assert register(client, tmp_path)["seriesId"] == sid
    if first == "bitmap":
        present(target)
    elif first == "metadata":
        viewer_service.build_mpr_state_update_payload(target.view_id)
    else:
        numeric(target)
    for pane in panes.values():
        assert numeric(pane).header.metadata["crosshairPatient"]["center"] == pytest.approx(expected)


def test_invalid_intermediate_scan_does_not_consume_the_world_anchor(client, tmp_path):
    sid, complete = partial(client, tmp_path)
    ax, _ = opened(sid, "AX")
    apply(dict(viewId=ax.view_id, opType="scroll", delta=-1))
    old = present(ax)
    complete()
    middle = series_registry.get(sid).instances[5].path
    without_modality(middle)
    register(client, tmp_path)
    with pytest.raises(HTTPException) as exc:
        present(ax)
    assert exc.value.status_code == 422
    complete()
    fixed = present(ax)
    assert fixed.mpr_plane.center_world == pytest.approx(old.mpr_plane.center_world)
    assert fixed.slice_info.current == 4


@pytest.mark.parametrize("tag", ["FrameOfReferenceUID", "SeriesInstanceUID", "StudyInstanceUID"])
def test_unrelated_source_does_not_inherit_the_old_center(client, tmp_path, tag):
    sid, complete = partial(client, tmp_path)
    ax, _ = opened(sid, "AX")
    apply(dict(viewId=ax.view_id, opType="scroll", delta=-1))
    assert present(ax).slice_info.current == 2
    complete()
    uid = generate_uid()
    for path in tmp_path.glob("*.dcm"):
        ds = dcmread(path)
        setattr(ds, tag, uid)
        ds.save_as(path, enforce_file_format=True)
    assert register(client, tmp_path)["seriesId"] == sid
    assert present(ax).slice_info.current == 6


@pytest.mark.parametrize("tag", ["PatientID", "IssuerOfPatientID"])
def test_changed_patient_or_issuer_is_a_separate_owner(client, tmp_path, tag):
    sid, complete = partial(client, tmp_path)
    ax, _ = opened(sid, "AX")
    apply(dict(viewId=ax.view_id, opType="scroll", delta=-1))
    old = present(ax)
    complete()
    for path in tmp_path.glob("*.dcm"):
        ds = dcmread(path)
        setattr(ds, tag, "OTHER")
        ds.save_as(path, enforce_file_format=True)
    replacement = register(client, tmp_path)["seriesId"]
    assert replacement != sid
    with pytest.raises(HTTPException) as exc:
        present(ax)
    assert exc.value.status_code == 404
    fresh, frame = opened(replacement, "AX")
    assert frame.slice_info.current == 6 and frame.frame_id != old.frame_id
    assert fresh.view_group is not ax.view_group


@pytest.mark.parametrize("replace_phase", [False, True])
def test_virtual_phase_tracks_only_the_same_acquisition(client, tmp_path, replace_phase):
    pixels = np.arange(26, dtype=np.int16)[:, None, None] + np.zeros((26, 9, 11), np.int16)
    paths = write_ct_series(tmp_path, pixels, spacing_zyx_mm=(2., 1., 1.)).paths
    for i, path in enumerate(paths):
        ds = dcmread(path)
        ds.TemporalPositionIdentifier = 1 + i // 13
        ds.NumberOfTemporalPositions = 2
        ds.ImagePositionPatient[2] = 2 * (i % 13)
        ds.save_as(path, enforce_file_format=True)
    skipped = {p: p.read_bytes() for p in (*paths[1:13:2], *paths[14::2])}
    for p in skipped:
        p.unlink()
    owner = register(client, tmp_path)["seriesId"]
    phases = client.post("/api/v1/dicom/fourD/phases", json={"seriesId": owner}).json()["fourDPhases"]
    phase_id = phases[0]["seriesId"]
    ax, _ = opened(phase_id, "AX")
    apply(dict(viewId=ax.view_id, opType="scroll", delta=-1))
    assert present(ax).slice_info.current == 2
    for path, data in skipped.items():
        path.write_bytes(data)
    if replace_phase:
        for path in paths[:13]:
            ds = dcmread(path)
            ds.TemporalPositionIdentifier = 3
            ds.save_as(path, enforce_file_format=True)
    assert register(client, tmp_path)["seriesId"] == owner
    assert present(ax).slice_info.current == (6 if replace_phase else 4)


@pytest.mark.parametrize("kind", ["AX", "Stack"])
@pytest.mark.parametrize("unit", ["HU", "Bq/ml"])
def test_manual_window_only_survives_same_calibration_domain(client, tmp_path, kind, unit):
    old, _ = series_with(tmp_path, "CBCT", lambda ds, n: None)
    view, _ = opened(old.series_id, kind)
    apply(dict(viewId=view.view_id, opType="window", ww=120, wl=60))
    assert (view.window_width, view.window_center) == (120, 60)
    for item in old.instances:
        ds = dcmread(item.path)
        ds.RescaleType = unit
        ds.RescaleSlope = 3
        ds.WindowWidth, ds.WindowCenter = 256, 1152
        ds.save_as(item.path, enforce_file_format=True)
    assert register(client, tmp_path)["seriesId"] == old.series_id
    expected = (120, 60) if unit == "HU" else (256, 1152)
    result = present(view)
    assert (result.window_info.ww, result.window_info.wl) == expected
    assert (view.window_width, view.window_center) == expected
    assert export(client, result, {}, "png").status_code == 200


@pytest.mark.parametrize("kind", ["AX", "Stack", "PET"])
@pytest.mark.parametrize("numeric", [False, True])
def test_a_queued_render_cannot_mix_an_old_index_and_a_new_scan(client, tmp_path, kind, numeric):
    sid, complete = partial(client, tmp_path, pet=kind == "PET")
    view, _ = opened(sid, kind)
    if kind == "AX":
        apply(dict(viewId=view.view_id, opType="scroll", delta=-1))
    else:
        view.current_index = 2
    old = viewer_service.snapshot_view_by_id_for_render(view.view_id)
    complete()
    assert present(view).slice_info.current == 4
    with pytest.raises(HTTPException) as exc:
        if numeric:
            sample_view(viewer_service, old)
        else:
            viewer_service.render_view_snapshot(old, image_format="png")
    assert exc.value.status_code == 409


def test_rescan_during_encoding_cannot_republish_the_old_image(client, tmp_path, monkeypatch):
    sid, complete = partial(client, tmp_path)
    view, _ = opened(sid, "Stack")
    view.current_index = 2
    snapshot = viewer_service.snapshot_view_by_id_for_render(view.view_id)
    render = viewer_service._render_by_view_type

    def delayed(*args, **kwargs):
        result = render(*args, **kwargs)
        complete()
        return result

    with monkeypatch.context() as local:
        local.setattr(viewer_service, "_render_by_view_type", delayed)
        with pytest.raises(HTTPException) as exc:
            viewer_service.render_view_snapshot(snapshot, image_format="png")
    assert exc.value.status_code == 409
    assert present(view).slice_info.current == 4


@pytest.mark.parametrize("change", ["replace", "extend", "unrelated"])
@pytest.mark.parametrize("first", ["numeric", "metadata"])
def test_patient_segmentation_uses_the_new_voxels_only_in_the_same_frame(client, tmp_path, change, first):
    sid, complete = partial(client, tmp_path)
    ax, _ = opened(sid, "AX")

    def metadata():
        return request_slice(viewer_service, SliceRequest(viewId=ax.view_id), ax.workspace_id).header.metadata

    header = metadata()
    plane = header["mprPlane"]
    box = {**{k: plane[k] for k in ("centerWorld", "rowWorld", "colWorld", "normalWorld")},
           "widthMm": 80, "heightMm": 80, "depthMm": 80, "sourceViewport": "mpr-ax"}
    apply(dict(
        viewId=ax.view_id, opType="mprSegmentation", actionType="end",
        coordinateSpace="patient-lps", expectedMprSamplingRevision=header["mprSamplingRevision"],
        mprSegmentationConfig={"enabled": True, "clientRevision": 5, "thresholdRegions": [
            {"id": "test", "enabled": True, "box": box, "componentMode": "all", "thresholdMode": "absolute",
             "thresholdValue": 711}
        ]}))
    before = metadata()
    stats = before["mprSegmentationConfig"]["thresholdRegions"][0]["stats"]
    assert stats["sampleCount"] == 3 * 39 * 41
    assert stats["valueMean"] == 1000
    if change == "extend":
        complete()
    else:
        frame = generate_uid()
        for item in series_registry.get(sid).instances:
            ds = dcmread(item.path)
            if change == "replace":
                ds.PixelData = np.full((39, 41), 400, dtype="<i2").tobytes()
            else:
                ds.FrameOfReferenceUID = frame
            ds.save_as(item.path, enforce_file_format=True)
        assert register(client, tmp_path)["seriesId"] == sid
    if first == "metadata":
        event = viewer_service.build_mpr_state_update_payload(ax.view_id)
        regions = event["mprSegmentationConfig"]["thresholdRegions"]
        if change == "unrelated":
            assert not regions
        else:
            assert regions[0]["stats"]["sampleCount"] == (5 * 39 * 41 if change == "extend" else 0)
    after = metadata()
    assert after["mprSamplingRevision"] > before["mprSamplingRevision"]
    regions = after["mprSegmentationConfig"]["thresholdRegions"]
    if change == "unrelated":
        assert not regions
    else:
        expected = 5 * 39 * 41 if change == "extend" else 0
        assert regions[0]["stats"]["sampleCount"] == expected
        assert present(ax).mpr_segmentation_config.threshold_regions[0].stats.sample_count == expected
