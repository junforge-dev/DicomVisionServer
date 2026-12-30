import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewCreateRequest, ViewOperationRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.view_registry import view_registry
from app.services.viewer_fusion import build_ct_axial_plane
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import CT_PATIENT_ID, write_ct_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state


@pytest.fixture
def fusion(tmp_path, monkeypatch):
    _clear_viewer_state()
    write_ct_series(tmp_path / "ct", np.full((5, 6, 8), 300), spacing_zyx_mm=(2, 3, 1))
    write_pet_bqml_series(tmp_path / "pet", np.full((5, 6, 8), 5000), patient_id=CT_PATIENT_ID)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    ids = {series.modality: series.series_id for series in loaded.series_list}
    created = view_registry.create(ViewCreateRequest(seriesId=ids["CT"], secondarySeriesId=ids["PT"],
        viewType="FusionOverlayAxial", viewGroupKey="numeric-gesture"))
    view = view_registry.get(created.view_id)
    view.width, view.height = 500, 400
    request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    _, ct_series, _ = viewer_service._resolve_fusion_group_series(view)
    volume = viewer_service._get_series_volume(ct_series)
    geometry = viewer_service._get_series_volume_geometry(ct_series, volume.shape)
    plane = build_ct_axial_plane(geometry, volume.shape, view.view_group.fusion_axial_index)
    for method in ("_map_fusion_registration_canvas_delta_to_plane_mm", "_map_fusion_registration_canvas_point_to_plane_mm",
                   "_prime_fusion_registration_preview_cache"):
        monkeypatch.setattr(viewer_service, method, lambda *a, **k: pytest.fail("Numeric gesture used legacy canvas geometry"))
    yield view, plane
    viewer_service._fusion_patient_drags.clear()
    _clear_viewer_state()


def operation(view, revision, action, point, anchor, pivot, sub_op="translate", interaction="gesture"):
    return ViewOperationRequest(viewId=view.view_id, opType="fusionRegistration", subOpType=sub_op,
        actionType=action, coordinateSpace="patient-lps", expectedFusionRevision=revision, interactionId=interaction,
        patientPoint=point.tolist(), patientAnchor=anchor.tolist(), patientPivot=pivot.tolist(),
        x=9000, y=-5000, pivotX=7000, pivotY=10000, rotationDeltaDegrees=-123)


@pytest.mark.parametrize("zoom,rotation", [(1, 0), (12, 90), (.1, -37)])
def test_patient_translation_is_independent_of_server_canvas_and_has_zero_delta_identity(fusion, zoom, rotation):
    view, plane = fusion
    view.zoom, view.rotation_degrees, view.offset_x, view.offset_y = zoom, rotation, 500, -300
    revision = view.view_group.fusion_revision
    anchor = plane.center_world + plane.col_world * 4 + plane.row_world * 3
    pivot = plane.center_world
    viewer_service.handle_view_operation(operation(view, revision, "start", anchor, anchor, pivot), defer_render=True)
    viewer_service.handle_view_operation(operation(view, revision, "move", anchor, anchor, pivot), defer_render=True)
    registration = view.view_group.fusion_registration
    assert registration.translate_row_mm == 0
    assert registration.translate_col_mm == 0
    moved = anchor + plane.col_world * 7 - plane.row_world * 11
    viewer_service.handle_view_operation(operation(view, revision, "move", moved, anchor, pivot), defer_render=True)
    viewer_service.handle_view_operation(operation(view, revision, "end", moved, anchor, pivot), defer_render=True)
    registration = view.view_group.fusion_registration
    assert registration.translate_col_mm == pytest.approx(7)
    assert registration.translate_row_mm == pytest.approx(-11)
    assert registration.rotation_degrees == 0
    with pytest.raises(HTTPException) as exc:
        viewer_service.handle_view_operation(operation(view, revision, "move", anchor, anchor, pivot), defer_render=True)
    assert exc.value.status_code == 409


def test_patient_rotation_uses_physical_pivot_and_points_not_screen_angle(fusion):
    view, plane = fusion
    group = view.view_group
    group.fusion_registration.translate_row_mm = 4
    group.fusion_registration.translate_col_mm = 6
    revision = group.fusion_revision
    pivot = plane.center_world
    anchor = pivot + plane.col_world * 20
    moved = pivot + plane.row_world * 20
    viewer_service.handle_view_operation(operation(view, revision, "start", anchor, anchor, pivot, "rotate"), defer_render=True)
    viewer_service.handle_view_operation(operation(view, revision, "move", moved, anchor, pivot, "rotate"), defer_render=True)
    viewer_service.handle_view_operation(operation(view, revision, "end", moved, anchor, pivot, "rotate"), defer_render=True)
    # For this CT the sampling axis points along +S. The PET image turns
    # clockwise by 90 when its output-to-input sampling angle is -90.
    assert group.fusion_registration.rotation_degrees == pytest.approx(-90)
    assert group.fusion_registration.translate_col_mm == pytest.approx(-4)
    assert group.fusion_registration.translate_row_mm == pytest.approx(6)


def test_patient_rotation_unwraps_and_rejects_changed_geometry(fusion):
    view, plane = fusion
    revision = view.view_group.fusion_revision
    pivot = plane.center_world
    def point(degrees):
        angle = np.deg2rad(degrees)
        return pivot + 20 * (np.cos(angle) * plane.col_world + np.sin(angle) * plane.row_world)
    anchor = point(170)
    viewer_service.handle_view_operation(operation(view, revision, "start", anchor, anchor, pivot, "rotate"), defer_render=True)
    for angle in (179, -179, -160):
        viewer_service.handle_view_operation(operation(view, revision, "move", point(angle), anchor, pivot, "rotate"), defer_render=True)
    assert view.view_group.fusion_registration.rotation_degrees == pytest.approx(-30)
    view.view_group.fusion_revision += 1
    with pytest.raises(HTTPException) as exc:
        viewer_service.handle_view_operation(operation(view, revision, "end", point(-150), anchor, pivot, "rotate"), defer_render=True)
    assert exc.value.status_code == 409
    assert view.view_group.fusion_registration.rotation_degrees == pytest.approx(-30)


def test_patient_registration_rejects_nonfinite_or_stale_start(fusion):
    view, plane = fusion
    anchor = plane.center_world
    revision = view.view_group.fusion_revision
    for expected, point, status in [(revision + 1, anchor, 409), (revision, np.array([np.nan, 0, 0]), 422)]:
        with pytest.raises(HTTPException) as exc:
            viewer_service.handle_view_operation(operation(view, expected, "start", point, anchor, anchor), defer_render=True)
        assert exc.value.status_code == status
    assert view.view_group.group_id not in viewer_service._fusion_patient_drags


@pytest.mark.parametrize("translation_mm", [2, .7, -1.8])
def test_registered_gradient_at_fixed_ct_patient_roi(tmp_path, translation_mm):
    from pydicom.uid import generate_uid
    study, reference = generate_uid(), generate_uid()
    _clear_viewer_state()
    try:
        _, y, x = np.indices((5, 16, 16))
        ct = write_ct_series(tmp_path / "ct", 30 + x + y, spacing_zyx_mm=(2, 2, 2),
                             study_uid=study, frame_of_reference_uid=reference)
        pt = write_pet_bqml_series(tmp_path / "pt", 5000 + 200*x + 40*y, patient_id=CT_PATIENT_ID)
        for path in pt.paths:
            ds = dcmread(path)
            ds.StudyInstanceUID, ds.FrameOfReferenceUID = study, reference
            ds.SeriesType = ["STATIC", "IMAGE"]
            ds.save_as(path, enforce_file_format=True)
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
        ids = {series.modality: series.series_id for series in loaded.series_list}
        view = view_registry.get(view_registry.create(ViewCreateRequest(seriesId=ids["CT"], secondarySeriesId=ids["PT"],
            viewType="FusionOverlayAxial", viewGroupKey="gradient")).view_id)
        view.width, view.height = 500, 400
        def sample():
            return request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        before = sample()
        m = np.asarray(before.header.geometry.pixel_to_patient)
        z = m[2, 3]
        roi = np.array([[x, y, z, 1] for x in (10, 12, 14) for y in (10, 12, 14)])
        def samples(frame, layer):
            g = frame.header.geometry
            x, y = (roi @ np.asarray(g.patient_to_pixel).T)[:, :2].T
            np.testing.assert_allclose([x, y], np.round([x, y]), atol=1e-6)
            data = next(d for d in frame.header.layers if d.key == layer)
            pixels = np.frombuffer(frame.pixels, "<f4", offset=data.byte_offset, count=g.width*g.height)
            return pixels.reshape(g.height, g.width)[np.rint(y).astype(int), np.rint(x).astype(int)]
        pivot = roi[4, :3]
        shift = translation_mm * m[:3, 0] / np.linalg.norm(m[:3, 0])
        revision = view.view_group.fusion_revision
        for phase, point in (("start", pivot), ("end", pivot + shift)):
            viewer_service.handle_view_operation(operation(view, revision, phase, point, pivot, pivot), defer_render=True)
        after = sample()
        for frame, delta in [(before, np.zeros(3)), (after, shift)]:
            np.testing.assert_allclose(samples(frame, "ct"), 30 + (roi[:, 0] + roi[:, 1])/2)
            np.testing.assert_allclose(samples(frame, "pet"), 5000 + 100*(roi[:, 0]-delta[0]) + 20*(roi[:, 1]-delta[1]))
            assert frame.header.metadata["fusionSourceUids"] == {
                "ct": dcmread(ct.paths[0], stop_before_pixels=True).SeriesInstanceUID,
                "pet": dcmread(pt.paths[0], stop_before_pixels=True).SeriesInstanceUID}
    finally:
        _clear_viewer_state()
