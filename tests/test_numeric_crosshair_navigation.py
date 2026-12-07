from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewOperationRequest
from app.services.segmentation.sampling import mask_sampling
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from tests.test_numeric_slice import create_view, volume_series


@pytest.fixture
def scene(volume_series):
    series_id, _ = volume_series
    views = {kind: create_view(series_id, kind) for kind in ('AX', 'COR', 'SAG')}
    frames = {kind: request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
              for kind, view in views.items()}
    frame = frames['COR']
    center = np.asarray(frame.header.metadata['crosshairPatient']['center'])
    matrix = np.asarray(frame.header.geometry.pixel_to_patient)
    return views, frames, center, matrix


def operate(view, action, point, revision, interaction='drag'):
    return viewer_service.handle_view_operation(ViewOperationRequest(
        viewId=view.view_id, opType='crosshair', actionType=action,
        coordinateSpace='patient-lps', patientPoint=point.tolist(),
        expectedMprRevision=revision, interactionId=interaction,
    ), view.workspace_id, defer_render=True)


def assert_conflict(function):
    with pytest.raises(HTTPException) as exc:
        function()
    assert exc.value.status_code == 409


def locate(view, frame, point, **overrides):
    ref = frame.header.metadata['maskPlane']
    values = dict(viewId=view.view_id, opType='crosshair', subOpType='locatePatient',
                  coordinateSpace='patient-lps', patientPoint=point,
                  expectedMprSamplingRevision=ref['geometryRevision'], confirmationId=ref['confirmationId'])
    return viewer_service.handle_view_operation(ViewOperationRequest(**(values | overrides)),
                                                view.workspace_id, defer_render=True)


@pytest.mark.parametrize('rotated', [False, True])
def test_locate_off_plane_preserves_pose_and_refreshes_all_slices(scene, rotated):
    from app.services.mpr import axis_angle_rotation_matrix
    views, _, _, _ = scene
    v = views['AX']
    group = v.view_group
    rotation = axis_angle_rotation_matrix(np.array([0.,1.,0.]), .41) if rotated else np.eye(3)
    viewer_service._set_mpr_model_rotation_matrix(group, rotation, pivot_world=np.array([1.,5.,6.]))
    frame = request_slice(viewer_service, SliceRequest(viewId=v.view_id), v.workspace_id)
    pt = [2.4,3.7,8.2]
    result = locate(v, frame, pt)
    assert set(result.broadcast_view_ids) == {view.view_id for view in views.values()}
    for view in views.values():
        after = request_slice(viewer_service, SliceRequest(viewId=view.view_id), v.workspace_id)
        np.testing.assert_allclose(after.header.metadata['crosshairPatient']['center'],pt,atol=1e-6)
        z = np.asarray(after.header.geometry.patient_to_pixel)[2] @ [*pt,1.]
        assert abs(z) < 1e-6
    np.testing.assert_allclose(viewer_service._get_mpr_model_rotation_matrix(group),rotation)
    assert_conflict(lambda: locate(v, frame, [1,1,1]))


def test_locate_rejects_foreign_plane_outside_volume_and_active_drag(scene):
    views, frames, center, _ = scene
    v, f = views['COR'], frames['COR']
    before = v.view_group.mpr_cursor
    assert_conflict(lambda: locate(v,frames['AX'],[1,1,1]))
    with pytest.raises(HTTPException) as exc:
        locate(v,f,[1e6,1,1])
    assert exc.value.status_code == 422
    with pytest.raises(HTTPException) as exc:
        locate(v,f,None)
    assert exc.value.status_code == 422
    v.view_group._numeric_model_rotation_drag = object()
    assert_conflict(lambda: locate(v,f,[1,1,1]))
    v.view_group._numeric_model_rotation_drag = None
    operate(v,'start',center,f.header.metadata['mprRevision'])
    assert_conflict(lambda: locate(v,f,[1,1,1]))
    assert v.view_group.mpr_cursor == before and v.mpr_crosshair_drag_active


def test_numeric_drag_keeps_origin_revision_until_final_three_plane_confirmation(scene):
    views, frames, center, matrix = scene
    view = views['COR']
    revision = frames['COR'].header.metadata['mprRevision']
    operate(view, 'start', center, revision)
    for step in (1, 2):
        point = center - step * matrix[:3, 0] - matrix[:3, 1]
        result = operate(view, 'move', point, revision)
        assert result.mpr_revision == revision + step
        assert set(result.broadcast_view_ids) == {views['AX'].view_id, views['SAG'].view_id}
    result = operate(view, 'end', point, revision)
    assert set(result.broadcast_view_ids) == {v.view_id for v in views.values()}
    assert result.mpr_revision == revision + 3
    assert not view.mpr_crosshair_drag_active
    assert view.view_group.crosshair_drag_origin_center is None
    assert view.view_group.crosshair_drag_origin_image is None
    access = SimpleNamespace(workspace_id=view.workspace_id)
    for kind, current in views.items():
        old = frames[kind].header.metadata['maskPlane']
        assert_conflict(lambda: mask_sampling._lookup(access, current.view_id, old['geometryRevision'], old['confirmationId']))
        final = request_slice(viewer_service, SliceRequest(viewId=current.view_id), current.workspace_id)
        ref = final.header.metadata['maskPlane']
        assert ref is not None
        assert ref['confirmationId'] != old['confirmationId']
        assert mask_sampling._lookup(access, current.view_id, ref['geometryRevision'], ref['confirmationId'])
    assert_conflict(lambda: operate(view, 'move', point, result.mpr_revision))


@pytest.mark.parametrize('action', ['move', 'end'])
@pytest.mark.parametrize('foreign', ['interaction', 'view'])
def test_foreign_gesture_cannot_move_or_end_active_numeric_drag(scene, action, foreign):
    views, frames, center, matrix = scene
    view = views['COR']
    revision = frames['COR'].header.metadata['mprRevision']
    operate(view, 'start', center, revision)
    cursor = view.view_group.mpr_cursor
    active_viewport = view.view_group.active_viewport
    target = views['AX'] if foreign == 'view' else view
    interaction = 'other-drag' if foreign == 'interaction' else 'drag'
    assert_conflict(lambda: operate(target, action, center - matrix[:3, 0], revision, interaction))
    assert view.view_group.mpr_cursor == cursor
    assert view.view_group.active_viewport == active_viewport
    assert view.mpr_crosshair_drag_active
    operate(view, 'end', center, revision)
    assert not view.mpr_crosshair_drag_active


def test_stale_start_cannot_borrow_active_drag_revision_allowance(scene):
    views, frames, center, matrix = scene
    view = views['COR']
    revision = frames['COR'].header.metadata['mprRevision']
    operate(view, 'start', center, revision)
    point = center - matrix[:3, 0]
    operate(view, 'move', point, revision)
    assert_conflict(lambda: operate(view, 'start', center, revision, 'new-drag'))
    operate(view, 'end', point, revision)
    assert not view.mpr_crosshair_drag_active


@pytest.mark.parametrize('expected', ['origin', 'current'])
def test_intervening_scroll_rejects_drag_and_owning_end_cleans_up(scene, expected):
    views, frames, center, matrix = scene
    view = views['COR']
    revision = frames['COR'].header.metadata['mprRevision']
    operate(view, 'start', center, revision)
    viewer_service.handle_view_operation(ViewOperationRequest(
        viewId=views['AX'].view_id, opType='scroll', delta=1), defer_render=True)
    cursor = view.view_group.mpr_cursor
    expected_revision = revision if expected == 'origin' else view.view_group.mpr_revision
    assert_conflict(lambda: operate(view, 'end', center - matrix[:3, 0], expected_revision))
    assert view.view_group.mpr_cursor == cursor
    assert not view.mpr_crosshair_drag_active
    assert view.view_group.crosshair_drag_origin_center is None
    assert view.view_group.crosshair_drag_origin_image is None


def test_reset_cancels_numeric_drag_and_late_end_cannot_reactivate_it(scene):
    views, frames, center, _ = scene
    view = views['COR']
    operate(view, 'start', center, frames['COR'].header.metadata['mprRevision'])
    viewer_service.handle_view_operation(ViewOperationRequest(
        viewId=view.view_id, opType='reset', subOpType='crosshair'), defer_render=True)
    assert not view.mpr_crosshair_drag_active
    assert_conflict(lambda: operate(view, 'end', center, view.view_group.mpr_revision))
    assert getattr(view.view_group, 'numeric_crosshair_drag', None) is None
    operate(view, 'start', center, view.view_group.mpr_revision, 'new-drag')
    operate(view, 'end', center, view.view_group.mpr_revision, 'new-drag')
    assert not view.mpr_crosshair_drag_active


def test_same_id_source_reload_cannot_continue_numeric_drag(scene, tmp_path):
    views, frames, center, matrix = scene
    view = views['COR']
    revision = frames['COR'].header.metadata['mprRevision']
    original = series_registry.get(view.series_id)
    operate(view, 'start', center, revision)
    series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    assert series_registry.get(view.series_id) is not original
    cursor = view.view_group.mpr_cursor
    assert_conflict(lambda: operate(view, 'end', center - matrix[:3, 0], revision))
    assert view.view_group.mpr_cursor == cursor
    assert not view.mpr_crosshair_drag_active


def test_pointer_cancel_end_without_move_cleans_up_without_changing_cursor(scene):
    views, frames, center, _ = scene
    view = views['COR']
    revision = frames['COR'].header.metadata['mprRevision']
    operate(view, 'start', center, revision)
    cursor = view.view_group.mpr_cursor
    result = operate(view, 'end', center, revision)
    assert view.view_group.mpr_cursor == cursor
    assert not view.mpr_crosshair_drag_active
    assert view.view_group.crosshair_drag_origin_center is None
    assert view.view_group.crosshair_drag_origin_image is None
    assert getattr(view.view_group, 'numeric_crosshair_drag', None) is None
    assert len(result.broadcast_view_ids) == 3


def test_delayed_old_end_does_not_cancel_newer_interaction(scene):
    views, frames, center, matrix = scene
    view = views['COR']
    revision = frames['COR'].header.metadata['mprRevision']
    operate(view, 'start', center, revision, 'old')
    operate(view, 'start', center, revision, 'new')
    assert_conflict(lambda: operate(view, 'end', center, revision, 'old'))
    assert view.mpr_crosshair_drag_active
    point = center - matrix[:3, 0]
    operate(view, 'move', point, revision, 'new')
    operate(view, 'end', point, revision, 'new')
    assert not view.mpr_crosshair_drag_active


@pytest.mark.parametrize('revision_delta', [-1, 2])
def test_drag_rejects_revisions_outside_its_own_progression(scene, revision_delta):
    views, frames, center, matrix = scene
    view = views['COR']
    view.view_group.mpr_revision = 5
    revision = 5
    operate(view, 'start', center, revision)
    point = center - matrix[:3, 0]
    operate(view, 'move', point, revision)
    cursor = view.view_group.mpr_cursor
    assert_conflict(lambda: operate(view, 'move', center, revision + revision_delta))
    assert view.view_group.mpr_cursor == cursor
    operate(view, 'end', point, revision)


def test_untracked_numeric_drag_does_not_gain_revision_allowance(scene):
    views, frames, center, matrix = scene
    view = views['COR']
    revision = frames['COR'].header.metadata['mprRevision']
    operate(view, 'start', center, revision, None)
    point = center - matrix[:3, 0]
    operate(view, 'move', point, revision, None)
    assert_conflict(lambda: operate(view, 'move', center, revision, None))
    operate(view, 'end', point, view.view_group.mpr_revision, None)
    assert not view.mpr_crosshair_drag_active
