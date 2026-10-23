"""Exercise numeric model rotation through real sampling and operation dispatch."""
import math
import base64
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from fastapi import HTTPException

from app.schemas.slice import SliceRequest
from app.schemas.view import ViewOperationRequest
from app.services.mpr import axis_angle_rotation_matrix
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service as service
from tests.test_numeric_slice import create_view, volume_series


@pytest.fixture(params=['AX', 'COR', 'SAG'])
def scene(volume_series, request):
    series_id, _ = volume_series
    views = [create_view(series_id, kind) for kind in ('AX', 'COR', 'SAG')]
    view = views[['AX', 'COR', 'SAG'].index(request.param)]
    view.width = view.height = 400
    frame = request_slice(service, SliceRequest(viewId=view.view_id), view.workspace_id)
    return view, frame


def patient_point(frame, angle):
    matrix = np.asarray(frame.header.geometry.pixel_to_patient)
    col = matrix[:3, 0] / np.linalg.norm(matrix[:3, 0])
    row = matrix[:3, 1] / np.linalg.norm(matrix[:3, 1])
    center = np.asarray(frame.header.metadata['crosshairPatient']['center'])
    return center + 2 * (math.cos(angle) * col + math.sin(angle) * row)


def operate(view, frame, action, angle, interaction='drag', **overrides):
    data = dict(viewId=view.view_id, opType='rotate3d', actionType=action, interactionId=interaction,
                coordinateSpace='patient-lps', patientAnchor=patient_point(frame, 0).tolist(),
                patientPoint=patient_point(frame, angle).tolist(),
                expectedMprRevision=frame.header.metadata['mprRevision'],
                expectedMprSamplingRevision=frame.header.metadata['mprSamplingRevision'],
                x=(280 + 50 * math.cos(angle)) / 400, y=(200 + 50 * math.sin(angle)) / 400,
                canvasX=280 + 50 * math.cos(angle), canvasY=200 + 50 * math.sin(angle),
                canvasWidth=400, canvasHeight=400)
    data.update(overrides)
    return service.handle_view_operation(ViewOperationRequest(**data), view.workspace_id, defer_render=True)


def conflict(call):
    with pytest.raises(HTTPException) as exc:
        call()
    assert exc.value.status_code == 409


def test_local_80px_pan_quarter_arc_rotates_model_90_not_32_degrees(scene):
    view, frame = scene
    cursor = view.view_group.mpr_cursor
    operate(view, frame, 'start', 0)
    result = operate(view, frame, 'end', math.pi / 2)
    normal = np.asarray(frame.header.metadata['mprPlane']['normalWorld'])
    expected = axis_angle_rotation_matrix(normal, math.pi / 2)
    np.testing.assert_allclose(service._get_mpr_model_rotation_matrix(view.view_group), expected, atol=1e-10)
    assert view.view_group.mpr_cursor == cursor
    assert view.offset_x == view.offset_y == 0
    assert len(result.broadcast_view_ids) == 3
    assert view.drag_origin_arcball_x is None
    conflict(lambda: operate(view, frame, 'move', math.pi))


@pytest.mark.parametrize('with_preview', [False, True])
def test_start_patient_basis_includes_existing_model_rotation_without_update_drift(scene, with_preview):
    view, _ = scene
    initial = axis_angle_rotation_matrix(np.array([0., 1., 0.]), .6)
    service._set_mpr_model_rotation_matrix(view.view_group, initial, pivot_world=np.array([2., 3., 4.]))
    frame = request_slice(service, SliceRequest(viewId=view.view_id), view.workspace_id)
    source_normal = np.asarray(frame.header.metadata['mprPlane']['normalWorld'])
    normal = initial @ source_normal
    operate(view, frame, 'start', 0)
    for action, angle in [('move', .25), ('move', .75), ('end', 1.2)]:
        operate(view, frame, action, angle)
        if with_preview:
            request_slice(service, SliceRequest(viewId=view.view_id), view.workspace_id)
        np.testing.assert_allclose(service._get_mpr_model_rotation_matrix(view.view_group),
                                   axis_angle_rotation_matrix(normal, angle) @ initial, atol=1e-10)


def test_sampling_revision_ignores_non_sampling_mpr_revision_changes(scene):
    view, frame = scene
    operate(view, frame, 'start', 0)
    view.view_group.mpr_revision += 10  # Region result ordering doesn't resample the plane.
    operate(view, frame, 'move', .5)
    operate(view, frame, 'end', 1.)
    assert view.drag_origin_arcball_x is None


@pytest.mark.parametrize('intervention', ['scroll', 'reset'])
def test_stale_owning_end_rejects_and_clears_session(scene, intervention):
    view, frame = scene
    operate(view, frame, 'start', 0)
    operate(view, frame, 'move', .4)
    payload = (dict(opType='scroll', delta=1) if intervention == 'scroll'
               else dict(opType='reset', subOpType='rotate3d'))
    service.handle_view_operation(ViewOperationRequest(viewId=view.view_id, **payload), defer_render=True)
    before = service._get_mpr_model_rotation_matrix(view.view_group).copy()
    conflict(lambda: operate(view, frame, 'end', 1.))
    np.testing.assert_allclose(service._get_mpr_model_rotation_matrix(view.view_group), before)
    assert view.drag_origin_arcball_x is None
    conflict(lambda: operate(view, frame, 'move', 1.))
    fresh = request_slice(service, SliceRequest(viewId=view.view_id), view.workspace_id)
    operate(view, fresh, 'start', 0, interaction='new')
    operate(view, fresh, 'end', .5, interaction='new')


def test_foreign_end_cannot_cancel_newer_session(scene):
    view, frame = scene
    operate(view, frame, 'start', 0, interaction='old')
    operate(view, frame, 'start', 0, interaction='new')
    conflict(lambda: operate(view, frame, 'end', 1., interaction='old'))
    operate(view, frame, 'move', .5, interaction='new')
    operate(view, frame, 'end', 1., interaction='new')


def test_invalid_owning_end_clears_session(scene):
    view, frame = scene
    operate(view, frame, 'start', 0)
    with pytest.raises(HTTPException) as exc:
        operate(view, frame, 'end', 1., patientPoint=[float('nan'), 0, 0])
    assert exc.value.status_code == 422
    assert view.drag_origin_arcball_x is None
    conflict(lambda: operate(view, frame, 'move', 1.))


def test_noop_moves_do_not_advance_sampling_and_end_still_finalizes(scene):
    view, frame = scene
    operate(view, frame, 'start', 0)
    revision = view.view_group.mpr_sampling_revision
    operate(view, frame, 'move', 0)
    assert view.view_group.mpr_sampling_revision == revision
    operate(view, frame, 'move', .5)
    assert view.view_group.mpr_sampling_revision == revision + 1
    operate(view, frame, 'move', .5)
    assert view.view_group.mpr_sampling_revision == revision + 1
    result = operate(view, frame, 'end', .5)
    assert view.view_group.mpr_sampling_revision == revision + 2
    assert len(result.broadcast_view_ids) == 3


def test_stale_start_cannot_replace_current_session(scene):
    view, frame = scene
    operate(view, frame, 'start', 0)
    operate(view, frame, 'move', .5)
    conflict(lambda: operate(view, frame, 'start', 0, interaction='stale'))
    operate(view, frame, 'end', 1.)


def test_foreign_view_cannot_end_group_rotation(scene):
    view, frame = scene
    operate(view, frame, 'start', 0)
    other = next(item for item in service._get_mpr_group_views(view) if item is not view)
    conflict(lambda: operate(other, frame, 'end', .5))
    operate(view, frame, 'end', 1.)


def test_missing_patient_point_end_rejects_and_clears_own_session(scene):
    view, frame = scene
    operate(view, frame, 'start', 0)
    with pytest.raises(HTTPException) as exc:
        operate(view, frame, 'end', 0, patientPoint=None)
    assert exc.value.status_code == 422
    assert view.drag_origin_arcball_x is None
    conflict(lambda: operate(view, frame, 'move', 1.))


@pytest.mark.parametrize('flip', [False, True])
def test_paired_client_runtime_to_server_dispatch(scene, flip):
    client = Path(__file__).resolve().parents[2] / 'DicomVisionClient'
    if not shutil.which('node') or not (client / 'node_modules/vite').exists():
        pytest.skip('Paired client checkout and Node dependencies required')
    view, _ = scene
    initial = axis_angle_rotation_matrix(np.array([0., 1., 0.]), .6)
    service._set_mpr_model_rotation_matrix(view.view_group, initial, pivot_world=np.array([2., 3., 4.]))
    frame = request_slice(service, SliceRequest(viewId=view.view_id), view.workspace_id)
    result = subprocess.run(['node', str(Path(__file__).parent / 'support/numeric_mpr_rotation_client.mjs'), str(client)],
        input=json.dumps(dict(header=frame.header.model_dump(by_alias=True),
                              pixels=base64.b64encode(frame.pixels).decode(), flip=flip)),
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    operations = json.loads(result.stdout)
    for operation in operations:
        assert operation['coordinateSpace'] == 'patient-lps'
        service.handle_view_operation(ViewOperationRequest(**operation), view.workspace_id, defer_render=True)
    normal = initial @ np.asarray(frame.header.metadata['mprPlane']['normalWorld'])
    expected = axis_angle_rotation_matrix(normal, (-1 if flip else 1) * math.pi / 2) @ initial
    np.testing.assert_allclose(service._get_mpr_model_rotation_matrix(view.view_group), expected, atol=1e-10)
    assert view.offset_x == view.offset_y == 0
