"""Freehand strokes are normalized to the displayed image, not the volume bounding box."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewOperationRequest
from app.services import viewer_service as viewer_api
from app.services.displayed_frame import DisplayedFrameChanged
from app.services.series_registry import series_registry
from app.services.view_reanchor import notify_registered_views
from app.services.viewer_service import viewer_service
from app.services.volume_rendering.contracts import CLIP_PROJECTION
from app.services.volume_rendering.vtk_surface_renderer import VtkSurfaceRenderer
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer
from tests.support.dicom_phantoms import write_ct_series
from tests.test_dicom_calculation_truth import clear_viewer_state
from tests.test_legacy_raster_orientation import landmark_series
from tests.test_numeric_slice import create_view


def stroke(view, mode="inside", rect=(.25, .31, .57, .67)):
    left, top, right, bottom = rect
    return ViewOperationRequest(
        viewId=view.view_id, opType="volumeClip", subOpType=mode,
        points=[{"x": x, "y": y} for x, y in (
            (left, top), (right, top), (right, bottom), (left, bottom), (left, top),
        )],
    )


@pytest.fixture
def camera_scene(request, landmark_series, monkeypatch):
    kind, mode = request.param
    view = create_view(landmark_series[kind], "3D")
    viewer_service._initialize_3d_viewport(view)
    view.is_initialized = True
    view.render_3d_mode = mode
    renderer = VtkVolumeRenderer() if mode == "volume" else VtkSurfaceRenderer()
    monkeypatch.setattr(viewer_api, "_get_vtk_" + mode + "_renderer", lambda: renderer)
    monkeypatch.setattr(viewer_service, "_warm_surface_preview_session", lambda *_: None)
    try:
        yield view, renderer
    finally:
        renderer.drop_session(view.view_id)


def render(view, preview=False):
    return viewer_service.render_view_by_id(view.view_id, fast_preview=preview, image_format="png")


@pytest.mark.parametrize("camera_scene", [("CT", "volume"), ("CT", "surface")], indirect=True)
@pytest.mark.parametrize("size", [(169, 331), (377, 213)])
def test_mask_matches_vtk_display_points_on_an_oblique_panned_camera(camera_scene, size):
    view, renderer = camera_scene
    view.width, view.height = size
    view.rotation_quaternion = (.2, -.4, .3, np.sqrt(.71))
    view.zoom, view.offset_x, view.offset_y = 1.39, -19.25, 12.375
    frame = render(view)
    assert frame.meta.frame_id == view.volume_camera[0]
    assert CLIP_PROJECTION not in frame.raw_image.info
    session = renderer._sessions[renderer._build_session_key(view.view_id, False)]
    width, height = frame.raw_image.size
    assert (width, height) != size

    # DICOM has columns pointing posterior and rows right. The constructed
    # *volume* has already been transposed and flipped. Verify its three
    # patient axes by the encoded intensity of each face before comparing
    # the centres with an independent VTK world-to-display query.
    data = viewer_service._get_series_volume(series_registry.get(view.series_id))
    assert data[16, 16, 32] == 720 and data[16, 16, 0] == -720
    assert data[16, 32, 16] == 480 and data[16, 0, 16] == -480
    assert data[32, 16, 16] == 240 and data[0, 16, 16] == -240

    def display(x, y, z):
        session.renderer.SetWorldPoint(x, y, z, 1.0)
        session.renderer.WorldToDisplay()
        u, v, _ = session.renderer.GetDisplayPoint()
        return u / width, 1.0 - v / height

    u, v = display(18, 20, 19)
    rect = (u - .075, v - .06, u + .075, v + .06)
    assert all(0 < x < 1 for x in rect)
    expected = np.zeros((33, 33, 33), dtype=bool)
    for z, y, x in np.ndindex(expected.shape):
        a, b = display(x, y, z)
        expected[z, y, x] = rect[0] <= a < rect[2] and rect[1] <= b < rect[3]
    assert expected[19, 20, 18] and not expected.all()
    camera = view.volume_camera[1]
    assert viewer_service._handle_volume_clip(view, stroke(view, rect=rect))
    assert view.transform.volume_clip_projection == camera
    volume = np.full(expected.shape, 120, np.int16)
    for mode in ("inside", "outside"):
        result = viewer_service._apply_3d_volume_clip(
            volume, mode=mode, points=view.volume_clip_points, projection=camera,
        )
        np.testing.assert_array_equal(result == 120, expected if mode == "inside" else ~expected)
    assert np.all(volume == 120)


@pytest.mark.parametrize("camera_scene", [("CT", "volume"), ("PT", "volume")], indirect=True)
def test_clip_stays_on_voxels_across_resize_and_rebind_and_resets(camera_scene):
    view, _ = camera_scene
    series = series_registry.get(view.series_id)
    source = viewer_service._get_series_volume(series)
    before = source.copy()
    spacing = viewer_service._get_3d_spacing_xyz(series)

    def prepare():
        return viewer_service._prepare_3d_render_volume(view, series, source, spacing, "original")

    original = render(view)
    assert viewer_service._handle_volume_clip(view, stroke(view))
    projection = view.transform.volume_clip_projection
    pixels, token = prepare()
    rendered = render(view)
    assert rendered.meta.frame_id != original.meta.frame_id
    view.zoom, view.offset_y = 1.8, -22
    view.width, view.height = 181, 319
    render(view)
    assert view.transform.volume_clip_projection == projection
    assert view.volume_camera[1] != projection
    again, same_token = prepare()
    assert token == same_token and again is pixels
    assert viewer_service._handle_volume_clip(view, stroke(view))
    assert prepare()[1] != token
    assert viewer_service._handle_volume_clip(view, stroke(view, "reset"))
    assert view.transform.volume_clip_projection is None
    assert prepare()[0] is source
    np.testing.assert_array_equal(source, before)
    viewer_service.close_view_by_id(view.view_id)
    reopened = create_view(view.series_id, "3D")
    assert reopened.volume_camera is None and reopened.volume_clip_mode is None
    try:
        np.testing.assert_array_equal(render(reopened).raw_image, original.raw_image)
    finally:
        viewer_service.close_view_by_id(reopened.view_id)


@pytest.mark.parametrize("camera_scene", [("CT", "volume")], indirect=True)
def test_missing_preview_late_and_replaced_cameras_cannot_apply_to_current_clip(camera_scene):
    view, _ = camera_scene
    series = series_registry.get(view.series_id)
    with pytest.raises(DisplayedFrameChanged):
        viewer_service._handle_volume_clip(view, stroke(view))
    render(view, preview=True)
    assert view.volume_camera is None
    render(view)
    old = deepcopy(view)
    assert viewer_service._handle_volume_clip(view, stroke(view))
    view.width += 10
    before = deepcopy(view.transform)
    with pytest.raises(DisplayedFrameChanged):
        viewer_service._handle_volume_clip(view, stroke(view, "outside"))
    assert view.transform == before
    latest = render(view)
    viewer_service.render_view_snapshot(old)
    assert view.volume_camera[0] == latest.meta.frame_id

    replacement = deepcopy(series)
    replacement.instances[0] = replace(series.instances[0], content_digest="replacement")
    notify_registered_views(view.workspace_id, {view.series_id: (series, replacement)})
    assert view.volume_camera is None and view.volume_clip_mode is None
    assert view.transform.volume_clip_projection is None
    with pytest.raises(DisplayedFrameChanged):
        viewer_service._handle_volume_clip(view, stroke(view))


def test_invalid_projection_does_not_default_to_a_bounding_box():
    for invalid in [None, (1.,), (float("inf"),) * 12]:
        with pytest.raises(ValueError, match="captured projection"):
            viewer_service._apply_3d_volume_clip(
                np.ones((3, 4, 5)), mode="inside",
                points=((0., 0.), (.5, 0.), (.5, .5)), projection=invalid,
            )


@pytest.mark.parametrize("mode", ["volume", "surface"])
def test_nonunit_spacing_and_oblique_patient_placement(tmp_path, clear_viewer_state, monkeypatch, mode):
    z, y, x = np.indices((19, 24, 26))
    volume = np.where((x - 10) ** 2 + (y - 11) ** 2 + (z - 8) ** 2 < 49, 720, -1000)
    write_ct_series(
        tmp_path, volume, spacing_zyx_mm=(2.3, 1.1, .6),
        orientation=(.8, .6, 0., -.6, .8, 0.), origin_patient_mm=(90., -63., 102.),
    )
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    view = create_view(series.series_id, "3D")
    viewer_service._initialize_3d_viewport(view)
    view.is_initialized = True
    view.render_3d_mode = mode
    view.width, view.height = 197, 333
    renderer = VtkVolumeRenderer() if mode == "volume" else VtkSurfaceRenderer()
    monkeypatch.setattr(viewer_api, "_get_vtk_" + mode + "_renderer", lambda: renderer)
    monkeypatch.setattr(viewer_service, "_warm_surface_preview_session", lambda *_: None)
    try:
        result = render(view)
        width, height = result.raw_image.size
        session = renderer._sessions[renderer._build_session_key(view.view_id, False)]
        matrix = np.array(view.volume_camera[1]).reshape(3, 4)
        # Use a separate DICOM-to-patient calculation at several different depths.
        for i, j, k in [(0, 0, 0), (25, 23, 18), (10, 11, 8), (9, 6, 15), (11, 13, 6)]:
            session.renderer.SetWorldPoint(
                90 + .8 * i * .6 - .6 * j * 1.1,
                -63 + .6 * i * .6 + .8 * j * 1.1,
                102 + 2.3 * k,
                1.,
            )
            session.renderer.WorldToDisplay()
            u, v, _ = session.renderer.GetDisplayPoint()
            a, b, w = matrix @ [i, j, k, 1]
            np.testing.assert_allclose([a / w, b / w], [u / width, 1 - v / height], atol=1e-10, rtol=0)
    finally:
        renderer.drop_session(view.view_id)

@pytest.mark.parametrize("camera_scene", [("CT", "volume"), ("CT", "surface")], indirect=True)
def test_stroke_binds_real_camera_even_if_frame_number_is_unchanged(camera_scene):
    view, renderer = camera_scene
    first = render(view)
    first_token = first.meta.volume_clip_token
    assert first_token and render(view).meta.volume_clip_token == first_token
    assert "volumeClipToken" not in render(view, preview=True).meta.model_dump(by_alias=True)
    packet = stroke(view).model_dump(by_alias=True, exclude_unset=True)
    packet["volumeClipToken"] = first_token
    queued = ViewOperationRequest.model_validate(packet)
    session = renderer._sessions[renderer._build_session_key(view.view_id, False)]
    # Change the VTK camera without changing any of the logical viewport fields.
    from app.services.volume_rendering.frame_capture import voxel_projection
    session.renderer.GetActiveCamera().Azimuth(37)
    actor = session.renderer.GetViewProps().GetItemAsObject(0)
    series = series_registry.get(view.series_id)
    projection = voxel_projection(session.renderer, actor, viewer_service._get_3d_spacing_xyz(series))
    assert projection != view.volume_camera[1]
    viewer_service._remember_volume_camera(view, series, first.meta.frame_id, projection)
    assert viewer_service._build_remote_frame_identity(view, series)[0] == first.meta.frame_id
    with pytest.raises(DisplayedFrameChanged):
        viewer_service._handle_volume_clip(view, queued)
    assert view.volume_clip_mode is None
    # Legacy clients still use the last completed formal camera.
    assert viewer_service._handle_volume_clip(view, stroke(view))
    assert view.transform.volume_clip_projection == projection


@pytest.mark.parametrize("camera_scene", [("CT", "volume")], indirect=True)
def test_two_consecutive_clips_reject_a_late_stroke_and_ack_only_the_checked_token(camera_scene, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from app.sockets import handlers
    from app.sockets.runtime import ViewSocketHub

    view, _ = camera_scene
    hub = ViewSocketHub()
    hub.bind_sid_workspace("sender", view.workspace_id)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)
    monkeypatch.setattr(handlers, "_schedule_render_for_view", lambda *args, **kwargs: None)
    emitted = []

    async def emit(*args, **kwargs):
        emitted.append((args, kwargs))

    def send(token, mode="inside"):
        payload = stroke(view, mode).model_dump(by_alias=True, exclude_unset=True)
        return asyncio.run(handlers._handle_operation(
            SimpleNamespace(emit=emit), "sender", dict(payload, volumeClipToken=token),
        ))

    start = render(view).meta
    view.zoom *= 1.2
    current = render(view).meta
    assert start.frame_id != current.frame_id
    for token in [None, "", "x", 3, start.volume_clip_token]:
        reply = send(token)
        assert reply["ok"] is False and reply["code"] == "displayed-frame-changed"
        assert not view.volume_clip_points and not emitted
    assert send(current.volume_clip_token) == {"ok": True, "volumeClipToken": current.volume_clip_token}
    after = render(view).meta
    assert after.volume_clip_token != current.volume_clip_token
    assert send(current.volume_clip_token, "outside")["ok"] is False
    assert view.volume_clip_mode == "inside"
    assert send(after.volume_clip_token, "outside")["ok"] is True
    assert view.volume_clip_mode == "outside"
    assert not emitted
