"""Known sample centers in bitmap, patient and pointer coordinates."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app.models.viewer import ViewRecord
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewHoverRequest
from app.services.hover_mapping import map_normalized_canvas_to_image_row_col
from app.services.series_registry import series_registry
from app.services.viewport_transformer import viewport_transformer
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_remote_drawing_frame import apply, drawing, opened, present, resize, service


@pytest.mark.parametrize("zoom", [.5, 1., 4.25])
@pytest.mark.parametrize("rotation, mirror_x, mirror_y", [
    (0, False, False), (90, True, False), (180, False, True), (270, True, True),
])
def test_coverage_of_each_output_pixel_including_letterbox_and_crop(zoom, rotation, mirror_x, mirror_y):
    # Pixel i is centered i + .5 from the outside edge. Check the whole
    # nearest-neighbor mask independently, including odd/even canvas sizes.
    w, h, cw, ch = 21, 16, 45, 32
    view = ViewRecord(view_id="mask", series_id="phantom", view_type="Stack", width=cw, height=ch)
    view.zoom, view.rotation_degrees, view.hor_flip, view.ver_flip = zoom, rotation, mirror_x, mirror_y
    view.offset_x, view.offset_y = .25, -1.125
    transform = viewport_transformer.build_image_to_canvas_transform(
        w, h, cw, ch, view, pixel_aspect_x=.5, pixel_aspect_y=1.)
    mask = np.arange(1, w*h+1, dtype=np.int16).reshape(h, w)
    rendered = viewport_transformer.apply_affine_array(mask, cw, ch, transform, order=0, cval=0)
    y, x = np.indices((ch, cw))
    u, v = x + .5 - cw/2 - .25, y + .5 - ch/2 + 1.125
    for _ in range(rotation//90):
        u, v = v, -u
    col = np.floor(w/2 + u / ((-.5 if mirror_x else .5) * zoom))
    row = np.floor(h/2 + v / ((-1 if mirror_y else 1) * zoom))
    covered = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    np.testing.assert_array_equal(rendered, np.where(covered, row*w + col + 1, 0))


@pytest.fixture
def marker(tmp_path, request):
    _clear_viewer_state()
    kind = request.param
    raw = np.zeros((25, 63, 95), np.int16)
    raw[12, 31, 47] = 896
    writer = write_pet_bqml_series if kind == "PET" else write_ct_series
    writer(tmp_path, raw, spacing_zyx_mm=(2., 1., .5))
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    view, _ = opened(series.series_id, kind)
    if kind in {"Stack", "PET"}:
        view.current_index = 12
    if kind == "PET":
        apply(dict(viewId=view.view_id, opType="petConfig", petUnit="source",
                   pseudocolorPreset="bw", petWindowMin=0., petWindowMax=1024.))
    yield view
    _clear_viewer_state()


@pytest.mark.parametrize("marker", ["Stack", "PET", "AX", "COR", "SAG"], indirect=True)
def test_physical_marker_stays_aligned_with_overlays_after_resize_and_flip(marker):
    view = marker
    for step, viewport in enumerate(((320, 242), (337, 253))):
        resize(view, *viewport)
        view.zoom, view.offset_x, view.offset_y = 8., -7., 4.
        view.window_width, view.window_center = 1024., 512.
        view.rotation_degrees, view.hor_flip = 90 * step, bool(step)
        frame = service.render_view_by_id(view.view_id, image_format="png")
        meta = frame.meta
        image = np.asarray(Image.open(BytesIO(frame.image_bytes)).convert("L"))
        y, x = np.nonzero(image == image.max())
        # Known physical center of this odd grid, expressed from bitmap edges.
        expected = np.array(viewport) / 2 + [-7., 4.]
        assert image.max() > 0
        np.testing.assert_allclose([x.mean()+.5, y.mean()+.5], expected)
        hover = service.handle_view_hover(ViewHoverRequest(
            viewId=view.view_id, frameId=meta.frame_id,
            x=expected[0]/viewport[0], y=expected[1]/viewport[1]))
        assert not hover.stale and hover.pixel_value == pytest.approx(896)
        if meta.mtf_plane:
            a, b, c, d, e, f = meta.mtf_plane.matrix
            assert meta.mtf_plane.pixel_origin == "edge"
            np.testing.assert_allclose([(a+c)/2+e, (b+d)/2+f], expected / viewport)
            shape = (95, 63)
        else:
            shape = meta.mpr_plane.output_shape[::-1]
            np.testing.assert_allclose(meta.mpr_plane.center_world, [23.5, 31., 24.])
            cross = meta.mpr_crosshair
            np.testing.assert_allclose([cross.center_x, cross.center_y], (expected-.5) / viewport)
        length, unit = meta.scale_bar.label.split()
        assert meta.scale_bar.length_norm * viewport[0] == pytest.approx(
            float(length) * {"cm": 10, "mm": 1, "μm": .001}[unit] * 8)
        if step == 0:
            points = [dict(x=x/viewport[0], y=y/viewport[1]) for x, y in
                      (expected-.5, expected-.5+[32, 16])]
            for tool in ("measurement", "annotation"):
                apply(drawing(meta, tool, points=points))
        restored = present(view)
        for item in (restored.measurements[0], restored.annotations[0]):
            p = item.points[0]
            np.testing.assert_allclose([p.x, p.y], (expected-.5) / viewport)
        for record in (view.measurements[0], view.annotations[0]):
            p = record.points[0]
            np.testing.assert_allclose([p.x, p.y], (np.array(shape)-1)/2)
        if meta.mpr_plane:
            np.testing.assert_allclose(view.measurements[0].world_points[0], [23.5, 31., 24.])


@pytest.mark.parametrize("pitch", [.5, 1., 3.])
@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_hover_and_saved_points_coincide_at_screen_samples_when_shrinking_and_zooming(pitch, angle):
    # A 33x25 source is centered on pixel (40,31) of the 81x63 viewport.
    # Select integer sample centers also representable on the half-size grid.
    view = ViewRecord(view_id="cursor", series_id="grid", view_type="Stack", width=81, height=63)
    view.zoom, view.rotation_degrees = pitch, angle
    t = viewport_transformer.build_image_to_canvas_transform(33, 25, 81, 63, view)
    displacement = np.array([4., -2.])
    for _ in range(angle // 90):
        displacement = np.array([-displacement[1], displacement[0]])
    canvas = np.array([40., 31.]) + displacement * pitch
    linear, offset = t.inverse_components()
    np.testing.assert_allclose(linear @ canvas + offset, [20., 10.])
    assert map_normalized_canvas_to_image_row_col(
        (canvas[0]+.5)/81, (canvas[1]+.5)/63, image_width=33, image_height=25,
        canvas_width=81, canvas_height=63, image_transform=t) == (11, 21)
