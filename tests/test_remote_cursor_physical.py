"""Match physical markers in actual MPR pixels, then drag the cursor to them."""
import io

import numpy as np
import pytest
from PIL import Image

from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewCreateRequest
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service as service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_remote_drawing_frame import apply


@pytest.fixture
def marker(tmp_path):
    _clear_viewer_state()
    pixels = np.full((25, 63, 95), -1024, dtype=np.int16)
    pixels[:, 26:29, 53:56] = pixels[14:17, :, 53:56] = pixels[14:17, 26:29, :] = 500
    write_ct_series(tmp_path, pixels, spacing_zyx_mm=(2., .8, 1.25))
    yield series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0]
    _clear_viewer_state()


@pytest.mark.parametrize("kind,expected", [("AX", [67.5, 21.6, 24.]), ("COR", [67.5, 24.8, 30.]),
                                            ("SAG", [58.75, 21.6, 30.])])
@pytest.mark.parametrize("size", [(768, 512), (512, 768)])
@pytest.mark.parametrize("transformed", [False, True])
def test_center_and_drag_follow_image_sample_centers(marker, kind, expected, size, transformed):
    req = ViewCreateRequest(seriesId=marker.series_id, viewType=kind, viewGroupKey=kind)
    view = view_registry.get(view_registry.create(req).view_id)
    view.width, view.height = size
    if transformed:
        service.render_view_by_id(view.view_id, image_format="png")
        view.zoom *= 1.35
        view.offset_x, view.offset_y, view.rotation_degrees, view.hor_flip = 9, -8, 90, True
    frame = service.render_view_by_id(view.view_id, image_format="png")
    plane = frame.meta.mpr_plane
    matrix = np.asarray(plane.image_to_canvas_matrix)
    center = (np.array(plane.output_shape[::-1]) - 1) / 2
    origin = (matrix @ [*center, 1.])[:2]
    offset = expected - np.asarray(plane.center_world)
    uv = center + [np.dot(offset, plane.col_world) / plane.pixel_spacing_col_mm,
                   np.dot(offset, plane.row_world) / plane.pixel_spacing_row_mm]
    target = (matrix @ [*uv, 1.])[:2]
    rr, cc = np.nonzero(np.asarray(Image.open(io.BytesIO(frame.image_bytes)).convert("L")) > 190)
    np.testing.assert_allclose([cc.mean(), rr.mean()], target, atol=.5)
    cursor = frame.meta.mpr_crosshair
    np.testing.assert_allclose(np.array([cursor.center_x, cursor.center_y]) * size, origin, atol=1e-6)
    for action, point in (("start", origin), ("move", target), ("end", target)):
        x, y = point / size
        apply(dict(viewId=view.view_id, opType="crosshair", actionType=action, x=x, y=y))
    updated = service.render_view_by_id(view.view_id, image_format="png").meta
    np.testing.assert_allclose(updated.mpr_plane.cursor_center_world, expected, atol=1e-6)
    cursor = updated.mpr_crosshair
    np.testing.assert_allclose(np.array([cursor.center_x, cursor.center_y]) * size, target, atol=1e-6)
