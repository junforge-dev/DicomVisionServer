from io import BytesIO
from itertools import product

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from app.models.viewer import ViewRecord
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewHoverRequest
from app.services.hover_mapping import map_normalized_canvas_to_image_row_col
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from app.services.viewport_transformer import viewport_transformer
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


def test_canvas_normalized_hover_coordinates_map_to_changing_one_based_pixels() -> None:
    view = ViewRecord(view_id="view-1", series_id="series-1", view_type="Stack", width=300, height=200)
    transform = viewport_transformer.build_image_to_canvas_transform(
        image_width=200,
        image_height=100,
        canvas_width=300,
        canvas_height=200,
        view=view,
    )

    assert map_normalized_canvas_to_image_row_col(
        50.5 / 300,
        50.5 / 200,
        image_width=200,
        image_height=100,
        canvas_width=300,
        canvas_height=200,
        image_transform=transform,
    ) == (1, 1)
    assert map_normalized_canvas_to_image_row_col(
        249.5 / 300,
        149.5 / 200,
        image_width=200,
        image_height=100,
        canvas_width=300,
        canvas_height=200,
        image_transform=transform,
    ) == (100, 200)


def test_canvas_normalized_hover_coordinates_outside_rendered_image_return_zero() -> None:
    view = ViewRecord(view_id="view-1", series_id="series-1", view_type="Stack", width=300, height=200)
    transform = viewport_transformer.build_image_to_canvas_transform(
        image_width=200,
        image_height=100,
        canvas_width=300,
        canvas_height=200,
        view=view,
    )

    assert map_normalized_canvas_to_image_row_col(
        0,
        0,
        image_width=200,
        image_height=100,
        canvas_width=300,
        canvas_height=200,
        image_transform=transform,
    ) == (0, 0)


def test_zoomed_hover_coordinates_are_mapped_through_transform_without_exceeding_image_bounds() -> None:
    view = ViewRecord(view_id="view-1", series_id="series-1", view_type="Stack", width=512, height=512)
    view.zoom = 2.0
    view.offset_x = 16.0
    view.offset_y = -8.0
    transform = viewport_transformer.build_image_to_canvas_transform(
        image_width=512,
        image_height=512,
        canvas_width=512,
        canvas_height=512,
        view=view,
    )

    first = map_normalized_canvas_to_image_row_col(
        256 / 512,
        256 / 512,
        image_width=512,
        image_height=512,
        canvas_width=512,
        canvas_height=512,
        image_transform=transform,
    )
    second = map_normalized_canvas_to_image_row_col(
        257 / 512,
        256 / 512,
        image_width=512,
        image_height=512,
        canvas_width=512,
        canvas_height=512,
        image_transform=transform,
    )

    assert first == (261, 249)
    assert second == (261, 249)
    assert 1 <= first[0] <= 512
    assert 1 <= first[1] <= 512
    assert 1 <= second[0] <= 512
    assert 1 <= second[1] <= 512


def test_hover_includes_the_outer_half_cells_but_not_the_letterbox():
    view = ViewRecord(view_id="hover", series_id="test", view_type="Stack")

    def sample(x, y, margin):
        w, h = 6 + 2 * margin, 4 + 2 * margin
        transform = viewport_transformer.build_image_to_canvas_transform(6, 4, w, h, view)
        return map_normalized_canvas_to_image_row_col(
            (x + margin) / w, (y + margin) / h,
            image_width=6, image_height=4, canvas_width=w, canvas_height=h, image_transform=transform,
        )

    for margin in (0, 2):
        for x, y in product((0, .01, .4, .5, .9), repeat=2):
            assert sample(x, y, margin) == (1, 1)
            # The last canvas edge clips to its final pixel. The same edge
            # inside a wider bitmap lands on the first letterbox pixel.
            in_margin = margin and (x == 0 or y == 0)
            assert sample(6 - x, 4 - y, margin) == ((0, 0) if in_margin else (4, 6))
    for x, y in ((-.01, .5), (.5, -.01), (6.01, 3.5), (5.5, 4.01)):
        assert sample(x, y, 2) == (0, 0)
    for coordinate in ("x", "y"):
        for value in (-1e-7, 1 + 1e-7):
            with pytest.raises(ValidationError):
                ViewHoverRequest(viewId="hover", **{"x": .5, "y": .5, coordinate: value})


def test_between_sample_centers_hover_rounds_ties_to_even_before_converting_to_one_based():
    view = ViewRecord(view_id="hover", series_id="test", view_type="Stack")
    transform = viewport_transformer.build_image_to_canvas_transform(4, 4, 4, 4, view)
    for x, y in product(range(1, 4), repeat=2):
        row, col = map_normalized_canvas_to_image_row_col(
            x / 4, y / 4, image_width=4, image_height=4,
            canvas_width=4, canvas_height=4, image_transform=transform,
        )
        assert (row, col) == ((1, 3, 3)[y - 1], (1, 3, 3)[x - 1])


def test_partial_edge_cell_on_black_canvas_pixel_has_no_hover_value(calibrated_marker):
    view = calibrated_marker
    view.is_initialized = True
    view.zoom = 8
    view.offset_x = .5  # Place the right cell boundary halfway through pixel 208.
    view.window_width, view.window_center = 2049, 0.5
    frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
    image = np.asarray(Image.open(BytesIO(frame.image_bytes)).convert("L"))
    # Final source column 23 is centered at bitmap x=206.5, with a 4-pixel pitch.
    # x=208.1 is inside the continuous cell but falls on pixel 208, outside the raster.
    assert image[120, 207] > 0 and image[120, 208] == 0

    def sample(x):
        return viewer_service.handle_view_hover(ViewHoverRequest(
            viewId=view.view_id, frameId=frame.meta.frame_id, x=x / 320, y=120.5 / 240,
        ))

    visible = sample(207.9)
    assert (visible.col, visible.pixel_value) == (24, 0.)
    assert visible.display_text is not None
    blank = sample(208.1)
    assert (blank.row, blank.col, blank.pixel_value, blank.display_text) == (0, 0, None, None)


@pytest.fixture
def calibrated_marker(tmp_path):
    _clear_viewer_state()
    hu = np.zeros((3, 16, 24), dtype=np.int16)
    hu[:, 7, 10] = 1024
    hu[:, 7, 9], hu[:, 7, 11], hu[:, 6, 10], hu[:, 8, 10] = 22, 44, 66, 88
    write_ct_series(tmp_path, hu, spacing_zyx_mm=(2, .75, .5), rescale_slope=2, rescale_intercept=-1024)
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0]
    yield create_view(series.series_id, "Stack")
    _clear_viewer_state()


@pytest.mark.parametrize(("rotation", "flip", "linear"), [
    (0, False, [[4, 0], [0, 6]]),
    (90, True, [[0, 6], [-4, 0]]),
])
def test_hover_uses_nearest_calibrated_source_on_both_sides_of_a_rendered_peak(calibrated_marker, rotation, flip, linear):
    view = calibrated_marker
    view.is_initialized = True
    view.zoom, view.offset_x, view.offset_y = 8, 13.5, -8.5  # Project the marker exactly onto a bitmap sample.
    view.rotation_degrees, view.hor_flip, view.ver_flip = rotation, flip, flip
    view.window_width, view.window_center = 1025, 512.5
    rendered = viewer_service.render_view_by_id(view.view_id, image_format="png")
    image = np.asarray(Image.open(BytesIO(rendered.image_bytes)).convert("L"))
    y, x = np.unravel_index(np.argmax(image), image.shape)
    assert image[y, x] > 250
    assert [x, y] == (np.array([173, 111]) + np.asarray(linear) @ [-1.5, -.5]).tolist()

    def hover(dx, dy):
        edge = np.array([x, y]) + .5 + np.asarray(linear) @ [dx, dy]
        result = viewer_service.handle_view_hover(ViewHoverRequest(
            viewId=view.view_id, frameId=rendered.meta.frame_id, dataVersion=rendered.meta.data_version,
            x=edge[0] / image.shape[1], y=edge[1] / image.shape[0],
        ))
        assert not result.stale and result.value_unit == "HU"
        return result.row, result.col, result.pixel_value

    for dx, dy in product((-.4, 0, .4), repeat=2):
        assert hover(dx, dy) == (8, 11, 1024)
    assert hover(-.51, 0) == (8, 10, 22)
    assert hover(.51, 0) == (8, 12, 44)
    assert hover(0, -.51) == (7, 11, 66)
    assert hover(0, .51) == (9, 11, 88)
