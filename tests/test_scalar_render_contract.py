"""Independent sample values for remote frames, montage tiles and thumbnails."""

from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest
from PIL import Image

from app.models.viewer import ViewRecord
from app.schemas.dicom import LoadFolderRequest
from app.services.render_layers.base_image_layer import BaseImageLayer
from app.services.render_layers.layered_renderer import layered_renderer
from app.services.render_layers.render_context import RenderContext
from app.services.series_registry import series_registry
from app.services.viewer_service import ViewerService, viewer_service
from app.services.viewport_transformer import AffineTransform
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture(autouse=True)
def clear_state():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def _context(samples, center, width, mono1, *, preset="bw", transform=None):
    dataset = pydicom.Dataset()
    dataset.Modality = "CT"
    dataset.RescaleSlope, dataset.RescaleIntercept, dataset.RescaleType = 1., 0., "HU"
    dataset.PhotometricInterpretation = "MONOCHROME1" if mono1 else "MONOCHROME2"
    view = ViewRecord(view_id="scalar", series_id="series", view_type="Stack",
                      width=samples.shape[1], height=samples.shape[0],
                      pseudocolor_preset=preset)
    view.window_width, view.window_center = width, center
    return RenderContext(view=view, source_pixels=samples, cached=SimpleNamespace(dataset=dataset),
                         image_transform=AffineTransform(np.eye(3) if transform is None else transform),
                         pixel_min=float(samples.min()), pixel_max=float(samples.max()))


@pytest.mark.parametrize("mono1", [False, True])
@pytest.mark.parametrize("preset", ["bw", "bwinverse"])
def test_exact_inverts_continuous_distance_before_quantizing(mono1, preset):
    # Use exact fractions: 60 +/- 1/32 under WW=1/8 maps to 1/4 and 3/4.
    data = np.array([[59., 59.96875, 60., 60.03125, 61., np.nan, -np.inf, np.inf]], np.float32)
    data.setflags(write=False)
    gray = [255, 191, 127, 63, 0] if mono1 else [0, 63, 127, 191, 255]
    expected = np.array([gray + [0, 0, 0]], np.uint8)
    if preset == "bwinverse":
        expected = np.repeat((255 - expected)[..., None], 3, axis=-1)
    context = _context(data, 60., .125, mono1, preset=preset)
    np.testing.assert_array_equal(BaseImageLayer().render_pixels(context), expected)


@pytest.mark.parametrize("mono1", [False, True])
def test_source_linear_exact_byte_boundaries_and_width_one(mono1):
    data = np.arange(256, dtype=np.float32).reshape(16, 16)
    context = _context(data, 128., 256., mono1)
    ds = context.cached.dataset
    ds.WindowWidth, ds.WindowCenter, ds.VOILUTFunction = 256., 128., "LINEAR"
    layer = BaseImageLayer()
    expected = 255 - data if mono1 else data
    np.testing.assert_array_equal(layer.render_pixels(context), expected)
    ds.WindowWidth = context.view.window_width = 1.
    expected = np.where((data > 127.5) ^ mono1, 255, 0)
    np.testing.assert_array_equal(layer.render_pixels(context), expected)


@pytest.mark.parametrize("mono1", [False, True])
def test_original_sigmoid_window_is_not_rounded_into_a_linear_window(mono1):
    samples = np.array([[59.92, 60., 60.08]], np.float32)
    context = _context(samples, 60., .16, mono1)
    ds = context.cached.dataset
    ds.WindowWidth, ds.WindowCenter, ds.VOILUTFunction = .16, 60., "SIGMOID"
    expected = [224, 127, 30] if mono1 else [30, 127, 224]
    np.testing.assert_array_equal(BaseImageLayer().render_pixels(context)[0], expected)


@pytest.mark.parametrize("mono1", [False, True])
@pytest.mark.parametrize("preview", [False, True])
def test_scalar_zoom_does_not_round_the_midpoint_to_one_of_its_neighbors(mono1, preview):
    # Adjacent float32 values at 2**15 are separated by 1/256. At zoom 2,
    # the middle display column samples their exact midpoint, not either endpoint.
    samples = np.tile(np.array([32768, 32768 + 1 / 256, 32768 + 2 / 256], np.float32), (2, 1))
    context = _context(samples, 32768 + 1 / 512, 1 / 256, mono1, transform=np.diag([2., 1., 1.]))
    context.view.width = 6
    frame = ViewerService()._render_fast_preview(context) if preview else layered_renderer.render(context)
    expected = [255, 127, 0, 0, 0, 0] if mono1 else [0, 127, 255, 255, 255, 0]
    np.testing.assert_array_equal(np.asarray(frame)[0], expected)


@pytest.mark.parametrize("function, expected, inverse", [
    ("LINEAR", [0, 85, 170, 255, 255], [255, 170, 85, 0, 0]),
    ("LINEAR_EXACT", [0, 63, 127, 191, 255], [255, 191, 127, 63, 0]),
    ("SIGMOID", [30, 68, 127, 186, 224], [224, 186, 127, 68, 30]),
    ("LUT", [12, 23, 201, 231, 231], [243, 232, 54, 24, 24]),
])
@pytest.mark.parametrize("mono1", [False, True])
@pytest.mark.parametrize("route", ["frame", "thumbnail", "montage", "manual"])
def test_ct_source_presentation(tmp_path, mono1, function, expected, inverse, route):
    source = np.tile(np.repeat([0, 1, 2, 3, 4, -2048], 16), (1, 96, 1))
    (path,) = write_ct_series(tmp_path, source, spacing_zyx_mm=(1., 1., 1.)).paths
    ds = pydicom.dcmread(path)
    ds.PhotometricInterpretation = "MONOCHROME1" if mono1 else "MONOCHROME2"
    ds.add_new(0x00280120, "SS", -2048)
    table = pydicom.Dataset()
    table.add_new(0x00283002, "SS", [4, 0, 8])
    table.add_new(0x00283006, "OW", bytes([12, 23, 201, 231]))
    ds.VOILUTSequence = [table]
    if function == "LUT":
        del ds.WindowCenter, ds.WindowWidth
    else:
        # A valid preferred window wins even if a table is also present.
        ds.WindowWidth, ds.WindowCenter, ds.VOILUTFunction = 4, 2, function
    ds.save_as(path, enforce_file_format=True)
    series_id = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0].series_id
    view = create_view(series_id, "Stack")
    view.width = view.height = 96

    def centers(payload):
        with Image.open(BytesIO(payload)) as image:
            assert image.size == (96, 96)
            return np.asarray(image.convert("L"))[48, 8::16]

    target = (inverse if mono1 else expected) + [0]
    if route == "frame":
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
        np.testing.assert_array_equal(centers(frame.image_bytes), target)
    elif route == "thumbnail":
        np.testing.assert_array_equal(centers(series_registry.get_series_thumbnail_png(series_id)), target)
    else:
        options = {}
        if route == "manual":
            options = {"window_width": 8, "window_center": 4}
            target = ([255, 223, 191, 159, 127] if mono1 else [0, 31, 63, 95, 127]) + [0]
        tile = series_registry.get_montage_tile_webp(series_id, 0, size=96, **options)
        # Windowed montage tiles use lossy WebP. Compare constant patch interiors.
        np.testing.assert_allclose(centers(tile), target, atol=2)


@pytest.mark.parametrize("mono1", [False, True])
@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("zoom", [1, 2])
def test_zero_weight_padding_cannot_erase_a_valid_center(mono1, preview, zoom):
    # At exact grid positions the neighbor's interpolation weight is zero.
    samples = np.array([[2., np.nan, 2., 2.], [2., 2., 2., 2.]], np.float32)
    context = _context(samples, 2., 4., mono1, transform=np.diag([zoom, 1., 1.]))
    context.view.width = 4 * zoom
    frame = ViewerService()._render_fast_preview(context) if preview else layered_renderer.render(context)
    actual = np.asarray(frame)
    np.testing.assert_array_equal(actual[:, ::zoom], [[127, 0, 127, 127], [127, 127, 127, 127]])
    if zoom == 2:
        np.testing.assert_array_equal(actual[:, 1::zoom], [[0, 0, 127, 0], [127, 127, 127, 0]])


@pytest.mark.parametrize("function, mono1, expected", [
    ("LINEAR_EXACT", True, 191),
    ("LINEAR", False, 85),
    ("SIGMOID", True, 186),
])
def test_mpr_preview_preserves_source_polarity_and_window_function(tmp_path, function, mono1, expected):
    series = write_ct_series(tmp_path, np.ones((3, 24, 24)), spacing_zyx_mm=(1., 1., 1.))
    for path in series.paths:
        ds = pydicom.dcmread(path)
        ds.PhotometricInterpretation = "MONOCHROME1" if mono1 else "MONOCHROME2"
        ds.WindowWidth, ds.WindowCenter, ds.VOILUTFunction = 4, 2, function
        ds.save_as(path, enforce_file_format=True)
    sid = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0].series_id
    view = create_view(sid, "AX")
    view.width = view.height = 96
    for preview in (False, True):
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png", fast_preview=preview,
                                                 metadata_mode="mpr-pan-zoom-preview" if preview else "full")
        with Image.open(BytesIO(frame.image_bytes)) as image:
            assert image.convert("L").getpixel((image.width // 2, image.height // 2)) == expected, preview
