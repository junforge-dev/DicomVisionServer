"""Projection displays must use the same valid samples as the cursor and numeric frame."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from pydicom import dcmread
from pydicom.uid import MRImageStorage

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewHoverRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service as service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_mpr_projection_export import _export, _frame, _set_projection
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import apply, drawing


@pytest.fixture
def axial(tmp_path):
    _clear_viewer_state()

    def open_view(data, *, mr=False, padding=None):
        files = write_ct_series(tmp_path, data, spacing_zyx_mm=(1, 1, 1))
        if mr or padding is not None:
            for path in files.paths:
                ds = dcmread(path)
                if mr:
                    ds.Modality = "MR"
                    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = MRImageStorage
                    ds.EchoTime, ds.RepetitionTime = 10, 500
                    ds.RescaleType, ds.RescaleSlope, ds.WindowWidth = "US", .02, 40
                if padding is not None:
                    ds.add_new(0x00280120, "SS", padding)
                ds.save_as(path, enforce_file_format=True)
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
        view = create_view(loaded.series_list[0].series_id, "AX")
        view.width = view.height = 153
        _frame(view)
        apply(dict(viewId=view.view_id, opType="window", ww=40 if mr else 2000, wl=0))
        return view

    yield open_view
    _clear_viewer_state()


def assert_sample(view, expected, *, x=8, y=8):
    result = _frame(view)
    meta = result.meta
    hover = service.handle_view_hover(ViewHoverRequest(
        viewId=view.view_id, x=(x+.5)/17, y=(y+.5)/17, frameId=meta.frame_id, dataVersion=meta.data_version,
    ))
    numeric = request_slice(service, SliceRequest(viewId=view.view_id), view.workspace_id)
    pixels = np.frombuffer(numeric.pixels, dtype="<f4").reshape(17, 17)
    measured, _, _ = service._resolve_measurement_source_context(view)
    np.testing.assert_array_equal(measured, pixels)
    assert not hover.stale
    if expected is None:
        assert hover.pixel_value is None and np.isnan(pixels[y, x])
        gray = 0
    else:
        assert hover.pixel_value == pytest.approx(expected)
        assert pixels[y, x] == pytest.approx(expected)
        # DICOM LINEAR maps c - .5 to middle gray across w - 1 source units.
        gray = 255 * (.5 + (expected - (view.window_center - .5)) / (view.window_width - 1))
    args = dict(expected_frame_id=meta.frame_id)
    live = np.asarray(Image.open(BytesIO(result.image_bytes)).convert("RGB"))
    png = np.asarray(Image.open(BytesIO(_export(view, "png", **args))).convert("RGB"))
    sc = dcmread(BytesIO(_export(view, "dicom", **args)))
    np.testing.assert_array_equal(png, live)
    np.testing.assert_array_equal(sc.pixel_array, live)
    actual = live[9*y+4, 9*x+4]
    if expected is None:
        assert not actual.any()
    else:
        np.testing.assert_allclose(actual, gray, atol=1, rtol=0)


@pytest.mark.parametrize("mr", [False, True])
@pytest.mark.parametrize("algorithm,first,last", [
    ("maximum", 200, 100), ("minimum", 100, -100), ("average", 120, 60), ("sum", 600, 300),
])
def test_slabs_at_both_ends_aggregate_only_in_volume_samples(axial, mr, algorithm, first, last):
    data = np.full((17, 17, 17), 100, np.int16)
    data[0], data[-1] = 300, -300
    view = axial(data, mr=mr)
    _set_projection(view, True, algorithm, (10, 10, 10))
    # At z=0 the five valid half-mm offsets yield [200,100,100,100,100].
    # At z=16 they yield [-100,100,100,100,100]. Nothing lies beyond them.
    for z, delta, value in ((0, -99, first), (16, 99, last)):
        apply(dict(viewId=view.view_id, opType="scroll", delta=delta))
        meta = _frame(view).meta
        assert meta.mpr_plane.center_world[2] == pytest.approx(z)
        expected = value * (.02 if mr else 1)
        apply(drawing(meta, name=f"edge{z}", subOpType="rect", points=[dict(x=.38, y=.38), dict(x=.61, y=.61)]))
        assert service._build_visible_measurements(view)[0].metrics.mean == pytest.approx(expected)
        assert_sample(view, expected)


@pytest.mark.parametrize("algorithm", ["maximum", "minimum", "average", "sum"])
def test_slab_preserves_one_valid_sample_without_counting_padding_or_creating_zero(axial, algorithm):
    data = np.full((17, 17, 17), -2048, np.int16)
    data[7:9, :, 6:] = 400
    data[:, :, 13:] = 0
    view = axial(data, padding=-2048)
    _set_projection(view, True, algorithm, (10, 10, 10))
    # Only z=7.5 lies between two valid samples at x=8.
    assert_sample(view, 400)
    assert_sample(view, None, x=2)
    assert_sample(view, 0, x=15)


def test_oblique_slab_has_no_value_for_rays_wholly_outside_the_source(axial):
    view = axial(np.full((17, 17, 17), 240, np.int16))
    c = 2**-.5
    view.view_group.mpr_model_rotation_world = ((c, -c, 0), (c, c, 0), (0, 0, 1))
    view.view_group.mpr_model_rotation_pivot_world = (8, 8, 8)
    _set_projection(view, True, thickness=(5, 5, 5))
    assert_sample(view, 240)
    # Rotating the in-plane corner (1,1) puts it 7*sqrt(2) mm from
    # the volume center on one axis, outside all 17 rows or columns.
    assert_sample(view, None, x=1, y=1)


def test_pet_mpr_slabs_keep_excluding_repeated_end_samples(axial, tmp_path):
    from tests.support.dicom_phantoms import write_pet_bqml_series

    data = np.full((17, 17, 17), 3000, np.int16)
    data[0], data[-1] = 9000, 9000
    write_pet_bqml_series(tmp_path, data, spacing_zyx_mm=(1, 1, 1))
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    view = create_view(loaded.series_list[0].series_id, "AX")
    view.width = view.height = 153
    _frame(view)
    apply(dict(viewId=view.view_id, opType="petConfig", petUnit="kBqml", pseudocolorPreset="bw",
               petWindowMin=0, petWindowMax=10))
    _set_projection(view, True, thickness=(10, 10, 10))
    for delta in (-99, 99):
        apply(dict(viewId=view.view_id, opType="scroll", delta=delta))
        frame = _frame(view)
        hover = service.handle_view_hover(ViewHoverRequest(
            viewId=view.view_id, x=.5, y=.5, frameId=frame.meta.frame_id, dataVersion=frame.meta.data_version,
        ))
        assert hover.pixel_value == pytest.approx(6)
        numeric = request_slice(service, SliceRequest(viewId=view.view_id), view.workspace_id)
        assert np.frombuffer(numeric.pixels, dtype="<f4").reshape(17, 17)[8, 8] == pytest.approx(6000)
        image = np.asarray(Image.open(BytesIO(frame.image_bytes)).convert("RGB"))
        sc = dcmread(BytesIO(_export(view, "dicom", expected_frame_id=frame.meta.frame_id)))
        np.testing.assert_array_equal(sc.pixel_array, image)
        np.testing.assert_allclose(image[76, 76], 255 * 6 / 10, atol=1, rtol=0)
