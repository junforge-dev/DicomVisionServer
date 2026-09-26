import numpy as np
import pydicom
import pytest
from fastapi import HTTPException
from pydicom.dataset import Dataset

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewOperationRequest
from app.services.dicom_cache import dicom_cache
from app.services.dicom_compatibility import build_series_view_capabilities, get_series_volume_compatibility
from app.services.mr_display import automatic_mr_window, scalar_unit, without_padding
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_mr_series
from tests.test_numeric_slice import create_view
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state


@pytest.fixture(autouse=True)
def clear_state():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def load(root):
    result = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)))
    return series_registry.get(result.series_list[0].series_id)


@pytest.mark.parametrize("photometric", ["MONOCHROME1", "MONOCHROME2"])
def test_mr_stack_preserves_zero_center_and_fractional_source(tmp_path, photometric):
    stored = np.arange(3 * 4 * 6, dtype=np.int16).reshape(3, 4, 6)
    write_mr_series(tmp_path, stored, window=(.08, 0), padding=0, photometric=photometric)
    series = load(tmp_path)
    view = create_view(series.series_id, "Stack")
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    assert view.current_index == 1
    assert frame.header.metadata["window_info"] == {"ww": .08, "wl": 0}
    assert frame.header.layers[0].unit == "a.u."
    assert frame.header.layers[0].monochrome1 == (photometric == "MONOCHROME1")
    np.testing.assert_allclose(np.frombuffer(frame.pixels, "<f4").reshape(4, 6), stored[1] * .001)
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=0), view.workspace_id)
    pixels = np.frombuffer(frame.pixels, "<f4")
    assert np.isnan(pixels[0])
    assert pixels[1] == pytest.approx(.001)
    assert frame.header.metadata["window_info"] == {"ww": .08, "wl": 0}


def test_mr_auto_window_excludes_padding_and_retains_real_zero(tmp_path):
    stored = np.arange(3 * 4 * 6, dtype=np.int16).reshape(3, 4, 6) - 20
    stored[:, 0] = -32768
    paths = write_mr_series(tmp_path, stored, padding=-32768)
    cached = dicom_cache.get(None, paths[1])
    expected = automatic_mr_window(np.where(stored[1] == -32768, np.nan, stored[1] * .001))
    assert (cached.window_width, cached.window_center) == pytest.approx(expected)
    values = without_padding(cached.source_pixels, cached.dataset)
    assert np.isnan(values[0]).all()
    assert automatic_mr_window(np.array([0, .001, .002, np.nan]))[0] < 1
    assert automatic_mr_window(np.array([np.nan])) == (1, .5)
    assert automatic_mr_window(np.zeros(12)) == (.001, 0)


@pytest.mark.parametrize("view_type", ["AX", "COR", "SAG"])
def test_mr_mpr_window_uses_whole_volume_not_first_slice(tmp_path, view_type):
    stored = np.arange(5 * 6 * 8, dtype=np.int16).reshape(5, 6, 8)
    stored[0] = 0
    stored[:, 0, 0] = -32768
    write_mr_series(tmp_path, stored, window=(.001, 0), padding=-32768)
    series = load(tmp_path)
    view = create_view(series.series_id, view_type)
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    expected = automatic_mr_window(np.where(stored == -32768, np.nan, stored * .001))
    assert (view.window_width, view.window_center) == pytest.approx(expected)
    assert frame.header.layers[0].unit == "a.u."
    assert frame.header.geometry.pixel_to_patient is not None
    values = np.frombuffer(frame.pixels, "<f4")
    assert np.nanmin(values) >= 0
    assert np.nanmax(values) < 1


def test_modality_lut_and_padding_collision(tmp_path):
    paths = write_mr_series(tmp_path, np.tile(np.arange(4), (2, 3, 1)), padding=0)
    ds = pydicom.dcmread(paths[0])
    lut = Dataset()
    lut.LUTDescriptor = [4, 0, 16]
    lut.ModalityLUTType = "US"
    lut.LUTData = np.array([10, 10, 100, 200], dtype="<u2").tobytes()
    ds.ModalityLUTSequence = [lut]
    ds.save_as(paths[0], enforce_file_format=True)
    cached = dicom_cache.get(None, paths[0])
    values = without_padding(cached.source_pixels, cached.dataset)
    assert np.isnan(values[:, 0]).all()
    np.testing.assert_array_equal(values[0, 1:], [10, 100, 200])


@pytest.mark.parametrize("field,value", [("EchoTime", 20), ("TemporalPositionIdentifier", 2),
                                        ("ComplexImageComponent", "PHASE"), ("RescaleType", "PCT")])
def test_mixed_mr_acquisition_is_browsable_but_not_reconstructed(tmp_path, field, value):
    paths = write_mr_series(tmp_path, np.ones((3, 4, 6)))
    ds = pydicom.dcmread(paths[-1])
    setattr(ds, field, value)
    ds.save_as(paths[-1], enforce_file_format=True)
    series = load(tmp_path)
    assert get_series_volume_compatibility(series).blocked_code == "mixed-mr-acquisition"
    capabilities = build_series_view_capabilities(series)
    assert capabilities["stack"].supported
    assert not capabilities["mpr"].supported
    assert not capabilities["3d"].supported


def test_mosaic_is_not_a_normal_mr_slice(tmp_path):
    paths = write_mr_series(tmp_path, np.ones((3, 4, 6)))
    ds = pydicom.dcmread(paths[0])
    ds.ImageType = ["ORIGINAL", "PRIMARY", "MOSAIC"]
    ds.save_as(paths[0], enforce_file_format=True)
    series = load(tmp_path)
    assert not build_series_view_capabilities(series)["stack"].supported
    with pytest.raises(HTTPException, match="Mosaic"):
        dicom_cache.get(None, paths[0])


def test_mr_units_only_use_declared_scaling_units():
    ds = Dataset()
    ds.Modality = "MR"
    assert scalar_unit(ds) == "a.u."
    ds.RescaleType = "US"
    assert scalar_unit(ds) == "a.u."
    ds.RescaleType = "PCT"
    assert scalar_unit(ds) == "PCT"


def test_legacy_mr_window_drag_keeps_small_range_and_rejects_hu_segmentation(tmp_path):
    write_mr_series(tmp_path, np.ones((3, 4, 6)))
    series = load(tmp_path)
    view = create_view(series.series_id, "AX")
    request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    view.window_width, view.window_center = .08, 0
    for action, delta in [("start", 0), ("move", 0), ("move", 1), ("end", 1)]:
        viewer_service.handle_view_operation(ViewOperationRequest(viewId=view.view_id,
            opType="window", actionType=action, x=delta, y=delta), workspace_id=view.workspace_id)
        if action == "move" and delta == 0:
            assert view.window_width == .08
    assert view.window_width == pytest.approx(.0802)
    with pytest.raises(HTTPException, match="not supported for MR"):
        viewer_service.handle_view_operation(ViewOperationRequest(viewId=view.view_id,
            opType="mprSegmentation", mprSegmentationConfig={"enabled": True}), workspace_id=view.workspace_id)


def test_legacy_window_bounds_respect_zero_center():
    from types import SimpleNamespace
    from app.services.render_layers.base_image_layer import BaseImageLayer

    context = SimpleNamespace(source_pixels=np.zeros((3, 4)),
        view=SimpleNamespace(window_width=.08, window_center=0),
        cached=SimpleNamespace(window_width=100, window_center=50))
    assert BaseImageLayer.window_bounds(context) == (-.04, .04)
