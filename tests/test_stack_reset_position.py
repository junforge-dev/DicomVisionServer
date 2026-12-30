"""Reset the display of the presented source, never navigate by accident."""
import numpy as np
import pydicom
import pytest

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewOperationRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture(params=["Stack", "PET"])
def selected_source(request, tmp_path, monkeypatch):
    _clear_viewer_state()
    # Pick a real initial plane deliberately different from either test target.
    monkeypatch.setattr(viewer_service, "_resolve_representative_stack_index", lambda _: 2)
    try:
        data = np.arange(5 * 16 * 24, dtype=np.int16).reshape(5, 16, 24) + 1
        write = write_ct_series if request.param == "Stack" else write_pet_bqml_series
        files = write(tmp_path, data)
        for i, path in enumerate(files.paths):
            ds = pydicom.dcmread(path)
            ds.WindowCenter, ds.WindowWidth = i * 384 + 181, 380 + i
            ds.save_as(path, enforce_file_format=True)
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
        view = create_view(loaded.series_list[0].series_id, request.param)
        view.width, view.height = 120, 80
        initial = viewer_service.render_view_by_id(view.view_id, image_format="png")
        assert initial.meta.slice_info.current == view.current_index == 2
        yield view, data
    finally:
        _clear_viewer_state()


@pytest.mark.parametrize("preview", [False, True])
def test_readout_uses_fitted_size_while_transform_keeps_its_wire_units(selected_source, preview):
    view, _ = selected_source
    fitted = view.zoom
    assert fitted != 1
    for factor in (1, 2, .5):
        view.zoom = factor * fitted
        rendered = viewer_service.render_view_by_id(view.view_id, image_format="png", fast_preview=preview)
        assert rendered.meta.transform.zoom == pytest.approx(fitted * factor)
        assert rendered.meta.transform.fit_zoom == pytest.approx(fitted)
        expected = f"Zoom:{factor:g}x"
        assert expected in rendered.meta.corner_info.bottom_right
        assert expected in rendered.meta.corner_info.tags["zoom"]


@pytest.mark.parametrize("scope", ["view", "all"])
@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize("target", [0, 4])
def test_reset_preserves_the_displayed_plane_and_restores_its_own_defaults(selected_source, scope, numeric, target):
    view, data = selected_source

    def operation(**payload):
        return viewer_service.handle_view_operation(
            ViewOperationRequest(viewId=view.view_id, **payload), workspace_id=view.workspace_id, defer_render=True,
        )

    source = request_slice(
        viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=target), view.workspace_id,
    )
    operation_context = {}
    if numeric:
        # A local jump need not have moved the server's representative slice yet.
        assert view.current_index == 2
        operation_context["numericSliceContext"] = dict(
            sliceIndex=target, frameId=source.header.frame_id, dataVersion=source.header.data_version,
            navigationGeneration=7,
        )
    else:
        operation(opType="scroll", delta=target - view.current_index)
        assert view.current_index == target
    view.zoom, view.offset_x, view.offset_y = 3.7, 24., 41.
    view.hor_flip = True
    view.rotation_degrees = 90
    view.window_width, view.window_center = 77., 88.
    operation(opType="reset", subOpType=scope, **operation_context)
    assert view.current_index == target
    assert not view.hor_flip and view.rotation_degrees == 0
    assert (view.offset_x, view.offset_y) == (0., 0.) and view.zoom != 3.7

    raster = viewer_service.render_view_by_id(view.view_id, image_format="png")
    assert raster.meta.slice_info.current == raster.meta.mtf_plane.slice_index == target
    assert raster.meta.mtf_plane.sop_instance_uid == source.header.metadata["sourceSopInstanceUid"]
    if view.view_type == "Stack":
        assert (raster.meta.window_info.ww, raster.meta.window_info.wl) == (380 + target, 384 * target + 181)
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    assert frame.header.frame_id == source.header.frame_id
    assert frame.header.metadata["slice_info"]["current"] == target
    np.testing.assert_array_equal(np.frombuffer(frame.pixels, "<f4").reshape(16, 24), data[target])
