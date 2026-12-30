"""Only comparable calibrated CT planes may share numeric window settings across series."""
import numpy as np
from pydicom import dcmread
from pydicom.uid import SecondaryCaptureImageStorage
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


@pytest.fixture(autouse=True)
def clear():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def read(view, index=None):
    request = SliceRequest(viewId=view.view_id, sliceIndex=index)
    header = request_slice(viewer_service, request, view.workspace_id).header
    results = [header.metadata]
    for preview in (False, True):
        snapshot = viewer_service.snapshot_view_by_id_for_render(view.view_id)
        if index is not None:
            snapshot.current_index = index
        remote = viewer_service.render_view_snapshot(snapshot, image_format="png", fast_preview=preview)
        results.append(remote.meta.model_dump(by_alias=True))
    return results


def load(folder, kind):
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(folder))).series_list[0]
    return create_view(series.series_id, kind)


@pytest.mark.parametrize("middle", ["HU", "standard", "Bq/ml", "US", "bad-slope"])
def test_window_unit_is_the_selected_plane_not_the_series(tmp_path, middle):
    files = write_ct_series(tmp_path, np.arange(3*12*16).reshape(3,12,16)).paths
    ds = dcmread(files[1])
    if middle == "standard":
        del ds.RescaleType
    elif middle == "bad-slope":
        ds.RescaleSlope = 0
    else:
        ds.RescaleType = middle
        ds.RescaleSlope = .5
    ds.save_as(files[1], enforce_file_format=True)
    view = load(tmp_path, "Stack")
    for index in (2, 1, 0, 1):
        comparable = index != 1 or middle in ("HU", "standard")
        frames = read(view, index)
        assert len({x["windowDomain"] for x in frames}) == 1
        for item in frames:
            if comparable:
                assert item["windowUnit"] == "HU"
            else:
                assert "windowUnit" not in item


@pytest.mark.parametrize("kind", ["AX", "SC", "CBCT", "PET", "missing"])
def test_window_unit_is_absent_without_a_calibrated_native_stack(tmp_path, kind):
    writer = write_pet_bqml_series if kind == "PET" else write_ct_series
    files = writer(tmp_path, np.arange(3*12*16).reshape(3,12,16)).paths
    for path in files:
        ds = dcmread(path)
        if kind == "SC":
            ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        elif kind == "CBCT":
            ds.Modality = "CBCT"
        elif kind == "missing":
            del ds.Modality
        ds.save_as(path, enforce_file_format=True)
    view = load(tmp_path, kind if kind in ("AX", "PET") else "Stack")
    assert all("windowUnit" not in item for item in read(view, None if kind == "AX" else 1))


@pytest.mark.parametrize("modality", ["PT", "PET"])
def test_pet_opened_as_generic_stack_keeps_legacy_window_without_guard(tmp_path, modality):
    files = write_pet_bqml_series(tmp_path, np.arange(3*12*16).reshape(3,12,16)).paths
    for path in files:
        ds = dcmread(path)
        ds.Modality = modality
        ds.save_as(path, enforce_file_format=True)
    view = load(tmp_path, "Stack")
    for item in read(view, 1):
        assert "supportsWindowCheck" not in item and "windowUnit" not in item
        assert item["windowDomain"] == "0"  # retain the previous within-Stack key
    viewer_service.handle_view_operation(ViewOperationRequest(
        viewId=view.view_id, opType="window", ww=.125, wl=.0625,
    ), defer_render=True)
    assert (view.window_width, view.window_center) == (.125, .0625)
