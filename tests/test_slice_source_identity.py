"""An indexed plane must never borrow a sibling's pixels or SOP reference."""

import logging
from shutil import copytree

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.services.dicom_compatibility import build_series_view_capabilities
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_mpr import get_series_volume
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_dicom_export import export, snapshot_for
from tests.test_numeric_slice import create_view


@pytest.fixture(autouse=True)
def clean():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def _load(folder):
    result = series_registry.load_folder(LoadFolderRequest(folderPath=str(folder)))
    return series_registry.get(result.series_id)


def _slices(folder, missing=None):
    values = np.broadcast_to(np.array([111, 222, 333], dtype=np.int16)[:, None, None], (3, 8, 8)).copy()
    paths = write_ct_series(folder, values).paths
    if missing is not None:
        ds = dcmread(paths[missing])
        del ds.SOPInstanceUID
        ds.save_as(paths[missing], enforce_file_format=True)
        # The file meta UID alone cannot provide a dataset reference.
        assert dcmread(paths[missing]).file_meta.MediaStorageSOPInstanceUID
    return paths


def _sample(view, index):
    return request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=index), view.workspace_id)


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_numeric_plane_without_sop_is_rejected_and_neighbors_remain_readable(tmp_path, missing):
    paths = _slices(tmp_path, missing)
    series = _load(tmp_path)
    view = create_view(series.series_id, "Stack")
    assert len(series.instances) == 3
    for index, path in enumerate(paths):
        if index == missing:
            with pytest.raises(HTTPException, match="SOPInstanceUID") as error:
                _sample(view, index)
            assert error.value.status_code == 400
        else:
            frame = _sample(view, index)
            assert frame.header.metadata["sourceSopInstanceUid"] == dcmread(path).SOPInstanceUID
            assert frame.header.metadata["slice_info"] == {"current":index, "total":3}
            np.testing.assert_array_equal(np.frombuffer(frame.pixels, "<f4"), np.full(64, 111 * (index + 1)))


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_missing_sop_has_no_measurement_or_export_reference(tmp_path, missing):
    _slices(tmp_path, missing)
    view = create_view(_load(tmp_path).series_id, "Stack")
    view.current_index = missing
    with pytest.raises(HTTPException, match="SOPInstanceUID"):
        viewer_service._resolve_measurement_source_context(view)
    with pytest.raises(HTTPException, match="SOPInstanceUID"):
        viewer_service._get_export_reference_dataset(view)


@pytest.mark.parametrize("missing", [0, 1, 2])
@pytest.mark.parametrize("route", ["capabilities", "mpr", "native", "legacy"])
def test_incomplete_volume_never_drops_a_slice(tmp_path, missing, route):
    _slices(tmp_path, missing)
    series = _load(tmp_path)
    if route == "capabilities":
        capabilities = build_series_view_capabilities(series)
        assert capabilities["stack"].supported
        for key in ("mpr", "3d", "fusion"):
            assert not capabilities[key].supported
            assert capabilities[key].blocked_code == "missing-sop-instance-uid"
        return
    with pytest.raises(HTTPException, match="SOPInstanceUID") as error:
        if route == "mpr":
            viewer_service._get_series_volume(series)
        elif route == "native":
            viewer_service._get_series_native_slice_volume(series)
        else:
            get_series_volume(series, {}, logger=logging.getLogger("source-test"))
    assert error.value.status_code == 422


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_incomplete_series_revision_tracks_bytes_across_relocation_and_repair(tmp_path, missing):
    folder = tmp_path / "original"
    paths = _slices(folder, missing)
    first = _load(folder)
    key = viewer_service._build_series_volume_cache_key
    version = key(first)
    moved = copytree(folder, tmp_path / "moved")
    assert key(_load(moved)) == version
    path = moved / paths[missing].name
    ds = dcmread(path)
    ds.PixelData = np.full((8, 8), 444, dtype="<i2").tobytes()
    ds.save_as(path, enforce_file_format=True)
    changed = _load(moved)
    assert key(changed) != version
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
    ds.save_as(path, enforce_file_format=True)
    repaired = _load(moved)
    assert key(repaired) not in {key(changed), version}
    view = create_view(repaired.series_id, "Stack")
    frame, snapshot = snapshot_for(view, index=missing)
    assert np.all(np.frombuffer(frame.pixels, "<f4") == 444)
    assert viewer_service._get_series_volume(repaired).shape[0] == 3
    report = export(view, snapshot, "dicom-sr")
    refs = [e.value for e in report.iterall() if e.keyword == "ReferencedSOPInstanceUID"]
    assert ds.SOPInstanceUID in refs and len(set(refs)) == 1


@pytest.mark.parametrize("kind", ["dicom-sr", "dicom-gsps"])
def test_duplicate_sop_with_different_pixels_is_visible_but_not_a_unique_reference(tmp_path, kind):
    paths = _slices(tmp_path)
    ds = dcmread(paths[1])
    ds.SOPInstanceUID = dcmread(paths[0]).SOPInstanceUID
    ds.save_as(paths[1], enforce_file_format=True)
    series = _load(tmp_path)
    assert series.ambiguous_sop_instance_uids == {ds.SOPInstanceUID}
    view = create_view(series.series_id, "Stack")
    for index in (0, 1):
        frame, snapshot = snapshot_for(view, index=index)
        assert set(np.frombuffer(frame.pixels, "<f4")) == {111 * (index + 1)}
        with pytest.raises(HTTPException, match="duplicate SOPInstanceUID") as error:
            export(view, snapshot, kind)
        assert error.value.status_code == 409
    _, valid = snapshot_for(view, index=2)
    assert export(view, valid, kind).SOPInstanceUID


def test_multivalued_instance_identifier_is_not_a_reference(tmp_path):
    paths = _slices(tmp_path)
    ds = dcmread(paths[1])
    ds.SOPInstanceUID = [ds.SOPInstanceUID, dcmread(paths[0]).SOPInstanceUID]
    ds.save_as(paths[1])
    series = _load(tmp_path)
    assert not series.instances[1].sop_instance_uid
    view = create_view(series.series_id, "Stack")
    with pytest.raises(HTTPException, match="SOPInstanceUID"):
        _sample(view, 1)
    with pytest.raises(HTTPException, match="SOPInstanceUID"):
        viewer_service._get_series_volume(series)


@pytest.mark.parametrize("index", [-1, 3])
def test_outdated_stack_index_cannot_fall_back_to_first_sop_for_export(tmp_path, index):
    _slices(tmp_path)
    view = create_view(_load(tmp_path).series_id, "Stack")
    view.current_index = index
    with pytest.raises(HTTPException) as error:
        viewer_service._get_export_reference_dataset(view)
    assert error.value.status_code == 409


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_missing_instance_and_storage_classes_leave_an_explicit_gap(tmp_path, missing):
    paths = _slices(tmp_path)
    ds = dcmread(paths[missing])
    del ds.SOPInstanceUID, ds.SOPClassUID
    del ds.file_meta.MediaStorageSOPInstanceUID, ds.file_meta.MediaStorageSOPClassUID
    ds.save_as(paths[missing])
    series = _load(tmp_path)
    assert len(series.instances) == 3 and not series.instances[missing].sop_instance_uid
    view = create_view(series.series_id, "Stack")
    with pytest.raises(HTTPException, match="SOPInstanceUID"):
        _sample(view, missing)
    with pytest.raises(HTTPException, match="SOPInstanceUID"):
        viewer_service._get_series_volume(series)


def test_remote_scroll_to_unidentified_slice_keeps_last_good_position(tmp_path):
    from app.schemas.view import ViewOperationRequest

    _slices(tmp_path, 1)
    view = create_view(_load(tmp_path).series_id, "Stack")
    viewer_service.snapshot_view_by_id_for_render(view.view_id)
    view.current_index = 0
    request = ViewOperationRequest(viewId=view.view_id, opType="scroll", delta=1)
    with pytest.raises(HTTPException, match="SOPInstanceUID") as error:
        viewer_service.handle_view_operation(request, defer_render=True)
    assert error.value.status_code == 400 and view.current_index == 0
    viewer_service.handle_view_operation(request.model_copy(update={"delta": 2}), defer_render=True)
    assert view.current_index == 2
    assert np.all(np.frombuffer(_sample(view, 2).pixels, "<f4") == 333)


def test_missing_middle_mr_uid_does_not_hide_good_neighbors_on_first_open(tmp_path):
    from tests.support.dicom_phantoms import write_mr_series

    paths = write_mr_series(tmp_path, np.arange(192).reshape(3, 8, 8), slope=1)
    ds = dcmread(paths[1])
    del ds.SOPInstanceUID
    ds.save_as(paths[1], enforce_file_format=True)
    view = create_view(_load(tmp_path).series_id, "Stack")
    first = viewer_service.render_view_by_id(view.view_id, image_format="png")
    assert first.meta.slice_info.current in {0, 2}
    for index in (0, 2):
        assert _sample(view, index).header.metadata["sourceSopInstanceUid"] == dcmread(paths[index]).SOPInstanceUID
    with pytest.raises(HTTPException, match="SOPInstanceUID"):
        _sample(view, 1)
