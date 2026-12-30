"""Physical windows on scalar direct and reconstructed planes."""
from io import BytesIO

import numpy as np
import pydicom
import pytest
from PIL import Image

from app.models.viewer import ViewRecord
from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewOperationRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series, write_mr_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture(autouse=True)
def clear_state():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def _operation(view, **values):
    request = ViewOperationRequest(viewId=view.view_id, opType="window", **values)
    viewer_service.handle_view_operation(request, workspace_id=view.workspace_id)


def _drag(view, dx, dy):
    for phase in ("start", "end"):
        _operation(view, actionType=phase, interactionId="source-window",
                   x=0 if phase == "start" else dx, y=0 if phase == "start" else dy,
                   canvasWidth=1600, canvasHeight=200)


def _ct(tmp_path, width=.0147, center=0, function="LINEAR_EXACT"):
    phantom = write_ct_series(tmp_path, np.zeros((5, 12, 12)), spacing_zyx_mm=(1., 1., 1.))
    for path in phantom.paths:
        dcm = pydicom.dcmread(path)
        dcm.WindowWidth, dcm.WindowCenter = width, center
        if function:
            dcm.VOILUTFunction = function
        dcm.save_as(path, enforce_file_format=True)
    return series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0].series_id


def _sample(view, index=None):
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=index), view.workspace_id)
    assert np.all(np.frombuffer(frame.pixels, "<f4") == 0)
    return frame.header.metadata


@pytest.mark.parametrize("kind", ["Stack", "AX"])
def test_subunit_source_stays_reversible_over_successive_drags(tmp_path, kind):
    series_id = _ct(tmp_path)
    view = create_view(series_id, kind)
    peer = create_view(series_id, "COR") if kind == "AX" else view
    for target in (view, peer):
        _sample(target)
    _drag(view, 0, 0)
    assert (view.window_width, view.window_center) == (.0147, 0)
    _drag(view, 0, 1)
    assert view.window_width == .0147
    assert view.window_center == pytest.approx(-.0147 / 400)
    _drag(view, 400, 0)
    assert peer.window_width == pytest.approx(.0294)
    _drag(peer, -200, 0)
    assert view.window_width == pytest.approx(.0147)
    _operation(view, ww=4)
    _drag(peer, -900, 0)
    assert view.window_width == .0147
    _operation(peer, ww=.01)
    _drag(peer, 400, 0)
    _operation(view, wl=.1)
    _drag(view, -900, 0)
    assert peer.window_width == .01
    _operation(view, ww=5)
    _drag(peer, -900, 0)
    assert peer.window_width == .0147


@pytest.mark.parametrize("modality,start,sensitivity,floor", [
    ("CT", 1., .01, 1.), ("MR", .001, .0000025, .001),
    ("CT", .5, .5 / 400, .5), ("MR", .0001, .0001 / 400, .0001),
])
def test_scalar_drag_uses_origin_and_keeps_legacy_end(modality, start, sensitivity, floor):
    view = ViewRecord(view_id="v", series_id="s", view_type="Stack")
    view.window_width = start
    view.window_center = .2

    def drag(phase, x=0, y=0):
        request = ViewOperationRequest(viewId=view.view_id, opType="window", actionType=phase, x=x, y=y)
        viewer_service._handle_drag_window(view, request, modality=modality)

    drag("start")
    drag("move", -200)
    assert view.window_width == floor and view.prefer_voi_lut
    drag("move", 2, 3)
    drag("move", 10, 1)
    drag("end")
    assert view.window_width == pytest.approx(start + 10 * sensitivity)
    assert view.window_center == pytest.approx(.2 - sensitivity)
    assert not view.prefer_voi_lut
    assert view.drag_origin_window_width is view.drag_origin_window_center is None


@pytest.mark.parametrize("kind", ["Stack", "AX"])
@pytest.mark.parametrize(("function", "gray"), [
    (None, 255), ("LINEAR", 255), ("LINEAR_EXACT", 61), ("SIGMOID", 66),
])
def test_source_window_is_distinct_from_manual_values_and_recoverable(tmp_path, kind, function, gray):
    view = create_view(_ct(tmp_path, 1, .26, function), kind)
    original = dict(ww=1, wl=.26, windowFunction=function or "LINEAR")

    def check(active, value):
        meta = _sample(view)
        assert meta["sourceWindow"] == original
        assert "declaredWindow" not in meta
        assert meta["windowFunction"] == active
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
        im = Image.open(BytesIO(frame.image_bytes)).convert("L")
        assert im.getpixel((im.width // 2, im.height // 2)) == value

    check(original["windowFunction"], gray)
    _operation(view, ww=1, wl=.26)
    check(original["windowFunction"], gray)
    _operation(view, ww=4.25)
    check("LINEAR_EXACT", 111)
    _operation(view, ww=1)
    check(original["windowFunction"], gray)
    _operation(view, wl=np.nextafter(.26, 0))
    check("LINEAR_EXACT", 61)
    _operation(view, subOpType="restoreSourceWindow", ww=1, wl=.26)
    check(original["windowFunction"], gray)


def test_stack_source_window_tracks_requested_sop_not_live_or_prefetched_slices(tmp_path):
    files = write_ct_series(tmp_path, np.zeros((5, 12, 12))).paths
    for index, path in enumerate(files):
        ds = pydicom.dcmread(path)
        ds.WindowWidth, ds.WindowCenter = (1 if index != 4 else .125), .26
        ds.VOILUTFunction = "SIGMOID" if index >= 3 else "LINEAR"
        ds.save_as(path, enforce_file_format=True)
    sid = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0].series_id
    view = create_view(sid, "Stack")
    meta = _sample(view)
    assert meta["sourceWindow"] == dict(ww=1, wl=.26, windowFunction="LINEAR")
    _operation(view, ww=400, wl=40)
    for index in (4, 3, 2):
        other = _sample(view, index)
        assert other["sourceWindow"] == dict(ww=.125 if index == 4 else 1, wl=.26,
                                             windowFunction="SIGMOID" if index >= 3 else "LINEAR")
        assert other["window_info"] == {"ww": 400, "wl": 40}
        assert other["windowFunction"] == "LINEAR_EXACT"
    assert view.current_index == 2
    _drag(view, -1000, 0)
    assert view.window_width == 1
    viewer_service.handle_view_operation(ViewOperationRequest(viewId=view.view_id, opType="scroll", delta=2),
                                         workspace_id=view.workspace_id, defer_render=True)
    _drag(view, -1000, 0)
    assert view.window_width == .125


def test_mr_auto_window_and_reference_sigmoid_are_distinct(tmp_path):
    files = write_mr_series(tmp_path, np.zeros((5, 12, 12)), window=(3., 1.))
    for path in files:
        ds = pydicom.dcmread(path)
        ds.VOILUTFunction = "SIGMOID"
        ds.save_as(path, enforce_file_format=True)
    sid = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0].series_id
    view = create_view(sid, "AX")
    reset = dict(ww=.001, wl=0, windowFunction="LINEAR_EXACT")
    declared = dict(ww=3, wl=1, windowFunction="SIGMOID")
    assert _sample(view)["sourceWindow"] == reset
    _operation(view, ww=3, wl=1)
    meta = _sample(view)
    assert meta["windowFunction"] == "SIGMOID"
    assert meta["sourceWindow"] == reset and meta["declaredWindow"] == declared


@pytest.mark.parametrize("kind", ["Stack", "PET", "AX"])
def test_pt_keeps_its_own_unit_dependent_ranges(tmp_path, kind):
    write_pet_bqml_series(tmp_path, np.full((5, 12, 12), 1000))
    sid = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0].series_id
    view = create_view(sid, kind)
    meta = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id).header.metadata
    assert not {"sourceWindow", "declaredWindow"}.intersection(meta)


@pytest.mark.parametrize("kind", ["Stack", "AX"])
def test_same_identity_rescan_replaces_source_window_without_overwriting_the_manual_display(tmp_path, kind):
    sid = _ct(tmp_path, width=1, center=.26, function="LINEAR")
    view = create_view(sid, kind)
    assert _sample(view)["sourceWindow"]["ww"] == 1
    _operation(view, ww=400, wl=40)
    for instance in series_registry.get(sid).instances:
        ds = pydicom.dcmread(instance.path)
        ds.WindowWidth, ds.WindowCenter, ds.VOILUTFunction = .125, 0, "SIGMOID"
        ds.save_as(instance.path, enforce_file_format=True)
    result = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    assert result.series_list[0].series_id == sid
    after = _sample(view)
    assert after["sourceWindow"] == dict(ww=.125, wl=0, windowFunction="SIGMOID")
    assert after["window_info"] == dict(ww=400, wl=40)
    _drag(view, -1000, 0)
    assert view.window_width == .125


def test_checked_drag_fetches_a_deferred_source_outside_publication_locks(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from app.services import viewer_operation_handlers as handlers
    from app.services.window_target import commit_window

    view = create_view(_ct(tmp_path), "Stack")
    current = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id).header
    _operation(view, ww=400, wl=40)
    viewer_service.handle_view_operation(ViewOperationRequest(viewId=view.view_id, opType="scroll", delta=1),
                                         workspace_id=view.workspace_id, defer_render=True)
    active = False
    fetch = viewer_service._get_indexed_instance_and_cache

    @contextmanager
    def gate(*args):
        nonlocal active
        with commit_window(*args):
            active = True
            try:
                yield
            finally:
                active = False

    def read(*args):
        assert not active
        return fetch(*args)

    monkeypatch.setattr(handlers, "commit_window", gate)
    monkeypatch.setattr(viewer_service, "_get_indexed_instance_and_cache", read)
    for phase in ("start", "end"):
        _operation(view, actionType=phase, x=0 if phase == "start" else -900, y=0, interactionId="drag",
                   canvasWidth=128, canvasHeight=128, expectedDataVersion=current.data_version,
                   expectedWindowDomain=current.metadata["windowDomain"])
    assert view.window_width == .0147


def test_late_mpr_pane_does_not_replace_the_shared_window_or_an_ongoing_drag(tmp_path):
    series_id = _ct(tmp_path, width=1, center=.26, function="LINEAR")
    axial, coronal, sagittal = (create_view(series_id, pane) for pane in ("AX", "COR", "SAG"))
    _sample(axial)
    _operation(axial, ww=4.25, wl=.26)
    manual = _sample(coronal)
    assert manual["window_info"] == dict(ww=4.25, wl=.26)
    assert manual["windowFunction"] == "LINEAR_EXACT"
    assert manual["sourceWindow"] == dict(ww=1, wl=.26, windowFunction="LINEAR")

    def drag(phase, dx):
        _operation(axial, actionType=phase, interactionId="axial", x=dx, y=0, canvasWidth=320, canvasHeight=240)

    drag("start", 0)
    drag("move", 100)
    assert _sample(sagittal)["window_info"] == dict(ww=4.25 * 1.25, wl=.26)
    drag("end", 0)
    for pane in (axial, coronal, sagittal):
        assert _sample(pane)["window_info"] == manual["window_info"]
    viewer_service.handle_view_operation(ViewOperationRequest(viewId=coronal.view_id, opType="reset"))
    for pane in (axial, coronal, sagittal):
        reset = _sample(pane)
        assert reset["window_info"] == dict(ww=1, wl=.26)
        assert reset["windowFunction"] == "LINEAR"


@pytest.mark.parametrize("fields", [dict(ww=4.25, wl=.26), dict(ww=4.25)])
def test_mpr_window_before_first_frame_still_publishes_source_defaults(tmp_path, fields):
    view = create_view(_ct(tmp_path, width=1, center=.26, function="LINEAR"), "AX")
    _operation(view, **fields)
    first = _sample(view)
    assert first["window_info"] == dict(ww=4.25, wl=.26)
    assert first["sourceWindow"] == dict(ww=1, wl=.26, windowFunction="LINEAR")
    assert first["windowFunction"] == "LINEAR_EXACT"


def test_mpr_gesture_before_first_frame_starts_from_the_source_width(tmp_path):
    view = create_view(_ct(tmp_path, width=.0147, center=.002), "AX")
    _drag(view, 1, 0)
    first = _sample(view)
    assert first["window_info"]["ww"] == pytest.approx(.0147 * (401 / 400))
    assert first["window_info"]["wl"] == .002
    assert first["sourceWindow"] == dict(ww=.0147, wl=.002, windowFunction="LINEAR_EXACT")
