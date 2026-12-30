"""A valid grid alone cannot establish the units of a volume."""
import numpy as np
import pydicom
import pytest
from fastapi import HTTPException
from pydicom.dataset import Dataset

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.services.dicom_cache import dicom_cache
from app.services.dicom_compatibility import build_series_view_capabilities, get_series_volume_compatibility
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_mr_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture(autouse=True)
def clear_state():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def series_with(root, modality, change):
    ramp = np.arange(3 * 6 * 8, dtype=np.int16).reshape(3, 6, 8)
    paths = write_mr_series(root, ramp, slope=2, intercept=10, window=(4, 2000))
    for n, path in enumerate(paths):
        ds = pydicom.dcmread(path)
        ds.RescaleType = "ADC" if modality == "MR" else "HU"
        if modality != "MR":
            ds.Modality = modality
            ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
        change(ds, n)
        ds.save_as(path, enforce_file_format=True)
    result = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)))
    assert len(result.series_list) == 1
    return series_registry.get(result.series_list[0].series_id), ramp


def assert_stack_only(series):
    caps = build_series_view_capabilities(series)
    assert caps["stack"].supported
    assert not caps["mpr"].supported and not caps["3d"].supported
    for kind in ("AX", "MPR", "3D"):
        with pytest.raises(HTTPException) as caught:
            create_view(series.series_id, kind)
        assert caught.value.status_code == 422


def frame_for(series, kind="Stack"):
    view = create_view(series.series_id, kind)
    # Stack chooses a representative image by content, not necessarily the middle one.
    request = SliceRequest(viewId=view.view_id, sliceIndex=1 if kind == "Stack" else None)
    frame = request_slice(viewer_service, request, view.workspace_id)
    return frame.header.layers[0].unit, np.frombuffer(frame.pixels, dtype="<f4").reshape(6, 8)


@pytest.mark.parametrize("modality", ["CBCT", "OT", "MR"])
@pytest.mark.parametrize("unit", ["Bq/ml", "", "native"])
def test_each_stack_plane_retains_its_unit_and_mixed_grids_are_blocked(tmp_path, modality, unit):
    def change(ds, n):
        if unit == "native":
            del ds.RescaleType
            ds.Units = "CNTS" if n == 1 else "BQML"
        elif n == 1:
            if unit:
                ds.RescaleType = unit
            else:
                del ds.RescaleType

    series, raw = series_with(tmp_path, modality, change)
    label, plane = frame_for(series)
    assert label == ("CNTS" if unit == "native" else unit or ("a.u." if modality == "MR" else None))
    np.testing.assert_array_equal(plane, raw[1] * 2 + 10)
    assert_stack_only(series)


@pytest.mark.parametrize("modality", ["CBCT", "MR"])
@pytest.mark.parametrize("defect", ["slope", "intercept", "both", "zero", "nonfinite"])
def test_bad_calibration_keeps_a_browsable_unscaled_plane(tmp_path, modality, defect):
    def change(ds, n):
        if n != 1:
            return
        if defect in ("slope", "both"):
            del ds.RescaleSlope
        if defect in ("intercept", "both"):
            del ds.RescaleIntercept
        if defect in ("zero", "nonfinite"):
            ds.RescaleSlope = 0 if defect == "zero" else "NaN"

    series, raw = series_with(tmp_path, modality, change)
    label, plane = frame_for(series)
    assert label == "a.u."
    np.testing.assert_array_equal(plane, raw[1])
    inst = series.instances[1]
    cached = dicom_cache.get(None, inst.path)
    assert cached.window_center != 2000
    assert get_series_volume_compatibility(series).blocked_code == "invalid-scalar-calibration"
    assert_stack_only(series)


@pytest.mark.parametrize("modality", ["CBCT", "MR"])
def test_same_units_may_use_different_per_slice_scaling(tmp_path, modality):
    def change(ds, n):
        ds.RescaleSlope, ds.RescaleIntercept = n + 2, -n

    series, raw = series_with(tmp_path, modality, change)
    assert get_series_volume_compatibility(series).supported
    for kind in ("Stack", "AX"):
        unit, plane = frame_for(series, kind)
        assert unit == ("ADC" if modality == "MR" else "HU")
        np.testing.assert_array_equal(plane, raw[1] * 3 - 1)


@pytest.mark.parametrize("modality", ["CBCT", "MR"])
def test_signed_lut_is_clipped_in_wide_arithmetic_on_stack_and_mpr(tmp_path, modality):
    def change(ds, n):
        del ds.RescaleType, ds.RescaleSlope, ds.RescaleIntercept
        ds.PixelData = np.tile(np.array([-32768, -32767, -32766, -1, 0, 1, 30000, 32767], "<i2"), (6, 1)).tobytes()
        lut = Dataset()
        lut.LUTDescriptor = [3, -32768, 16]
        lut.ModalityLUTType = "OD"
        lut.LUTData = np.array([10, 20, 30], dtype="<u2").tobytes()
        ds.ModalityLUTSequence = [lut]

    series, _ = series_with(tmp_path, modality, change)
    for kind in ("Stack", "AX"):
        unit, plane = frame_for(series, kind)
        assert unit == "OD"
        np.testing.assert_array_equal(plane, np.tile([10., 20., 30., 30., 30., 30., 30., 30.], (6, 1)))

@pytest.mark.parametrize("padding", [False, True])
def test_overflow_is_rejected_only_for_non_padding_samples(tmp_path, padding):
    def change(ds, n):
        if n != 1:
            return
        raw = np.ones((6, 8), dtype="<i2")
        raw[:, 0] = 7
        ds.PixelData = raw.tobytes()
        ds.RescaleSlope = "1e38"
        if padding:
            ds.add_new(0x00280120, "SS", 7)

    series, _ = series_with(tmp_path, "OT", change)
    if not padding:
        with pytest.raises(HTTPException) as caught:
            dicom_cache.get(None, series.instances[1].path)
        assert caught.value.status_code == 422
    else:
        cached = dicom_cache.get(None, series.instances[1].path)
        assert np.isfinite(cached.pixel_max)
        assert cached.pixel_min == cached.pixel_max


@pytest.mark.parametrize("modality", ["CT", "CBCT", "MR"])
@pytest.mark.parametrize("numeric", [True, False])
def test_cross_unit_navigation_uses_the_target_window_without_mutating_prefetch(tmp_path, modality, numeric):
    import io
    from PIL import Image
    from app.schemas.view import ViewOperationRequest

    ramp = np.tile(np.array([0, 25, 55, 100, 130, 170, 200, 255], "<i2"), (6, 1))

    def change(ds, n):
        ds.RescaleType = "HU" if n != 2 else "Bq/ml"
        ds.RescaleSlope, ds.RescaleIntercept = 1, (1024 if n == 2 else 0)
        ds.WindowWidth, ds.WindowCenter = 256, (1152 if n == 2 else 128)
        ds.PixelData = ramp.tobytes()

    series, _ = series_with(tmp_path, modality, change)
    view = create_view(series.series_id, "Stack")

    def operate(**kwargs):
        return viewer_service.handle_view_operation(ViewOperationRequest(viewId=view.view_id, **kwargs), defer_render=True)

    def render():
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
        return frame.meta.window_info, np.asarray(Image.open(io.BytesIO(frame.image_bytes)).convert("L"))

    viewer_service.snapshot_view_by_id_for_render(view.view_id)
    operate(opType="scroll", delta=-3)
    base_window, expected = render()
    assert (base_window.ww, base_window.wl) == (256, 128)
    operate(opType="window", ww=120, wl=60)
    operate(opType="scroll", delta=1)
    hand, _ = render()
    assert (hand.ww, hand.wl) == (120, 60)
    assert not view.prefer_voi_lut

    if numeric:
        sampled = request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=2), view.workspace_id)
        assert sampled.header.layers[0].unit == "Bq/ml"
        assert sampled.header.metadata["window_info"] == {"ww": 256, "wl": 1152}
        np.testing.assert_array_equal(np.frombuffer(sampled.pixels, "<f4").reshape(ramp.shape), ramp + 1024)
        assert (view.current_index, view.window_width, view.window_center) == (1, 120, 60)
        context = dict(frameId=sampled.header.frame_id, dataVersion=sampled.header.data_version,
                       sliceIndex=2, navigationGeneration=1)
        operate(opType="annotation", subOpType="arrow", actionType="end", sliceIndex=2,
                points=[{"x": .2, "y": .3}, {"x": .6, "y": .7}], numericSliceContext=context)
    else:
        operate(opType="scroll", delta=1)

    assert (view.current_index, view.window_width, view.window_center) == (2, 256, 1152)
    assert view.prefer_voi_lut
    switched, actual = render()
    assert (switched.ww, switched.wl) == (256, 1152)
    if not numeric:
        np.testing.assert_array_equal(expected, actual)
    operate(opType="scroll", delta=-1)
    restored, _ = render()
    assert (restored.ww, restored.wl) == (256, 128)


@pytest.mark.parametrize("rule", ["stored", "native", "same"])
def test_numeric_window_domain_distinguishes_identically_labelled_values(tmp_path, rule):
    def change(ds, n):
        ds.RescaleSlope = n + 1
        if rule == "stored":
            ds.RescaleType = "US"
            if n == 2:
                del ds.RescaleSlope
        elif rule == "native":
            ds.Units = "CNTS" if n == 2 else "BQML"

    series, _ = series_with(tmp_path, "MR", change)
    view = create_view(series.series_id, "Stack")

    def read(n):
        request = SliceRequest(viewId=view.view_id, sliceIndex=n)
        header = request_slice(viewer_service, request, view.workspace_id).header
        domain = header.metadata["windowDomain"]
        assert isinstance(domain, str) and domain.isdecimal()
        snapshot = viewer_service.snapshot_view_by_id_for_render(view.view_id)
        snapshot.current_index = n
        remote = viewer_service.render_view_snapshot(snapshot, image_format="png", fast_preview=n == 1)
        assert remote.meta.model_dump(by_alias=True)["windowDomain"] == domain
        return header.layers[0].unit, domain

    last = read(2)
    first = read(0)
    assert first == read(1)
    assert last == read(2)
    assert last[0] == first[0]
    assert (last[1] == first[1]) == (rule == "same")


def test_remote_stack_restore_keeps_the_current_domain_slice_and_presentation(tmp_path):
    from app.schemas.view import ViewOperationRequest

    def change(ds, n):
        ds.RescaleType = "HU" if n != 2 else "Bq/ml"
        ds.RescaleSlope, ds.RescaleIntercept = 1, (1024 if n == 2 else 0)
        ds.WindowWidth, ds.WindowCenter = (700, 1152) if n == 2 else (400, 40)

    series, _ = series_with(tmp_path, "CT", change)
    view = create_view(series.series_id, "Stack")

    def operate(**kwargs):
        payload = ViewOperationRequest(viewId=view.view_id, **kwargs)
        viewer_service.handle_view_operation(payload, defer_render=True)

    def render():
        return viewer_service.render_view_by_id(view.view_id, image_format="png")

    def presentation():
        return (view.current_index, view.zoom, view.offset_x, view.offset_y, view.rotation_degrees,
                view.hor_flip, view.ver_flip, view.pseudocolor_preset)

    viewer_service.snapshot_view_by_id_for_render(view.view_id)
    operate(opType="scroll", delta=-3)
    operate(opType="window", ww=1500, wl=-600)
    lung = render()
    operate(opType="scroll", delta=2)
    view.zoom *= 1.25
    view.offset_x, view.offset_y = 4, -2
    view.rotation_degrees, view.hor_flip = 90, True
    operate(opType="pseudocolor", pseudocolorPreset="bwinverse")
    original = render()
    state = presentation()
    assert state[0] == 2 and state[-1] == "bwinverse"
    assert original.meta.data_version == lung.meta.data_version
    assert original.meta.window_domain != lung.meta.window_domain
    target = original.meta.window_info
    assert (target.ww, target.wl) == (700, 1152)
    operate(opType="window", ww=30, wl=1030)
    assert render().image_bytes != original.image_bytes
    operate(opType="window", subOpType="restoreSourceWindow", ww=target.ww, wl=target.wl)
    restored = render()
    assert restored.meta.window_domain == original.meta.window_domain
    assert restored.meta.window_info == target
    assert restored.image_bytes == original.image_bytes
    assert presentation() == state
