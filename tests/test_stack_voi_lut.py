"""Exercise the same modality values through remote, numeric and GSPS paths."""
from io import BytesIO

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.dataset import Dataset
from pydicom.pixels import apply_voi

from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewOperationRequest
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_numeric_dicom_export import export, snapshot_for
from tests.test_numeric_slice import create_view


@pytest.fixture
def lut_view(tmp_path):
    data = np.tile(np.repeat(np.arange(8), 8), (3, 64, 1))
    series = write_ct_series(tmp_path, data, spacing_zyx_mm=(1, 1, 1))
    for path in series.paths:
        ds = pydicom.dcmread(path)
        del ds.WindowCenter, ds.WindowWidth
        table = Dataset()
        table.add_new(0x00283002, "SS", [4, 2, 8])
        table.add_new(0x00283006, "OW", bytes([12, 23, 201, 231]))
        ds.VOILUTSequence = [table]
        ds.save_as(path, enforce_file_format=True)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    view = create_view(loaded.series_list[0].series_id, "Stack")
    view.width = view.height = 64
    return view


def rendered(view):
    frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
    gray = np.asarray(Image.open(BytesIO(frame.image_bytes)).convert("L"))
    return gray[32, 4::8].tolist()


def test_stack_uses_lut_until_explicit_window_and_restores_on_reset(lut_view):
    view = lut_view
    expected = [12, 12, 12, 23, 201, 231, 231, 231]
    assert rendered(view) == expected
    frame, _ = snapshot_for(view)
    assert frame.header.metadata["voiLut"] == {"first": 2, "values": [12, 23, 201, 231]}
    assert frame.header.metadata["windowFunction"] == "LUT"
    values = np.frombuffer(frame.pixels, dtype="<f4").reshape(64, 64)
    np.testing.assert_array_equal(values[32, 4::8], np.arange(8))
    for op, args in [("window", {"ww": 7, "wl": 3.5}), ("reset", {})]:
        viewer_service.handle_view_operation(
            ViewOperationRequest(viewId=view.view_id, opType=op, **args), workspace_id=view.workspace_id)
        frame, _ = snapshot_for(view)
        assert ("voiLut" in frame.header.metadata) == (op == "reset")
        if op == "reset":
            assert rendered(view) == expected
        else:
            assert rendered(view)[0] == 0


def test_numeric_gsps_keeps_the_displayed_lut(lut_view):
    _, snapshot = snapshot_for(lut_view)
    snapshot.display.layers["image"].window_function = "LUT"
    voi = export(lut_view, snapshot, "dicom-gsps").SoftcopyVOILUTSequence[0]
    assert "WindowCenter" not in voi and "WindowWidth" not in voi
    assert "VOILUTFunction" not in voi
    table = voi.VOILUTSequence[0]
    assert list(table.LUTDescriptor) == [4, 2, 16]
    np.testing.assert_array_equal(apply_voi(np.arange(2, 6), voi), np.array([12, 23, 201, 231]) * 257)


def test_thumbnail_and_montage_default_to_source_lut_and_allow_manual_override(lut_view):
    series = lut_view.series_id
    expected = [12, 12, 12, 23, 201, 231, 231, 231]

    def centers(image_bytes):
        image = np.asarray(Image.open(BytesIO(image_bytes)).convert("L"))
        return image[image.shape[0] // 2, image.shape[1] // 16::image.shape[1] // 8]

    np.testing.assert_allclose(centers(series_registry.get_series_thumbnail_png(series)), expected, atol=1)
    assert viewer_service.get_montage_display_config(series).source_voi_lut
    tile = series_registry.get_montage_tile_webp
    np.testing.assert_array_equal(centers(tile(series, 0)), expected)
    assert centers(tile(series, 0, window_width=7, window_center=3.5))[0] < 3
    np.testing.assert_allclose(centers(tile(series, 0, render_intent="preview")), expected, atol=3)


def test_remote_gsps_uses_active_source_table_only(lut_view):
    from app.schemas.view import ViewExportOverlaysPayload
    from app.services.dicom_gsps_export_service import build_gsps_dicom_bytes

    overlays = ViewExportOverlaysPayload(annotations=[dict(
        annotationId="a", toolType="arrow", points=[dict(x=.1, y=.2), dict(x=.6, y=.7)], text="A",
    )])
    reference = viewer_service._get_export_reference_dataset(lut_view)

    def export_remote():
        return pydicom.dcmread(BytesIO(build_gsps_dicom_bytes(lut_view, overlays, reference)))

    voi = export_remote().SoftcopyVOILUTSequence[0]
    np.testing.assert_array_equal(apply_voi(np.arange(2, 6), voi), np.array([12, 23, 201, 231]) * 257)
    viewer_service.handle_view_operation(
        ViewOperationRequest(viewId=lut_view.view_id, opType="window", ww=7, wl=3.5),
        workspace_id=lut_view.workspace_id,
    )
    assert "SoftcopyVOILUTSequence" not in export_remote()


def test_remote_window_only_reset_restores_table_without_resetting_view(lut_view):
    view = lut_view
    rendered(view)
    view.zoom = 1.25

    def set_window(action):
        viewer_service.handle_view_operation(
            ViewOperationRequest(viewId=view.view_id, opType="window", subOpType=action, ww=7, wl=3.5),
            workspace_id=view.workspace_id,
        )
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
        return frame.meta.corner_info.tags["windowLevel"]

    assert set_window(None) != ["VOI LUT"]
    assert set_window("restoreSourceWindow") == ["VOI LUT"]
    assert view.zoom == 1.25
    view.zoom = 1
    assert rendered(view) == [12, 12, 12, 23, 201, 231, 231, 231]


@pytest.mark.parametrize("turnaround", [False, True])
def test_zero_window_delta_keeps_the_original_lut_selection(lut_view, turnaround):
    view = lut_view

    def drag(action, dx=0):
        payload = ViewOperationRequest(viewId=view.view_id, opType="window", actionType=action,
                                       interactionId="window-drag", canvasWidth=64, canvasHeight=64, x=dx, y=0)
        viewer_service.handle_view_operation(payload, workspace_id=view.workspace_id)

    initial = rendered(view)
    drag("start")
    if turnaround:
        drag("move", 100)
        assert rendered(view) != initial
    drag("end")
    assert rendered(view) == initial
    meta = snapshot_for(view)[0].header.metadata
    assert meta["windowFunction"] == "LUT"
    assert meta["sourceWindow"] == {"ww": 7, "wl": 3.5, "windowFunction": "LINEAR_EXACT"}
    assert "declaredWindow" not in meta

    # An explicitly chosen window, even with the same numbers, exits the LUT.
    viewer_service.handle_view_operation(
        ViewOperationRequest(viewId=view.view_id, opType="window", ww=7, wl=3.5),
        workspace_id=view.workspace_id,
    )
    manual = rendered(view)
    assert manual != initial
    drag("start")
    drag("move", 100)
    drag("end")
    assert rendered(view) == manual
    assert "voiLut" not in snapshot_for(view)[0].header.metadata


def test_selecting_the_same_manual_template_after_window_reset_exits_the_table(lut_view):
    view = lut_view
    initial = rendered(view)
    original = snapshot_for(view)[0].header.metadata
    assert original["windowFunction"] == "LUT"
    template = original["window_info"]
    for restore in (False, True, False):
        viewer_service.handle_view_operation(
            ViewOperationRequest(viewId=view.view_id, opType="window", **template,
                                 subOpType="restoreSourceWindow" if restore else None), workspace_id=view.workspace_id,
        )
        current = snapshot_for(view)[0].header.metadata
        assert current["window_info"] == template
        assert current["sourceWindow"] == original["sourceWindow"]
        assert current["windowFunction"] == ("LUT" if restore else "LINEAR_EXACT")
        assert ("voiLut" in current) is restore
        assert (rendered(view) == initial) is restore
