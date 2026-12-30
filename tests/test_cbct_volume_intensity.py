"""Scanner-scaled CBCT must use measured values, not hard-coded HU anchors."""
from io import BytesIO

import numpy as np
from PIL import Image
from pydicom import dcmread
import pytest

from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewOperationRequest
from app.services import viewer_service as viewer_api
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from app.services.volume_render_config import build_volume_intensity_stats
from app.services.volume_rendering.vtk_surface_renderer import VtkSurfaceRenderer
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer
from tests.support.dicom_phantoms import write_ct_series
from tests.test_dicom_calculation_truth import clear_viewer_state
from tests.test_mr_volume_intensity import mr_phantom
from tests.test_numeric_slice import create_view


@pytest.mark.parametrize("modality", ["CBCT", "MR", "DX", "", None])
def test_contrast_span_alone_is_not_evidence_of_ct_calibration(modality):
    sample = np.full((3, 24, 24), -1000., np.float32)
    sample[:, 8:16, 8:16] = 400
    assert not build_volume_intensity_stats(sample, modality=modality).is_ct_hu
    assert build_volume_intensity_stats(sample, modality="CT").is_ct_hu


@pytest.mark.parametrize(("slope", "intercept"), [(1.75, 6400.125), (.001, -20.), (.0000025, 0.)])
def test_cbct_volume_and_surface_follow_source_scale_without_changing_manual_values(
    tmp_path, clear_viewer_state, monkeypatch, slope, intercept,
):
    stored = mr_phantom()
    source = write_ct_series(tmp_path, stored)
    for filename in source.paths:
        ds = dcmread(filename)
        ds.Modality = "CBCT"
        ds.RescaleIntercept = intercept
        ds.RescaleSlope = slope
        ds.WindowWidth = 12500 * slope
        ds.WindowCenter = intercept + 4983 * slope
        ds.save_as(filename, enforce_file_format=True)
    registered = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    view = create_view(registered.series_id, "3D")
    engine, surface = VtkVolumeRenderer(), VtkSurfaceRenderer()
    monkeypatch.setattr(viewer_api, "_get_vtk_volume_renderer", lambda: engine)
    monkeypatch.setattr(viewer_api, "_get_vtk_surface_renderer", lambda: surface)
    monkeypatch.setattr(viewer_service, "_warm_surface_preview_session", lambda *_: None)
    viewer_service._initialize_3d_viewport(view)
    view.is_initialized = True
    expected_min = float(np.float32(intercept))
    expected_max = float(np.float32(stored.max() * slope + intercept))

    def current():
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
        raw = np.asarray(Image.open(BytesIO(frame.image_bytes)).convert("RGB"))
        visible = raw.max(axis=-1) > 14
        assert .002 < np.mean(visible) < .3
        assert frame.meta.volume_value_unit is None
        assert not frame.meta.volume_render_options.supports_remove_bed
        exported = viewer_service.export_view_by_id(view.view_id, "dicom", expected_frame_id=frame.meta.frame_id)
        np.testing.assert_array_equal(dcmread(BytesIO(exported.file_bytes)).pixel_array, raw)
        return frame.meta, raw

    try:
        meta, first = current()
        assert meta.volume_preset == "cbctRealist"
        cfg = meta.volume_config.model_dump(by_alias=True)
        for layer in cfg["layers"]:
            if layer["enabled"]:
                assert expected_min < layer["wl"] <= expected_max
        viewer_service._handle_volume_config(view, ViewOperationRequest(
            viewId=view.view_id, opType="volumeConfig", volumeConfig=cfg,
        ))
        replay, second = current()
        np.testing.assert_array_equal(first, second)
        assert replay.volume_config.model_dump(by_alias=True) == cfg
        viewer_service._handle_render_3d_mode(view, ViewOperationRequest(
            viewId=view.view_id, opType="render3dMode", render3dMode="surface",
        ))
        automatic, _ = current()
        threshold = automatic.surface_config.iso_value
        assert expected_min < threshold < expected_max
        viewer_service._handle_surface_config(view, ViewOperationRequest(
            viewId=view.view_id, opType="surfaceConfig", surfaceConfig={"smoothing": .11},
        ))
        adjusted, _ = current()
        assert adjusted.surface_config.iso_value == threshold
        assert adjusted.surface_config.smoothing == .11
        assert view.surface_render_config["isoValue"] == threshold
    finally:
        surface.drop_session(view.view_id)
        engine.drop_session(view.view_id)
