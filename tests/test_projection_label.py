"""The corner label follows the actual renderer and blend, not the preset name."""

from copy import deepcopy
from io import BytesIO

import numpy as np
from PIL import Image
from pydicom import dcmread
import pytest

from app.schemas.dicom import LoadFolderRequest
from app.services import viewer_service as viewer_api
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from app.services.volume_rendering.vtk_surface_renderer import VtkSurfaceRenderer
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer
from tests.support.dicom_phantoms import write_ct_series, write_mr_series, write_pet_bqml_series
from tests.test_dicom_calculation_truth import clear_viewer_state
from tests.test_mr_volume_intensity import mr_phantom
from tests.test_numeric_slice import create_view


@pytest.mark.parametrize(("modality", "preset", "manual_blend", "mode", "label"), [
    ("CT", "mip", None, "volume", "3D MIP"),
    ("CT", "bone", "mip", "volume", "3D MIP"),
    ("CT", "mip", "absent", "volume", "3D VR"),
    ("CT", "mip", "mip", "surface", "3D SR"),
    ("MR", "mrDefault", None, "volume", "3D VR"),
    ("MR", "mrMip", None, "volume", "3D MIP"),
    ("MR", "mrAngio", None, "volume", "3D MIP"),
    ("PT", "bone", "mip", "volume", "PET MIP"),
    ("PT", "bone", "composite", "volume", "PET VR"),
])
def test_real_3d_display_and_secondary_capture(
    tmp_path, clear_viewer_state, monkeypatch, modality, preset, manual_blend, mode, label,
):
    stored = mr_phantom()
    if modality == "MR":
        write_mr_series(tmp_path, stored)
    elif modality == "PT":
        write_pet_bqml_series(tmp_path, stored)
    else:
        write_ct_series(tmp_path, np.where(stored, stored // 20 + 200, -1000))
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    view = create_view(series.series_id, "3D")
    volume, surface = VtkVolumeRenderer(), VtkSurfaceRenderer()
    monkeypatch.setattr(viewer_api, "_get_vtk_volume_renderer", lambda: volume)
    monkeypatch.setattr(viewer_api, "_get_vtk_surface_renderer", lambda: surface)
    monkeypatch.setattr(viewer_service, "_warm_surface_preview_session", lambda *_: None)
    viewer_service._initialize_3d_viewport(view)
    view.is_initialized = True
    view.render_3d_mode = mode
    view.volume_preset = preset
    if manual_blend is not None:
        view.volume_render_config_source = "manual"
        config = deepcopy(view.volume_render_config)
        config["preset"] = preset
        if manual_blend == "absent":
            config.pop("blendMode")
        else:
            config["blendMode"] = manual_blend
        view.volume_render_config = config
    try:
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
        assert frame.meta.corner_info.top_left[0] == label
        assert frame.meta.corner_info.tags["viewportLocation"] == [label]
        if mode == "volume":
            is_mip = frame.meta.volume_config.blend_mode == "mip"
            assert is_mip == label.endswith("MIP")
            if is_mip and modality == "CT" and manual_blend is None:
                assert np.asarray(Image.open(BytesIO(frame.image_bytes)).convert("RGB")).any()
        artifact = viewer_service.export_view_by_id(view.view_id, "dicom", expected_frame_id=frame.meta.frame_id)
        sc = dcmread(BytesIO(artifact.file_bytes))
        assert sc.SeriesDescription == "Exported 3D"
        np.testing.assert_array_equal(sc.pixel_array, np.asarray(Image.open(BytesIO(frame.image_bytes)).convert("RGB")))
    finally:
        surface.drop_session(view.view_id)
        volume.drop_session(view.view_id)
