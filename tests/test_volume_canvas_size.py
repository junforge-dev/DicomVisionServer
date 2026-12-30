"""A 3D still or video preview describes the original viewport, not the encoded raster."""
from io import BytesIO

from PIL import Image
import pytest

from app.services import viewer_service as viewer_api
from app.services.viewer_service import viewer_service
from app.services.volume_rendering.vtk_surface_renderer import VtkSurfaceRenderer
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer
from app.sockets.runtime import RenderRequest, ViewSocketHub
from tests.test_dicom_calculation_truth import clear_viewer_state
from tests.test_legacy_raster_orientation import landmark_series
from tests.test_numeric_slice import create_view


@pytest.mark.parametrize("kind", ["Stack", "AX", "PET"])
def test_slice_images_keep_the_existing_wire_shape(landmark_series, kind):
    view = create_view(landmark_series["PT" if kind == "PET" else "CT"], kind)
    result = viewer_service.render_view_by_id(view.view_id, image_format="png")
    assert "canvasSize" not in ViewSocketHub.build_image_update_payload(result.meta, RenderRequest())


@pytest.mark.parametrize("modality,mode,viewport,still_size,preview_size", [
    ("CT", "volume", (384, 288), (480, 360), (384, 288)),
    ("CT", "surface", (384, 288), (480, 360), (192, 144)),
    ("PT", "volume", (385, 321), (481, 401), (385, 321)),
    ("CT", "volume", (960, 640), (1200, 800), (720, 480)),
])
def test_volume_metadata_tracks_snapshot_even_after_resize(
    landmark_series, monkeypatch, modality, mode, viewport, still_size, preview_size,
):
    view = create_view(landmark_series[modality], "3D")
    view.width, view.height = viewport
    viewer_service._initialize_3d_viewport(view)
    view.is_initialized = True
    view.render_3d_mode = mode
    renderer = VtkVolumeRenderer() if mode == "volume" else VtkSurfaceRenderer()
    monkeypatch.setattr(viewer_api, f"_get_vtk_{mode}_renderer", lambda: renderer)
    monkeypatch.setattr(viewer_service, "_warm_surface_preview_session", lambda *_: None)
    try:
        snapshot = viewer_service.snapshot_view_by_id_for_render(view.view_id)
        view.width, view.height = reversed(viewport)
        for preview, raw, expected in ((False, False, still_size), (True, False, preview_size), (True, True, preview_size)):
            frame = viewer_service.render_view_snapshot(
                snapshot, image_format="png", fast_preview=preview, raw_3d_output=raw,
            )
            image = frame.raw_image if raw else Image.open(BytesIO(frame.image_bytes))
            assert image.size == expected
            header = ViewSocketHub.build_image_update_payload(
                frame.meta, RenderRequest(fast_preview=preview, metadata_mode="stack-geometry-preview" if preview else "full"),
            )
            assert header["canvasSize"] == {"width": viewport[0], "height": viewport[1]}
            assert header["fastPreview"] == preview
    finally:
        renderer.drop_session(view.view_id)
