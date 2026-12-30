"""Non-HU isovalues must agree on the wire and in the VTK contour filter."""

from copy import deepcopy
from io import BytesIO

from fastapi import HTTPException
import numpy as np
from PIL import Image
from pydantic import ValidationError
import pytest

from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import SurfaceRenderConfig, ViewOperationRequest
from app.services import viewer_service as viewer_api
from app.services.series_registry import series_registry
from app.services.surface_render_config import create_adaptive_surface_render_config
from app.services.viewer_service import viewer_service
from app.services.volume_rendering.vtk_surface_renderer import VtkSurfaceRenderer
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer
from tests.support.dicom_phantoms import write_mr_series
from tests.test_dicom_calculation_truth import clear_viewer_state
from tests.test_mr_volume_intensity import mr_phantom
from tests.test_numeric_slice import create_view
from tests.test_volume_render_config import _series


def test_subunit_surface_threshold_matches_scaled_source_instead_of_rounding_above_it():
    source = mr_phantom().astype(np.float32)
    regular = create_adaptive_surface_render_config("bone", source, modality="MR")
    scaled = create_adaptive_surface_render_config("bone", source * 2.5e-6, modality="MR")
    assert 0 < scaled["isoValue"] < np.max(source) * 2.5e-6
    assert scaled["isoValue"] == pytest.approx(regular["isoValue"] * 2.5e-6)


@pytest.mark.parametrize("offset", [6400.125, -37000.5])
def test_mr_surface_matches_source_on_initial_volume_and_manual_render(
    tmp_path, clear_viewer_state, monkeypatch, offset,
):
    write_mr_series(tmp_path, mr_phantom(), slope=1.75, intercept=offset, window=(22000, offset + 8720.375))
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    view = create_view(loaded.series_id, "3D")
    engine, surface = VtkVolumeRenderer(), VtkSurfaceRenderer()
    monkeypatch.setattr(viewer_api, "_get_vtk_volume_renderer", lambda: engine)
    monkeypatch.setattr(viewer_api, "_get_vtk_surface_renderer", lambda: surface)
    monkeypatch.setattr(viewer_service, "_warm_surface_preview_session", lambda *_: None)
    contours = []
    original = surface._build_surface_mesh

    def capture(image_data, config):
        contours.append(config["isoValue"])
        return original(image_data, config)

    monkeypatch.setattr(surface, "_build_surface_mesh", capture)
    viewer_service._initialize_3d_viewport(view)
    view.is_initialized = True

    def render():
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png")
        assert "volumeValueUnit" not in frame.meta.model_dump(by_alias=True)
        assert np.asarray(Image.open(BytesIO(frame.image_bytes)).convert("RGB")).any()
        return frame.meta.surface_config.iso_value

    def set_iso(value):
        viewer_service._handle_surface_config(view, ViewOperationRequest(
            viewId=view.view_id, opType="surfaceConfig", surfaceConfig={"isoValue": value},
        ))

    try:
        automatic = render()
        assert offset < automatic < offset + 5000
        view.render_3d_mode = "surface"
        assert render() == automatic
        assert contours == [automatic]
        manual = offset + 8100.125
        set_iso(manual)
        assert render() == manual
        assert contours[-1] == manual
        before = deepcopy(view.surface_render_config)
        with pytest.raises(HTTPException) as exc:
            set_iso(offset - 1000)
        assert exc.value.status_code == 422
        assert view.surface_render_config == before
    finally:
        surface.drop_session(view.view_id)
        engine.drop_session(view.view_id)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), 1e90, -1e90])
def test_surface_threshold_must_be_finite_and_representable(invalid):
    with pytest.raises(ValidationError):
        SurfaceRenderConfig(isoValue=invalid)


@pytest.mark.parametrize("label", ["CT", "MR", "DX", ""])
def test_extended_threshold_requires_source_support_even_when_modality_is_missing(label, monkeypatch):
    from app.models.viewer import ViewRecord

    view = ViewRecord(view_id="surface", series_id="s", view_type="3D")
    source = _series(label)
    source.volume_cache_key = "a"
    monkeypatch.setattr(series_registry, "get", lambda *a, **kw: source)
    volume = np.array([[[np.nan, -1024.0], [0., 1400.]]])
    monkeypatch.setattr(viewer_service, "_get_series_volume", lambda _: volume)
    payload = ViewOperationRequest(viewId="surface", opType="surfaceConfig", surfaceConfig={"isoValue": 7695})
    with pytest.raises(HTTPException) as exc:
        viewer_service._handle_surface_config(view, payload)
    assert exc.value.status_code == 422
    assert view.render_3d_mode == "volume" and view.surface_render_config is None
    # A new source under a reused series ID must invalidate the previous bounds.
    source.volume_cache_key = "b"
    volume[0, 1, 1] = 32000.
    viewer_service._handle_surface_config(view, payload)
    assert view.surface_render_config["isoValue"] == 7695


@pytest.mark.parametrize(("kind", "minimum", "maximum", "outside"), [
    ("MR", 0., .03515625, 1.0),
    ("MR", -9612.5, -5602.0625, -40.0),
    ("CBCT", 6400.125, 21933.1875, 3900.0),
])
def test_manual_threshold_follows_the_source_including_negative_and_fractional_endpoints(
    monkeypatch, kind, minimum, maximum, outside,
):
    from app.models.viewer import ViewRecord

    view = ViewRecord(view_id="surface", series_id="s", view_type="3D")
    source = _series(kind)
    source.volume_cache_key = "source"
    monkeypatch.setattr(series_registry, "get", lambda *a, **kw: source)
    pixels = np.array([[[minimum, maximum], [np.nan, (minimum + maximum) / 2]]], np.float32)
    reads = []

    def read(series):
        reads.append(series.series_id)
        return pixels

    monkeypatch.setattr(viewer_service, "_get_series_volume", read)

    def apply(**fields):
        viewer_service._handle_surface_config(view, ViewOperationRequest(
            viewId="surface", opType="surfaceConfig", surfaceConfig=fields,
        ))

    for current in (minimum, maximum, (minimum + maximum) / 2):
        apply(isoValue=current)
        assert view.surface_render_config["isoValue"] == current
        accepted = deepcopy(view.surface_render_config)
        for invalid in (outside, np.nextafter(minimum, -np.inf), np.nextafter(maximum, np.inf)):
            with pytest.raises(HTTPException) as failure:
                apply(isoValue=invalid)
            assert failure.value.status_code == 422
            assert failure.value.detail["code"] == "surface-threshold-out-of-range"
            assert view.surface_render_config == accepted
        apply(smoothing=.65, color="#CFA123")
        assert view.surface_render_config["isoValue"] == current
        assert view.surface_render_config["smoothing"] == .65
        assert view.surface_render_config["color"] == "#cfa123"
    assert reads == [source.series_id]


def test_partial_edit_keeps_the_resolved_surface_preset_not_its_static_placeholder(tmp_path, clear_viewer_state):
    write_mr_series(tmp_path, mr_phantom(), slope=1.75, intercept=6400.125)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    view = create_view(loaded.series_id, "3D")
    viewer_service._initialize_3d_viewport(view)
    viewer_service._handle_surface_config(view, ViewOperationRequest(
        viewId=view.view_id, opType="surfaceConfig", subOpType="surfacePreset:highDensity",
    ))
    # The visible adaptive preset is resolved on a render snapshot.
    source = mr_phantom().astype(np.float32) * 1.75 + 6400.125
    resolved = create_adaptive_surface_render_config("highDensity", source, modality="MR")
    assert resolved["isoValue"] > 6400
    viewer_service._handle_surface_config(view, ViewOperationRequest(
        viewId=view.view_id, opType="surfaceConfig", surfaceConfig={"decimation": .42},
    ))
    assert view.surface_render_config["preset"] == "highDensity"
    assert view.surface_render_config["isoValue"] == resolved["isoValue"]
    assert view.surface_render_config["decimation"] == .42
