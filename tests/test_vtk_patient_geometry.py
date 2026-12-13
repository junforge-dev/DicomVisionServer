"""Patient landmarks in the actors used for volume and surface rendering."""
import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient

from app.main import fastapi_app
from app.services import viewer_service as viewer_api
from app.services.viewer_service import viewer_service
from app.services.volume_rendering.vtk_surface_renderer import VtkSurfaceRenderer
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer
from tests.support.dicom_phantoms import write_ct_series
from tests.test_numeric_slice import create_view


@pytest.mark.parametrize("mode", ["volume", "surface"])
def test_oblique_sheared_dicom_reaches_vtk_patient_space(tmp_path, monkeypatch, mode):
    angle = np.deg2rad(30)
    u = np.array([np.cos(angle), np.sin(angle), 0.])
    v = np.array([-np.sin(angle), np.cos(angle), 0.])
    origin = np.array([10., -30., 20.])
    k, j, i = np.indices((9, 13, 15))
    phantom = write_ct_series(tmp_path, np.where((k-4)**2 + (j-6)**2 + (i-7)**2 < 13, 1000, -1000),
                              spacing_zyx_mm=(2., 1.2, .8), origin_patient_mm=origin,
                              orientation=(*u, *v))
    for plane, path in enumerate(phantom.paths):
        ds = pydicom.dcmread(path)
        ds.ImagePositionPatient[0] += .75 * plane
        pixels = ds.pixel_array.copy()
        pixels[:, :2] = 3000
        ds.PixelData = pixels.astype("<i2").tobytes()
        ds.add_new(0x00280120, "SS", 3000)
        ds.save_as(path, enforce_file_format=True)

    series = TestClient(fastapi_app).post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}).json()["seriesList"][0]
    view = create_view(series["seriesId"], "3D")
    viewer_service._initialize_3d_viewport(view)
    view.is_initialized = True
    view.render_3d_mode = mode
    renderer = VtkVolumeRenderer() if mode == "volume" else VtkSurfaceRenderer()
    monkeypatch.setattr(viewer_api, f"_get_vtk_{mode}_renderer", lambda: renderer)
    # Use the same request and camera path as final rendering. Preview sessions are independent.
    monkeypatch.setattr(viewer_service, "_warm_surface_preview_session", lambda *_: None)
    result = viewer_service._render_3d_view(view, image_format="png")
    assert np.asarray(result.raw_image).max() > 20
    session, = renderer._sessions.values()
    padding = session.image_data.GetScalarComponentAsDouble(0, 6, 4, 0)
    assert np.isnan(padding) or padding <= -1000
    assert session.image_data.GetScalarComponentAsDouble(7, 6, 4, 0) == 1000
    actor = session.volume_actor if mode == "volume" else session.actor
    world = actor.GetMatrix()
    observed = []
    for k, j, i in ((0, 0, 0), (4, 6, 7), (8, 0, 14)):
        vtk_point = session.image_data.GetPoint(session.image_data.ComputePointId((i, j, k)))
        patient = np.array(world.MultiplyPoint([*vtk_point, 1]))[:3]
        expected = origin + [k * .75, 0, k * 2.] + j * 1.2 * v + i * .8 * u
        observed.append((patient, expected))
    # A rendering-only zero origin could move all landmarks equally, but a lost shear
    # also changes the distance between these physical fiducials.
    a, b = observed[0], observed[-1]
    assert np.linalg.norm(b[0] - a[0]) == pytest.approx(np.linalg.norm(b[1] - a[1]), abs=1e-6)
    for patient, expected in observed:
        np.testing.assert_allclose(patient, expected, atol=1e-6)
