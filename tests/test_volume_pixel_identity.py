"""Fallbacks used when no registered content token accompanies a volume."""
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace

import numpy as np
import pytest

from app.models.viewer import ViewRecord
from app.services.viewer_service import ViewerService
from app.services.volume_rendering.gpu_render_process import _SharedVolumeStore
from app.services.volume_rendering.vtk_surface_renderer import VtkSurfaceRenderer
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer


@pytest.mark.parametrize("renderer", [VtkSurfaceRenderer, VtkVolumeRenderer])
def test_unregistered_volume_change_invalidates_session_and_mesh(renderer):
    volume = np.zeros((3, 4, 5), np.float32)[:, :, ::-1]
    spacing = (1., 1., 2.)
    original = renderer._build_volume_token(volume, spacing)
    volume[0, 1, 2] = 123
    assert renderer._build_volume_token(volume, spacing) != original
    assert renderer._build_volume_token(volume, spacing) == renderer._build_volume_token(volume.copy(), spacing)


def test_unregistered_shared_volume_is_not_reused_after_overwrite():
    store = _SharedVolumeStore(max_bytes=64 * 1024 * 1024)
    try:
        volume = np.zeros((3, 4, 5), np.int16)
        first = store.register(volume, None)
        volume[0, 1, 2] = 123
        second = store.register(volume, None)
        handle = SharedMemory(name=second["name"])
        try:
            actual = np.ndarray(volume.shape, dtype=second["dtype"], buffer=handle.buf)
            np.testing.assert_array_equal(actual, volume)
            assert first["name"] != second["name"]
        finally:
            handle.close()
    finally:
        store.close()


def test_unregistered_preprocess_keeps_content_in_the_downstream_token(monkeypatch):
    service = ViewerService()
    monkeypatch.setattr(service, "_remove_bed_from_render_volume", lambda a, *, transverse_axis: a)
    series = SimpleNamespace(
        series_id="series", volume_cache_key=None, modality="CT",
        instances=[SimpleNamespace(ct_hu_supported=True) for _ in range(3)],
    )
    view = ViewRecord(view_id="3d", series_id="series", view_type="3D")
    view.volume_remove_bed = True
    volume = np.zeros((3, 4, 5), np.int16)
    first, before = service._prepare_3d_render_volume(view, series, volume, (1., 1., 1.), None)
    volume[0, 1, 2] = 123
    second, after = service._prepare_3d_render_volume(view, series, volume, (1., 1., 1.), None)
    assert first[0, 1, 2] == 0
    assert second[0, 1, 2] == 123
    assert before != after
