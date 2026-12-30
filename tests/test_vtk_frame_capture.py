"""Counting calls to Render() alone misses a second draw inside VTK's image filter."""
from dataclasses import replace

import numpy as np
import pytest

from app.services.volume_render_config import create_default_volume_render_config
from app.services.volume_rendering.camera_math import anatomical_orientation_quaternion
from app.services.volume_rendering.contracts import SurfaceRenderRequest, VolumeRenderRequest
from app.services.volume_rendering.vtk_surface_renderer import VtkSurfaceRenderer
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer


@pytest.mark.parametrize("mode", ["composite", "mip", "surface"])
def test_one_draw_captures_the_current_camera_for_both_passes(mode, monkeypatch):
    volume = np.full((58, 84, 76), -1024, np.int16)
    volume[17:31, 18:42, 20:57] = 703
    volume[11:33, 28:48, 8:21] = 960
    volume[38:47, 23:63, 46:56] = 1400
    common = dict(view_id="one-draw", volume=volume, spacing_xyz=(0.9, 0.8, 1.15),
                  canvas_width=203, canvas_height=177, zoom=1.0, offset_x=0.0, offset_y=0.0,
                  rotation_quaternion=anatomical_orientation_quaternion("A"))
    if mode == "surface":
        renderer = VtkSurfaceRenderer()
        request = SurfaceRenderRequest(**common)
    else:
        renderer = VtkVolumeRenderer()
        config = create_default_volume_render_config("bone")
        config["blendMode"] = mode
        request = VolumeRenderRequest(**common, window_width=1500, window_center=340, volume_config=config)

    draws = []
    create = renderer._create_session

    def observed(*args, **kwargs):
        session = create(*args, **kwargs)
        # The presented front buffer need not have the same RGB values.
        assert not session.window_to_image.GetReadFrontBuffer()
        assert session.window_to_image.GetShouldRerender()
        session.render_window.AddObserver("StartEvent", lambda _, event: draws.append(event))
        return session

    monkeypatch.setattr(renderer, "_create_session", observed)
    try:
        for preview in (True, False):
            current = replace(request, fast_preview=preview)
            previous = None
            for side, size in (("A", 203), ("P", 203), ("L", 221), ("A", 203)):
                draws.clear()
                pose = replace(
                    current, rotation_quaternion=anatomical_orientation_quaternion(side), canvas_width=size,
                )
                image = renderer.render(pose)
                assert len(draws) == 1
                timings = renderer.get_last_timings(pose.view_id)
                assert timings.vtk_render_ms > 0 and timings.gpu_readback_ms > 0
                assert image.size == renderer._resolve_render_size(pose)
                data = np.asarray(image)
                assert int(data.max()) > int(data.min())
                if previous is not None and previous.shape == data.shape:
                    assert not np.array_equal(previous, data)
                previous = data
    finally:
        renderer.drop_session(request.view_id)
        if renderer._executor is not None:
            renderer._executor.shutdown(wait=True)


@pytest.mark.parametrize("fail_in_vtk", [False, True])
def test_missing_draw_never_reuses_a_previous_image_or_retains_an_observer(fail_in_vtk):
    from app.services.volume_rendering.frame_capture import render_rgb

    observers = {}

    class Window:
        def AddObserver(self, event, callback):
            observers[7] = (event, callback)
            return 7

        def RemoveObserver(self, tag):
            del observers[tag]

    class Capture:
        def Modified(self):
            pass

        def Update(self):
            if fail_in_vtk:
                raise RuntimeError("VTK failed")

        def GetOutput(self):
            pytest.fail("must not read stale pixels")

    with pytest.raises(RuntimeError, match="VTK failed" if fail_in_vtk else "did not render"):
        render_rgb(Window(), Capture())
    assert observers == {}
