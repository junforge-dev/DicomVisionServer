"""A hidden bright target must remain visible through a dimmer near slab in MIP."""

from copy import deepcopy

import numpy as np

from app.services.volume_render_config import create_default_volume_render_config
from app.services.volume_rendering.camera_math import anatomical_orientation_quaternion
from app.services.volume_rendering.contracts import VolumeRenderRequest
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer


def projection_data():
    v = np.full((41, 41, 41), -1000, dtype=np.int16)
    v[17:24, 8:15, 17:24] = 430    # In front at A.
    v[17:24, 26:33, 17:24] = 950   # In front at P. Both are on the central ray.
    v[17:24, 17:24, 6:13] = 430    # On the patient's right, at the focal depth.
    return v


def capture(renderer, data, mode, side, *, preview=False):
    config = create_default_volume_render_config("bone")
    config["blendMode"] = mode
    config["lighting"].update(shading=False, interpolation="nearest")
    for layer in config["layers"]:
        layer.update(enabled=layer["key"] == "custom", colorStart="#707070", colorEnd="#ffffff",
                     ww=1000., wl=500., opacity=1.)
    original = deepcopy(config)
    req = VolumeRenderRequest(
        view_id="maximum", volume=data, spacing_xyz=(1., 1., 1.), canvas_width=256, canvas_height=256,
        window_width=3000., window_center=200., offset_x=0, offset_y=0, zoom=1,
        rotation_quaternion=anatomical_orientation_quaternion(side), volume_preset="bone",
        volume_config=config, fast_preview=preview,
    )
    frame = np.asarray(renderer.render(req))
    assert config == original
    # The outer target must change sides on a 180-degree turn in LPS.
    h, w = frame.shape[:2]
    section = frame[h // 2 - 1:h // 2 + 2].max(axis=(0, 2))
    left = section[:3 * w // 8]
    right = section[5 * w // 8:]
    dim, blank = (left, right) if side == "A" else (right, left)
    centre = section[w // 2 - 2:w // 2 + 2]
    return frame, (int(np.median(centre)), int(dim.max()), int(blank.max()))


def test_maximum_projection_is_direction_independent_and_composite_is_restored():
    data = projection_data()
    assert data[:, :, 20].max() == 950 and data[:, :, 9].max() == 430
    renderer = VtkVolumeRenderer()
    try:
        first, front = capture(renderer, data, "composite", "A")
        _, back = capture(renderer, data, "composite", "P")
        for preview in (False, True):
            values = []
            for side in ("A", "P"):
                frame, (bright, dim, blank) = capture(renderer, data, "mip", side, preview=preview)
                assert bright > dim > blank == 0
                session = renderer._sessions[renderer._build_session_key("maximum", preview)]
                camera = session.renderer.GetActiveCamera()
                # 11 mm from the centre of the focal plane. Project that
                # independent physical distance onto the two actual rasters.
                h, w = frame.shape[:2]
                half_height = camera.GetDistance() * np.tan(np.radians(camera.GetViewAngle() / 2))
                x = w / 2 + (-11 if side == "A" else 11) * h / (2 * half_height)
                actual = int(frame[h // 2, round(x)].max())
                assert abs(dim - actual) <= 2
                values.append((bright, actual))
            np.testing.assert_allclose(values[0], values[1], atol=2)
        restored, _ = capture(renderer, data, "composite", "A")
        np.testing.assert_array_equal(restored, first)
        assert back[0] > front[0]
    finally:
        renderer.drop_session("maximum")
