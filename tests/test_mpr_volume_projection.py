from __future__ import annotations

import numpy as np
import pytest

from app.models.viewer import (
    MprIntensityContextState, MprSegmentationState,
    MprThresholdRegionBoxState, MprThresholdRegionState, MprVoiSphereState,
)
from app.services.mpr import build_geometry_from_patient_transform, ijk_to_world_point
from app.services.mpr_geometry import VolumePatientTransform
from app.services.selection_projection import project_selection, UnavailableProjection
from app.services.viewer_service import ViewerService


def _fixture(reverse=False):
    # k changes left to right and i is the slice axis. The oblique
    # orientation and non-square spacing must not leak into screen space twice.
    a = 0.37
    c, s = np.cos(a), np.sin(a)
    sign = -1 if reverse else 1
    data = np.zeros((11, 7, 13), np.float32)
    data[3:8, 1:6, 2:10] = 300
    data[4:7, 2:5, 4:9] = 500
    data[5, 3, 7] = 920
    data[6, 4, 6] = np.nan
    transform = VolumePatientTransform(
        origin=np.array([3., 41., -20.]),
        axis_vectors=(np.array([0., 0., sign * 1.25]), np.array([-s, c, 0.]),
                      np.array([.7 * c, .7 * s, 0.])),
        shape=data.shape,
    )
    geom = build_geometry_from_patient_transform(transform)
    center = tuple(ijk_to_world_point(geom, (5, 3, 6)))
    region = MprThresholdRegionState(id="T", threshold_value=300., color="#ff00ff",
        box=MprThresholdRegionBoxState(center_world=center,
            row_world=(-s, c, 0.), col_world=(c, s, 0.), normal_world=(0., 0., 1.),
            width_mm=6., height_mm=5., depth_mm=5.))
    state = MprSegmentationState(enabled=True, threshold_regions=[region], client_revision=5)
    return data, geom, state


# VTK projection maps integer (x,y,z) voxel centres into *normalised* screen
# coordinates. Each centre in this camera has a unique (col+slice, row) offset.
CAMERA = (10 / 140, 0., 1 / 140, 1.5 / 140, 0., 8 / 60, 0., 3.5 / 60, 0., 0., 0., 1.)


def _render(volume, geometry, state, camera=CAMERA, **kw):
    return project_selection(state, volume, geometry, camera, width=140, height=60, **kw)


def _truth(coords):
    return {(int(x) * 10 + int(z) + 1, int(y) * 8 + 3) for z, y, x in coords}


def _points(image):
    assert image.shape == (60, 140, 4) and image.dtype == np.uint8
    y, x = np.nonzero(image[:, :, 3])
    return set(zip(x, y))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mode", ["absolute", "percentMax", "percentile"])
def test_box_centres_agree_with_mpr_statistics_and_selected_color(mode, reverse):
    data, geom, state = _fixture(reverse)
    region = state.threshold_regions[0]
    region.threshold_mode = mode
    region.threshold_percent_max = 90 if mode == "percentile" else 50
    original = data.copy()
    region.stats = ViewerService._compute_mpr_threshold_region_stats(data, geom, region)
    threshold = region.stats.effective_threshold_value
    expected = [(z, y, x) for z in range(3, 8) for y in range(1, 6) for x in range(2, 11)
                if np.isfinite(data[z, y, x]) and float(data[z, y, x]) > threshold]
    assert len(expected) == region.stats.sample_count > 0
    actual = _render(data, geom, state)
    assert _points(actual) == _truth(expected)
    assert np.all(actual[actual[:, :, 3] > 0][:, :3] == [255, 0, 255])
    np.testing.assert_equal(data, original)
    region.threshold_value = 1000
    region.threshold_mode = "absolute"
    region.stats = ViewerService._compute_mpr_threshold_region_stats(data, geom, region)
    assert not _points(_render(data, geom, state))


def test_sphere_in_mm_ignores_padding_and_unselected_regions():
    data, geom, state = _fixture()
    region = state.threshold_regions[0]
    region.enabled = False
    sphere = MprVoiSphereState(id="V", center_world=region.box.center_world, radius_mm=2., color="#16ca67")
    sphere.stats = ViewerService._compute_mpr_voi_sphere_stats(data, geom, sphere)
    state.voi_spheres = [sphere]
    expected = [(z, y, x) for z, y, x in np.ndindex(data.shape)
                if ((z-5)*1.25)**2 + (y-3)**2 + ((x-6)*.7)**2 <= 4.+1.e-6 and np.isfinite(data[z,y,x])]
    assert len(expected) == sphere.stats.sample_count > 0
    image = _render(data, geom, state)
    assert _points(image) == _truth(expected)
    assert np.all(image[image[:, :, 3] > 0][:, :3] == [22, 202, 103])
    state.voi_spheres = []
    assert not _points(_render(data, geom, state))


def test_pet_uses_the_connected_component_including_its_crop_origin():
    data, geom, state = _fixture()
    data[:] = 0
    data[4:6, 3, 6] = (520, 550)
    data[6, 4, 8] = 510  # disconnected bright island
    state.intensity_context = MprIntensityContextState(modality="PT", value_type="SUVbw", unit="SUVbw")
    region = state.threshold_regions[0]
    region.stats = ViewerService._compute_mpr_threshold_region_stats(
        data, geom, region, intensity_context=state.intensity_context)
    assert region.stats.sample_count == 2
    assert _points(_render(data, geom, state)) == _truth([(4, 3, 6), (5, 3, 6)])
    region.authoritative_mask = None
    with pytest.raises(UnavailableProjection):
        _render(data, geom, state)


def test_clipped_perspective_rays_and_stale_or_unbounded_requests():
    data, geom, state = _fixture()
    region = state.threshold_regions[0]
    region.stats = ViewerService._compute_mpr_threshold_region_stats(data, geom, region)
    # Only z=6 faces this virtual camera. Negative rays are not mirrored,
    # and out-of-frame points must not be clamped to the canvas edge.
    camera = (0.3, 0., 0., -1.6, 0., .05, 0., .01, 0., 0., 1., -5.)
    expected = {(int(np.floor((.3*x-1.6)*140)), int(np.floor((.05*y+.01)*60)))
                for x in (6, 7, 8) for y in (2, 3, 4) if np.isfinite(data[6, y, x])}
    assert _points(_render(data, geom, state, camera)) == expected
    with pytest.raises(UnavailableProjection):
        _render(data, geom, state, budget=2)
    with pytest.raises(UnavailableProjection):
        _render(data, geom, state, (np.nan,)*12)
    region.stats.sample_count += 1
    with pytest.raises(UnavailableProjection):
        _render(data, geom, state)
    region.stats = None
    with pytest.raises(UnavailableProjection):
        _render(data, geom, state)
