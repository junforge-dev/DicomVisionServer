import numpy as np
import pytest

from app.services.mpr.cpr import reslice_cpr
from app.services.mpr.geometry import VolumeGeometry, build_identity_geometry


def test_cross_section_budget_depends_on_its_field_not_a_hypothetical_strip():
    from app.services.mpr.cpr import cpr_grid

    path = [[0, 0, 0], [350, 0, 0]]
    # A 1601-square cross-section fits even though a 1601-by-3501 strip does not.
    grid = cpr_grid(path, .1, 160., 0.)
    assert grid.cross_section_pose(75).output_shape == (1601, 1601)
    volume = np.zeros((2, 2, 2))
    with pytest.raises(ValueError, match="budget"):
        reslice_cpr(volume, build_identity_geometry(volume.shape), path, step_mm=.1, width_mm=160.)
    with pytest.raises(ValueError, match="budget"):
        cpr_grid(path, .1, 250., 0.).cross_section_pose(75)


def test_bent_path_uses_patient_affine_and_true_perpendicular_planes():
    k, j, i = np.indices((9, 9, 9))
    pixels = (2*i + 6*j + 12*k).astype(np.int16)
    affine = np.array([[0, 0, 2, 20], [0, 3, 0, 30], [4, 0, 0, 40], [0, 0, 0, 1.]])
    geometry = VolumeGeometry(pixels.shape, affine, np.linalg.inv(affine), (4., 3., 2.))
    path = [[24, 36, 48], [28, 36, 48], [28, 40, 48]]
    strip = reslice_cpr(pixels, geometry, path, step_mm=1, width_mm=4)
    finer = reslice_cpr(pixels, geometry, path, step_mm=.5, width_mm=4)
    np.testing.assert_allclose(strip.pixels, finer.pixels[::2, ::2])
    np.testing.assert_allclose(strip.pixels[2], [40, 41, 42, 43, 44, 46, 48, 50, 52])
    np.testing.assert_allclose(strip.pixels[0], strip.pixels[2] - 6)
    section = strip.cross_section_pose(4)
    np.testing.assert_allclose(section.center_world, path[1])
    np.testing.assert_allclose(section.normal_world, [0, 1, 0])
    np.testing.assert_allclose(section.col_world, [0, 0, 1])
    np.testing.assert_allclose(section.row_world, [1, 0, 0])
    image = strip.sample_cross_section(pixels, geometry, 4)
    np.testing.assert_allclose(image[:, 2], [42, 43, 44, 45, 46])
    np.testing.assert_allclose(image[2], strip.pixels[:, 4])


def test_missing_neighbor_does_not_invalidate_tissue():
    volume = np.full((8, 5, 5), 42., np.float32)
    volume[2] = np.nan
    strip = reslice_cpr(volume, build_identity_geometry(volume.shape),
                       [[1, 2, 2], [3, 2, 2]], step_mm=.5, width_mm=2)
    np.testing.assert_allclose(strip.pixels[2], [42, 42, np.nan, 42, 42], equal_nan=True)


def test_slab_ignores_outside_volume_without_padding_the_statistic():
    vol = np.indices((8, 8, 8))[1].astype('f')
    geom = build_identity_geometry(vol.shape)
    path = [[1, 0, 3], [5, 0, 3]]
    for projection, expected in [('thin', 0), ('mean', .5), ('mip', 1)]:
        strip = reslice_cpr(vol, geom, path, step_mm=1, width_mm=2,
                            projection=projection, thickness_mm=2)
        np.testing.assert_allclose(strip.pixels, expected)
    outside = reslice_cpr(vol, geom, [[1, -3, 3], [5, -3, 3]])
    assert np.isnan(outside.pixels).all()


@pytest.mark.parametrize('path', [
    [[0, 0, 0], [0, 0, 0]], [[0, 0, 0], [1, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [np.nan, 0, 0]], [[0, 0, 0], [3000, 0, 0]],
])
def test_bad_or_oversized_paths_are_rejected(path):
    with pytest.raises(ValueError):
        reslice_cpr(np.zeros((2, 2, 2)), build_identity_geometry((2, 2, 2)), path)


@pytest.mark.parametrize("shape", [(1, 5000), (5000, 1), (256, 192)])
def test_reference_plane_uses_bounded_blocks_and_total_pixel_budget(shape, monkeypatch):
    from isotome_core import sampling
    from app.services.mpr.cpr import sample_cpr_plane
    from app.services.mpr.planes import PlanePose

    sizes = []
    original = sampling.sample_volume

    def recording_sampler(volume, k, j, i, **kwargs):
        sizes.append(k.size)
        return original(volume, k, j, i, **kwargs)

    monkeypatch.setattr(sampling, "sample_volume", recording_sampler)
    height, width = shape
    volume = np.arange(height * width, dtype=np.float32).reshape(1, height, width)
    center = np.array([0, (height - 1) / 2, (width - 1) / 2])
    pose = PlanePose("cpr", center, center, *np.eye(3)[[1, 2, 0]], 1, 1, shape, False)
    pixels = sample_cpr_plane(volume, build_identity_geometry(volume.shape), pose)
    np.testing.assert_array_equal(pixels, volume[0])
    assert max(sizes) <= 16384
