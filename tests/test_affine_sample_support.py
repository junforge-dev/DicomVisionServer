"""A pixel owns its outer half-cell. A nearby point outside the field stays blank."""
import numpy as np
import pytest

from app.services.viewport_transformer import AffineTransform, viewport_transformer


@pytest.mark.parametrize("angle", [0, 90, 180, 270, 23, -65])
@pytest.mark.parametrize("flip", [1, -1])
def test_half_cells_share_geometry_across_scalar_color_and_binary_mask(angle, flip):
    height, width = 7, 11
    dy, dx = np.indices((height, width))
    gray = (10 + dx + 12 * dy).astype(np.float32)
    color = np.stack((gray, gray + 40, gray + 90), -1).astype(np.uint8)
    mask = ((dx == 0) | (dy == height - 1) | ((dx == 4) & (dy == 2))).astype(np.uint8)
    radians = np.deg2rad(angle)
    rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    linear = rotation @ np.diag([4.125 * flip, 5.75])
    m = np.eye(3)
    m[:2, :2] = linear
    m[:2, 2] = [39.25, 30.125] - linear @ [5, 3]
    transform = AffineTransform(m)
    # Project screen pixel centers onto the known source axes, independently
    # of the inverse matrix implementation. Use a linear ramp as the gray oracle.
    y, x = np.indices((63, 81))
    u, v = (np.stack([x - 39.25, y - 30.125], -1) @ rotation / [4.125 * flip, 5.75] + [5, 3]).T
    u, v = u.T, v.T
    inside = (u >= -.5) & (v >= -.5) & (u < width - .5) & (v < height - .5)
    assert np.any(inside & ((u < 0) | (v < 0) | (u > width - 1) | (v > height - 1)))
    ramp = 10 + np.clip(u, 0, width - 1) + 12 * np.clip(v, 0, height - 1)
    actual = viewport_transformer.apply_affine_array(gray, 81, 63, transform, cval=np.nan, scalar_dtype=np.float32)
    np.testing.assert_allclose(actual, np.where(inside, ramp, np.nan), rtol=0, atol=1e-5)
    rgb = viewport_transformer.apply_affine_array(color, 81, 63, transform, cval=(1, 2, 3))
    expected = np.where(inside[..., None], ramp[..., None] + [0, 40, 90], [1, 2, 3])
    np.testing.assert_allclose(rgb, expected, rtol=0, atol=.5000001)
    expected_mask = np.zeros_like(inside, dtype=np.uint8)
    expected_mask[inside] = mask[np.floor(v[inside] + .5).astype(int), np.floor(u[inside] + .5).astype(int)]
    np.testing.assert_array_equal(viewport_transformer.apply_affine_array(mask, 81, 63, transform, order=0), expected_mask)


def test_half_open_extent_preserves_edges_without_replicating_invalid_padding():
    transform = AffineTransform(np.array([[4., 0., 4.], [0., 1., 0.], [0., 0., 1.]]))
    gray = np.array([[12., 12., 12.], [12., np.nan, 12.], [np.nan, 12., 12.]], np.float32)
    scalar = viewport_transformer.apply_affine_array(gray, 17, 3, transform, cval=np.nan, scalar_dtype=np.float32)
    outside = np.nan
    np.testing.assert_array_equal(scalar[0], [outside] * 2 + [12.] * 12 + [outside] * 3)
    assert np.isnan(scalar[1, 5:12]).all() and np.isnan(scalar[2, :8]).all()
    assert scalar[1, 4] == scalar[1, 12] == scalar[2, 8] == 12
    mask = viewport_transformer.apply_affine_array(np.array([[1, 2, 3]], np.uint8), 17, 1, transform, order=0)
    np.testing.assert_array_equal(mask[0], [0] * 2 + [1] * 4 + [2] * 4 + [3] * 4 + [0] * 3)
