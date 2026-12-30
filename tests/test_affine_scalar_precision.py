"""Sub-pixel resampling must not create or erase contrast at VOI thresholds."""

from types import SimpleNamespace

import numpy as np
import pytest
from isotome_core.model.dicom_types import VoiLut
from pydicom import Dataset

from app.models.viewer import ViewRecord
from app.services.render_layers.layered_renderer import layered_renderer
from app.services.render_layers.render_context import RenderContext
from app.services.viewport_transformer import AffineTransform, viewport_transformer


def _render(samples, transform, width, height, function, inverted=False, ww=1., wl=700.5):
    view = ViewRecord(view_id="flat", series_id="ct", view_type="Stack", width=width, height=height)
    view.window_width, view.window_center = ww, wl
    ds = Dataset()
    ds.Modality = "CT"
    ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType = 1., 0., "HU"
    ds.PhotometricInterpretation = "MONOCHROME1" if inverted else "MONOCHROME2"
    lut = None
    if function == "LUT":
        lut = VoiLut(699, bytes([0, 255, 25]))
    else:
        ds.WindowWidth, ds.WindowCenter, ds.VOILUTFunction = ww, wl, function
    context = RenderContext(view=view, source_pixels=samples, image_transform=transform,
                            cached=SimpleNamespace(dataset=ds), voi_lut=lut,
                            pixel_min=-1024., pixel_max=3071.)
    return np.asarray(layered_renderer.render(context))


@pytest.mark.parametrize("function,ww,wl,normal,inverse", [
    ("LINEAR", 1., 700.5, 0, 255),
    ("LINEAR_EXACT", .0147, 700.00049, 118, 136),
    ("LUT", 1., 700.5, 255, 0),
])
@pytest.mark.parametrize("inverted", [False, True])
def test_uniform_regions_keep_their_voi_bin(function, ww, wl, normal, inverse, inverted):
    # The same level appears in two plates separated by a high-contrast step.
    samples = np.full((120, 160), 700, dtype=np.float32)
    samples[:, 35:46] = 3071
    samples[0, 0] = np.nan
    view = SimpleNamespace(zoom=357 / 160, hor_flip=False, ver_flip=False,
                           rotation_degrees=0, offset_x=0., offset_y=0.)
    transform = viewport_transformer.build_image_to_canvas_transform(160, 120, 357, 390, view)
    frame = _render(samples, transform, 357, 390, function, inverted, ww, wl)
    expected = inverse if inverted else normal
    assert (frame[65:325, :75] == expected).all()
    assert (frame[65:325, 105:] == expected).all()
    assert (frame[:61] == 0).all()  # padding is black even when inverted


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("pet", [False, True])
def test_coverage_boundary_and_partial_cells_do_not_perturb_a_constant(dtype, pet):
    samples = np.array([[700., np.nan], [np.inf, 700.]], np.float32)
    for x in (0., .0000005, .000001, .00001, .0000100001, .25, .5):
        transform = AffineTransform(np.array([[1., 0., -x], [0., 1., 0.], [0., 0., 1.]]))
        result = viewport_transformer.apply_affine_array(
            samples, 1, 1, transform, cval=np.nan, scalar_dtype=dtype, require_nearest=pet)
        assert result.dtype == dtype
        visible = x < .5 if pet else 1 - x >= .99999
        if visible:
            assert result.item() == 700
        else:
            assert np.isnan(result.item())


@pytest.mark.parametrize("delta", [np.spacing(700.), 1 / 65536, 3071 - 700])
def test_step_is_not_snapped_to_a_nearby_threshold(delta):
    samples = np.array([[700. - delta, 700., 700. + delta]] * 2)
    transform = AffineTransform(np.array([[4., 0., 0.], [0., 1., -.125], [0., 0., 1.]]))
    # Exact quarter steps around 700. Even a one-ULP change at the source matters.
    result = viewport_transformer.apply_affine_array(samples, 9, 1, transform, scalar_dtype=np.float64)
    expected = 700. + np.arange(-4, 5) * (delta / 4)
    np.testing.assert_array_equal(result[0], expected)
    frame = _render(samples, transform, 9, 1, "LINEAR")
    np.testing.assert_array_equal(frame[0], np.where(expected > 700., 255, 0))


@pytest.mark.parametrize("matrix", [
    [[.25, 0., 0.], [0., 1 / 3, 0.], [0., 0., 1.]],  # skip rows in a reduction
    [[0., -2., 26.5], [2., 0., 0.], [0., 0., 1.]],   # quarter turn
    [[2., -.25, 3.], [0., 2., 0.], [0., 0., 1.]],    # oblique
])
def test_strided_ramp_survives_decimation_quarter_turn_and_shear(matrix):
    # The first cells are flat, the next ones rise by 1/64 per column.
    y, x = np.indices((14, 27))
    source = (700 + np.maximum(0, x - 4) / 64 + y / 256)[:, ::-1]
    assert not source.flags.c_contiguous
    transform = AffineTransform(np.array(matrix))
    result = viewport_transformer.apply_affine_array(source, 54, 28, transform, cval=np.nan, scalar_dtype=np.float64)
    j, i = np.indices(result.shape)
    if matrix[0][0] == 0:
        u, v = j / 2, (26.5 - i) / 2
    elif matrix[0][0] < 1:
        u, v = i * 4, j * 3
    else:
        u, v = (i - 3) / 2 + j / 16, j / 2
    inside = (u >= -.5) & (u < 26.5) & (v >= -.5) & (v < 13.5)
    expected = 700 + np.maximum(0, 22 - np.clip(u, 0, 26)) / 64 + np.clip(v, 0, 13) / 256
    np.testing.assert_array_equal(result, np.where(inside, expected, np.nan))


def test_finite_opposite_extremes_do_not_overflow_the_intermediate_difference():
    samples = np.array([[1e308, -1e308, 700.]])
    transform = AffineTransform(np.diag([2., 1., 1.]))
    result = viewport_transformer.apply_affine_array(samples, 5, 1, transform, scalar_dtype=np.float64)
    np.testing.assert_array_equal(result, [[1e308, 0., -1e308, -5e307, 700.]])


@pytest.mark.parametrize("length, width", [(160, 781), (120, 149)])
@pytest.mark.parametrize("flipped", [False, True])
def test_exact_half_sample_on_a_steep_step_stays_at_the_threshold(length, width, flipped):
    samples = np.full((2, length), -1000., np.float32)
    samples[:, length // 2:] = 2400.
    view = SimpleNamespace(zoom=width / length, hor_flip=flipped, ver_flip=False,
                           rotation_degrees=0, offset_x=0., offset_y=0.)
    transform = viewport_transformer.build_image_to_canvas_transform(length, 2, width, 1, view)
    result = viewport_transformer.apply_affine_array(samples, width, 1, transform, scalar_dtype=np.float64)
    center = width // 2
    assert result[0, center] == 700.
    frame = _render(samples, transform, width, 1, "LINEAR")
    assert frame[0, center - 1:center + 2].tolist() == ([255, 0, 0] if flipped else [0, 0, 255])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_missing_diagonal_contributes_its_product_weight(dtype):
    source = np.array([[700., 700.], [700., np.nan]], np.float32)
    for dy, covered in ((.000039999, True), (.000040001, False)):
        # The missing lower-right corner weighs .25 * dy.
        transform = AffineTransform(np.array([[1., 0., -.25], [0., 1., -dy], [0., 0., 1.]]))
        result = viewport_transformer.apply_affine_array(source, 1, 1, transform, scalar_dtype=dtype)
        if covered:
            assert result.item() == 700.
        else:
            assert np.isnan(result.item())
