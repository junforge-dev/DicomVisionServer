"""A PET window endpoint is the final LUT entry, including its fusion alpha."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.core import FUSION_PANE_OVERLAY_AXIAL, FUSION_PANE_PET_AXIAL, FUSION_PANE_PET_CORONAL_MIP
from app.models.viewer import FusionRegistrationState, ViewRecord
from app.services.mpr import build_identity_geometry
from app.services.mr_display import apply_scalar_window
from app.services.render_layers.base_image_layer import BaseImageLayer
from app.services.render_layers.render_context import RenderContext
from app.services.viewer_fusion import render_fusion_pixels
from app.services.viewport_transformer import AffineTransform


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("low, high", [(0., 3.1769139766693115), (.75, 1.79), (0., .017), (-3., 17.)])
def test_pet_preserves_finite_endpoints_without_brightening_adjacent_steps(low, high, inverted):
    width, center = high - low, (high + low) / 2
    samples = np.array([[
        -np.inf, low - 1, low, low + width / 65536, low + width / 4, center,
        high - width / 65536, high, high + 1, np.inf, np.nan,
    ]])
    samples.setflags(write=False)
    dataset = SimpleNamespace(Modality="PT", PhotometricInterpretation="MONOCHROME1" if inverted else "MONOCHROME2")
    view = ViewRecord(view_id="pt", series_id="s", view_type="PET", pseudocolor_preset="bw")
    view.window_width, view.window_center = width, center
    context = RenderContext(
        view=view, source_pixels=samples, image_transform=AffineTransform(np.eye(3)),
        cached=SimpleNamespace(dataset=dataset), pixel_min=low - 1, pixel_max=high + 1, is_pet=True,
    )
    expected = ([0, 255, 255, 254, 191, 127, 0, 0, 0, 0, 0] if inverted else
                [0, 0, 0, 0, 63, 127, 254, 255, 255, 0, 0])
    np.testing.assert_array_equal(BaseImageLayer().render_pixels(context)[0], expected)


@pytest.mark.parametrize("role", [FUSION_PANE_PET_AXIAL, FUSION_PANE_PET_CORONAL_MIP, FUSION_PANE_OVERLAY_AXIAL])
def test_decimal_pet_fusion_range_reaches_white_over_black_ct(role):
    pet = np.full((3, 5, 7), 10., np.float32)
    geometry = build_identity_geometry(pet.shape)
    result = render_fusion_pixels(
        pane_role=role, ct_volume=np.zeros_like(pet), ct_geometry=geometry,
        pet_volume=pet, pet_geometry=geometry, axial_index=1, ct_window_width=1., ct_window_center=.5,
        pet_window_width=1.04, pet_window_center=.52, pet_pseudocolor_preset="hotiron",
        pet_standalone_pseudocolor_preset="hotiron", pet_mip_pseudocolor_preset="hotiron",
        registration=FusionRegistrationState(), alpha=1.,
        ct_has_patient_geometry=True, pet_has_patient_geometry=True,
    )
    y, x = np.array(result.pixels.shape[:2]) // 2
    np.testing.assert_array_equal(result.pixels[y, x], [255, 255, 255])
    if role == FUSION_PANE_OVERLAY_AXIAL:
        assert result.pet_layer_pixels[y, x, 3] == 255


def test_non_pet_windows_keep_the_core_quantization():
    from isotome_core.dicom_loader import DicomLoader
    from isotome_core.model import WindowLevel

    data = np.array([[0., .52, 1.04, 10., np.nan]])
    reference = DicomLoader.apply_window(data, WindowLevel(.52, 1.04), False)
    for modality in ("CT", "MR", None):
        dataset = SimpleNamespace(Modality=modality)
        np.testing.assert_array_equal(apply_scalar_window(data, dataset, 1.04, .52), reference)


@pytest.mark.parametrize("inverted", [False, True])
def test_fractional_center_does_not_depress_a_representable_white_endpoint(inverted):
    # [0.1, 1.0] maps exactly 1.0 to white. Subtracting 0.55 and then
    # adding 0.45 makes the distance one double-precision step below 0.9.
    sign = -1 if inverted else 1
    data = np.array([[.9999999, 1., 1.0000001, np.inf, np.nan]], np.float32) * sign
    dataset = SimpleNamespace(Modality="PT", PhotometricInterpretation="MONOCHROME1" if inverted else "MONOCHROME2")
    np.testing.assert_array_equal(
        apply_scalar_window(data, dataset, .9, .55 * sign, is_pet=True), [[254, 255, 255, 0, 0]],
    )
