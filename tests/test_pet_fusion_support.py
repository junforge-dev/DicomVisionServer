"""Compare true PT sample support from the two delivery paths, without relying on window labels."""

from dataclasses import replace
from io import BytesIO

from fastapi import HTTPException
import numpy as np
from PIL import Image
from pydantic import ValidationError
from pydicom import dcmread
import pytest

from app.schemas.view import PetSamplingBounds, ViewCreateRequest, ViewHoverRequest
from app.services.mpr.geometry import build_identity_geometry
from app.services.mpr.planes import PlanePose
from app.services.pet_sampling import mask_outside_volume, sampling_bounds
from app.services.viewer_fusion import build_ct_axial_plane
from app.services.viewport_transformer import AffineTransform, viewport_transformer
from app.services.slice_service import sample_view
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service as service
from tests import test_fusion_export_grid as sources
from tests.test_fusion_drawing_frame import CT, MIP, OVERLAY, PET
from tests.test_fusion_registration_source import clean  # noqa: F401
from tests.test_remote_drawing_frame import resize


def _pane(overlay, kind):
    group = overlay.view_group
    if kind == OVERLAY:
        view = overlay
    else:
        request = ViewCreateRequest(seriesId=group.fusion_ct_series_id,
                                    secondarySeriesId=group.fusion_pet_series_id, viewType=kind)
        view = view_registry.get(view_registry.create(request).view_id)
    resize(view, 220, 140)
    view.view_group.fusion_pet_unit = "source"
    view.view_group.fusion_pet_window.window_width = 2000.
    view.view_group.fusion_pet_window.window_center = 1000.
    return view


def _render(view):
    snapshot = service.snapshot_view_by_id_for_render(view.view_id)
    bitmap = service.render_view_snapshot(snapshot, image_format="png")
    numeric = sample_view(service, service.snapshot_view_by_id_for_render(view.view_id))
    return bitmap, numeric


def _read(view, bitmap, x, y):
    matrix = service._build_hover_mapping_context(view)[2].matrix
    px, py = np.rint((matrix @ [x, y, 1.])[:2]).astype(int)
    image = Image.open(BytesIO(bitmap.image_bytes)).convert("RGB")
    rgb = image.getpixel((px, py))
    info = service.handle_view_hover(ViewHoverRequest(
        viewId=view.view_id, x=(px+.5)/image.width, y=(py+.5)/image.height, frameId=bitmap.meta.frame_id))
    return rgb, info.pixel_value


@pytest.mark.parametrize("angle, reverse", [(0., False), (90., False), (31., True)])
@pytest.mark.parametrize("kind", [PET, OVERLAY])
def test_fusion_sampling_bounds_map_source_voxel_centers(tmp_path, angle, reverse, kind):
    overlay, _, _ = sources._sources(tmp_path, same=True, reverse=reverse)
    view = _pane(overlay, kind)
    pose = view.view_group.fusion_registration
    pose.translate_col_mm = .5
    pose.translate_row_mm = -.25
    pose.rotation_degrees = angle
    bitmap, numeric = _render(view)
    bounds = numeric.header.metadata["petSamplingBounds"]
    assert bounds == bitmap.meta.model_dump(mode="json", by_alias=True)["petSamplingBounds"]
    assert bounds["shape"] == [17, 13, 9]
    matrix = np.asarray(bounds["pixelToVoxel"])
    g = numeric.header.geometry
    assert matrix.shape == (3, 3) and np.isfinite(matrix).all()
    for x, y in [(0., 0.), ((g.width-1)/2, (g.height-1)/2), (2.25, 5.125)]:
        dx, dy = .5*(x - (g.width-1)/2) - .5, y - (g.height-1)/2 + .25
        cs, sn = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        # Both input orientations reconstruct into the same increasing CT grid.
        physical = [2. + cs*dx - sn*dy, 3. + sn*dx + cs*dy, 4.]
        np.testing.assert_allclose(matrix @ [x, y, 1.], np.asarray(physical) / [.25, .5, 1.], atol=2e-6)


@pytest.mark.parametrize("kind", [PET, OVERLAY])
def test_pt_affine_does_not_extend_outside_the_physical_volume(tmp_path, kind):
    overlay, _, _ = sources._sources(tmp_path, same=True)
    view = _pane(overlay, kind)
    view.view_group.fusion_registration.translate_col_mm = .5
    bitmap, numeric = _render(view)
    frame = view.fusion_drawing_frame
    row = (frame.pixels.shape[0] - 1) // 2
    first = np.flatnonzero(np.isfinite(frame.pixels[row]))[0]
    if kind == OVERLAY:
        ct = _pane(overlay, CT)
        ct_image, ct_numeric = _render(ct)
        assert ct_numeric.header.metadata.get("petSamplingBounds") is None
        baseline = _read(ct, ct_image, first - .4, row)[0]
    else:
        baseline = (0, 0, 0)
    rgb, value = _read(view, bitmap, first - .4, row)
    assert value is None and rgb == baseline
    inner, value = _read(view, bitmap, first - .10, row)
    assert value == 1460 and inner != baseline
    # Neighboring missing cells must not attenuate a valid PET value.
    if kind == PET:
        assert inner == _read(view, bitmap, first, row)[0]


def _padded(tmp_path, monkeypatch):
    original = sources._open_pair

    def load(root):
        for path in root.glob("pet/*.dcm"):
            ds = dcmread(path)
            samples = ds.pixel_array.copy()
            samples[:, :2] = 65535
            samples[2, 6] = 65535
            samples[:, 8] = 0
            ds.add_new(0x00280120, "US", 65535)
            ds.PixelData = samples.tobytes()
            ds.save_as(path, enforce_file_format=True)
        return original(root)

    monkeypatch.setattr(sources, "_open_pair", load)
    return sources._sources(tmp_path, same=True)[0]


def test_pet_mip_ignores_partial_padding_and_masks_full_padding(tmp_path, monkeypatch):
    view = _pane(_padded(tmp_path, monkeypatch), MIP)
    resize(view, 221, 141)  # Sample the middle column of the odd-width MIP exactly.
    bitmap, numeric = _render(view)
    assert numeric.header.metadata.get("petSamplingBounds") is None
    assert bitmap.meta.model_dump(by_alias=True).get("petSamplingBounds") is None
    values = np.frombuffer(numeric.pixels, dtype="<f4").reshape(9, 17)
    assert values[4, 6] == 1526. and values[4, 8] == 0. and np.isnan(values[4, 1])
    assert _read(view, bitmap, 6, 4)[1] == 1526.
    rgb, sample = _read(view, bitmap, 8, 4)
    assert min(rgb) == 255 and sample == 0.
    assert _read(view, bitmap, 1, 4) == ((0, 0, 0), None)


@pytest.mark.parametrize("kind", ["PET", "AX"])
def test_pt_padding_inside_an_inverted_2d_plane_is_not_zero(tmp_path, monkeypatch, kind):
    pair = _padded(tmp_path, monkeypatch)
    request = ViewCreateRequest(seriesId=pair.view_group.fusion_pet_series_id, viewType=kind)
    view = view_registry.get(view_registry.create(request).view_id)
    resize(view, 220, 140)
    view.pseudocolor_preset = "bwinverse"
    view.pet_unit = "source"
    if view.view_group is not None:
        view.view_group.pet_unit = "source"
        view.view_group.pet_pseudocolor_preset = "bwinverse"
    view.window_width, view.window_center = 2000., 1000.
    bitmap, numeric = _render(view)
    assert numeric.header.metadata.get("petSamplingBounds") is None
    assert _read(view, bitmap, 1, 6) == ((0, 0, 0), None)
    assert _read(view, bitmap, 1.2, 6) == ((0, 0, 0), None)
    inner, valid = _read(view, bitmap, 1.8, 6)
    assert valid is not None and valid > 0
    assert inner == _read(view, bitmap, 2., 6)[0]
    zero, value = _read(view, bitmap, 8, 6)
    assert value == 0. and min(zero) > 220


def test_reject_invalid_affines_and_shapes_without_making_up_a_transform():
    index_only = build_identity_geometry((5, 7, 9))
    plane = build_ct_axial_plane(index_only, index_only.shape_ijk, 2)
    assert sampling_bounds(plane, index_only, index_only.shape_ijk) is None
    physical = replace(index_only, patient_referenced=True)
    for inverse in (np.eye(3), np.full((4,4), np.nan), np.zeros((4,4))):
        with pytest.raises(HTTPException) as error:
            sampling_bounds(plane, replace(physical, world_to_ijk=inverse), physical.shape_ijk)
        assert error.value.status_code == 422
    with pytest.raises(HTTPException):
        sampling_bounds(plane, physical, (7, 5, 9))
    with pytest.raises(HTTPException):
        sampling_bounds(replace(plane, pixel_spacing_col_mm=0.), physical, physical.shape_ijk)


@pytest.mark.parametrize("angle", [0., 19., -43., 90.])
def test_all_three_axes_use_half_open_source_support(angle):
    bounds = PetSamplingBounds(pixelToVoxel=[[.5, 0., -.5], [0., .5, -.5], [.25, .25, -1.]], shape=[8, 7, 3])
    scalar = np.ones((17, 21), dtype=np.float32)
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    transform = AffineTransform(matrix=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]]))
    mask_outside_volume(scalar, transform, bounds)
    for y, x in np.ndindex(scalar.shape):
        a, b, _ = np.linalg.inv(transform.matrix) @ [x, y, 1.]
        expected = 0 <= a < 16 and 0 <= b < 14 and 2 <= a + b < 14
        assert np.isfinite(scalar[y, x]) == expected


def test_oblique_patient_coordinates_use_all_three_pet_axes():
    # A pet slab rolled 30 degrees around the patient x axis, with anisotropic
    # columns, rows and slices. The target plane stays in patient coordinates.
    root = np.sqrt(.75)
    origin = np.array([17., -4., 2.])
    affine = np.array([[0., 0., .25, 17.], [-1., .5*root, 0., -4.],
                       [2.*root, .25, 0., 2.], [0., 0., 0., 1.]])
    source = replace(build_identity_geometry((5, 13, 17)), ijk_to_world=affine,
                     world_to_ijk=np.linalg.inv(affine), patient_referenced=True)
    center = origin + [2., 3., 2.]
    plane = PlanePose(viewport="axial", center_world=center, cursor_center_world=center,
                      col_world=np.array([1., 0., 0.]), row_world=np.array([0., 1., 0.]),
                      normal_world=np.array([0., 0., 1.]), output_shape=(15, 11), is_oblique=True,
                      pixel_spacing_col_mm=.5, pixel_spacing_row_mm=.75)
    bounds = sampling_bounds(plane, source, (5, 13, 17))
    matrix = np.array(bounds.pixel_to_voxel)
    support = np.ones((15, 11))
    mask_outside_volume(support, AffineTransform(np.eye(3)), bounds)
    for y, x in np.ndindex(support.shape):
        dx, dy, dz = 2. + (x - 5)*.5, 3. + (y - 7)*.75, 2.
        expected = [dx/.25, (root*dy + .5*dz)/.5, (root*dz - .5*dy)/2.]
        np.testing.assert_allclose(matrix @ [x, y, 1.], expected, atol=1e-12)
        assert np.isfinite(support[y, x]) == all(-.5 <= q < n - .5 for q, n in zip(expected, [17, 13, 5]))


@pytest.mark.parametrize("angle", [0., 23., 90., 181.])
def test_pet_interpolation_renormalizes_only_inside_a_valid_cell(angle):
    y, x = np.indices((7, 11))
    source = (x*100. + y*10.).astype(np.float32)
    source[2:5, 2:4] = np.nan
    source[:, 0] = np.nan
    a = np.deg2rad(angle)
    matrix = np.array([[np.cos(a)*2., -np.sin(a)*3., 0.], [np.sin(a)*2., np.cos(a)*3., 0.], [0.,0.,1.]])
    matrix[:2, 2] = [18.2, 16.4] - matrix[:2,:2] @ [5., 3.]
    transform = AffineTransform(matrix)
    pixels = viewport_transformer.apply_affine_array(
        source, 38, 33, transform, cval=np.nan, order=1, scalar_dtype=np.float32, require_nearest=True)
    inverse = np.linalg.inv(matrix)
    for y, x in np.ndindex(pixels.shape):
        u, v, _ = inverse @ [x, y, 1.]
        if not (-.5 <= u < 10.5 and -.5 <= v < 6.5) or not np.isfinite(source[int(v+.5), int(u+.5)]):
            assert np.isnan(pixels[y, x])
            continue
        u, v = np.clip(u, 0, 10), np.clip(v, 0, 6)
        den, num = 0., 0.
        for i in {int(np.floor(u)), int(np.ceil(u))}:
            for j in {int(np.floor(v)), int(np.ceil(v))}:
                weight = (1.-abs(u-i))*(1.-abs(v-j))
                if np.isfinite(source[j,i]):
                    den += weight
                    num += weight*source[j,i]
        assert pixels[y, x] == pytest.approx(num / den, abs=2e-4)


@pytest.mark.parametrize("shape, matrix", [
    ([3, 4], np.eye(3)),
    ([3, 4, 0], np.eye(3)),
    ([3, True, 5], np.eye(3)),
    ([3, 4, 5.25], np.eye(3)),
    ([3, 4, 5], np.eye(4)),
    ([3, 4, 5], np.eye(3)[:, :2]),
    ([3, 4, 5], np.full((3, 3), np.inf)),
    ([3, 4, 5], np.full((3, 3), np.nan)),
])
def test_sampling_metadata_is_finite_and_three_dimensional(shape, matrix):
    with pytest.raises(ValidationError):
        PetSamplingBounds(shape=shape, pixelToVoxel=matrix.tolist())
