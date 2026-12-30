"""A PET or a projected pane is not an original CT slice."""
from dataclasses import replace

import numpy as np
import pytest
from pydicom import dcmread
from pydicom.uid import generate_uid

from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewCreateRequest, ViewHoverRequest
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service as service
from tests.support.dicom_phantoms import CT_PATIENT_ID, write_ct_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_remote_drawing_frame import apply, drawing, present, refused, resize

CT, PET, OVERLAY, MIP = "FusionCTAxial", "FusionPETAxial", "FusionOverlayAxial", "FusionPETCoronalMip"
PANES = [CT, PET, OVERLAY, MIP]
BOX = [{"x": .4, "y": .30}, {"x": .6, "y": .70}]


@pytest.fixture
def pair(tmp_path):
    _clear_viewer_state()
    ct = np.broadcast_to(np.arange(9)[:, None, None], (9, 64, 64))
    # Different z sampling. The middle PET image has index 2, the CT has index 4.
    pt = np.broadcast_to(np.arange(5)[:, None, None], (5, 64, 64))
    write_ct_series(tmp_path / "ct", ct * 100 + 20, spacing_zyx_mm=(2., 1., 1.))
    write_pet_bqml_series(tmp_path / "pt", pt * 1000 + 2000, spacing_zyx_mm=(4., 1., 1.),
                          patient_id=CT_PATIENT_ID)
    pet_frame = generate_uid()
    for path in (tmp_path / "pt").glob("*.dcm"):
        ds = dcmread(path)
        ds.FrameOfReferenceUID = pet_frame
        ds.save_as(path, enforce_file_format=True)
    rows = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list
    yield sorted(rows, key=lambda item: item.modality)
    _clear_viewer_state()


def opened(pair, kind):
    req = ViewCreateRequest(seriesId=pair[0].series_id, secondarySeriesId=pair[1].series_id, viewType=kind)
    view = view_registry.get(view_registry.create(req).view_id)
    resize(view, 256, 256)
    view.view_group.fusion_pet_unit = "source"
    return view, present(view)


@pytest.mark.parametrize("kind", PANES)
@pytest.mark.parametrize("guarded", [False, True])
def test_fusion_metrics_arrows_and_hover_follow_the_rendered_pane(pair, kind, guarded):
    view, frame = opened(pair, kind)
    pet = kind != CT
    index = 0 if kind == MIP else 2 if kind == PET else 4
    assert frame.slice_info.current == index
    hover = service.handle_view_hover(ViewHoverRequest(viewId=view.view_id, x=.5, y=.5, frameId=frame.frame_id))
    assert not hover.stale
    assert hover.pixel_value == pytest.approx(4000 if pet else 420)
    assert hover.value_unit == ("Source (BQML)" if pet else "HU")
    annotation = drawing(frame, op="annotation", sliceIndex=index)
    box = drawing(frame, subOpType="rect", sliceIndex=index, points=BOX)
    if not guarded:
        for message in (annotation, box):
            del message["expectedFrameId"]
    else:
        assert frame.supports_frame_check
    draft = apply({**box, "actionType": "move"}).draft_measurement
    assert draft["metrics"]["mean"] == pytest.approx(4000 if pet else 420)
    apply(box)
    apply(annotation)
    result = present(view)
    assert result.frame_id == frame.frame_id
    assert len(result.measurements) == len(result.annotations) == 1
    measurement, arrow = result.measurements[0], result.annotations[0]
    assert measurement.slice_index == arrow.slice_index == index
    assert measurement.label_lines == draft["labelLines"]
    assert view.measurements[0].metrics.mean == pytest.approx(4000 if pet else 420)
    if kind == OVERLAY:
        assert "PET" in measurement.label_lines and "CT" in measurement.label_lines
        assert "Mean 420 HU" in measurement.label_lines
    if kind == MIP:
        assert "PET MIP" in measurement.label_lines
    assert arrow.points[0].x == pytest.approx(.4)
    assert arrow.points[0].y == pytest.approx(.5)
    assert view.measurements[0].slice_context.sop_instance_uid is None
    assert view.annotations[0].slice_context.sop_instance_uid is None
    if guarded:
        apply({**box, "actionType": "delete"})
        apply({**annotation, "actionType": "delete"})
        assert not view.measurements and not view.annotations


@pytest.mark.parametrize("kind", PANES)
@pytest.mark.parametrize("mutation", ["ct", "pt", "resize", "pose", "layer"])
def test_fusion_does_not_commit_after_either_source_or_pane_changed(pair, kind, mutation):
    view, frame = opened(pair, kind)
    assert frame.supports_frame_check
    if mutation in {"ct", "pt"}:
        series = series_registry.get(pair[int(mutation == "pt")].series_id)
        file = series.instances[-1].path
        file.write_bytes(file.read_bytes() + b'xx')
    elif mutation == "resize":
        resize(view, 324, 152)
    elif mutation == "pose":
        view.view_group.fusion_registration.translate_col_mm += 5
    else:
        view.view_group.fusion_axial_index += 1
    for op in ("measurement", "annotation"):
        refused(drawing(frame, op=op))
    assert not view.measurements and not view.annotations


@pytest.mark.parametrize("kind", [PET, MIP])
def test_fusion_rejects_ct_index_on_another_grid(pair, kind):
    view, frame = opened(pair, kind)
    assert frame.supports_frame_check
    refused(drawing(frame, sliceIndex=4))
    assert not view.measurements


@pytest.mark.parametrize("kind", [PET, OVERLAY])
@pytest.mark.parametrize("tool", ["rect", "ellipse", "freeform"])
def test_pet_boundary_is_not_a_fake_roi_value(pair, kind, tool):
    view, start = opened(pair, kind)
    view.view_group.fusion_registration.translate_col_mm = 110
    frame = present(view)
    assert frame.frame_id != start.frame_id
    refused(drawing(start, op="annotation"))
    points = BOX if tool != "freeform" else [BOX[0], {"x": .6, "y": .3}, BOX[1], {"x": .4, "y": .7}]
    preview = apply(drawing(frame, action="move", subOpType=tool, points=points)).draft_measurement
    assert preview["metrics"]["mean"] is None
    assert "Mean -" in preview["labelLines"]
    if kind == OVERLAY:
        assert "Mean 420 HU" in preview["labelLines"]
    apply(drawing(frame, subOpType=tool, points=points))
    assert present(view).measurements[0].label_lines == preview["labelLines"]


def test_fusion_delayed_render_does_not_supersede_the_latest_plane(pair):
    view, frame = opened(pair, PET)
    old = service.snapshot_view_by_id_for_render(view.view_id)
    resize(view, 325, 187)
    current = present(view)
    stale = service.render_view_snapshot(old).meta
    assert stale.frame_id == frame.frame_id != current.frame_id
    refused(drawing(stale))
    apply(drawing(current))
    assert len(view.measurements) == 1


def test_pet_index_alone_cannot_identify_a_registered_slice(pair):
    view, start = opened(pair, PET)
    group = view.view_group
    # CT planes 3..5 bracket a single PET plane. At least one neighbour
    # rounds to the same native PET index.
    apply(drawing(start))
    apply(drawing(start, op="annotation"))
    for neighbour in (3, 5):
        group.fusion_axial_index = neighbour
        service._sync_fusion_view_state_from_group(view)
        next_frame = present(view)
        assert not next_frame.measurements and not next_frame.annotations
        if next_frame.slice_info.current == start.slice_info.current:
            break
    assert next_frame.slice_info.current == start.slice_info.current
    refused(drawing(next_frame, action="delete"))
    refused(drawing(next_frame, op="annotation", action="delete"))
    group.fusion_axial_index = 4
    service._sync_fusion_view_state_from_group(view)
    restored = present(view)
    assert len(restored.measurements) == len(restored.annotations) == 1


def test_pet_mip_only_retains_immutable_projected_plane(pair):
    view, frame = opened(pair, MIP)
    current = view.fusion_drawing_frame
    assert current.pixels.shape == (5, 64)
    assert current.pixels.flags.owndata and not current.pixels.flags.writeable
    assert current.ct_pixels is None
    assert service.snapshot_view_by_id_for_render(view.view_id).fusion_drawing_frame is current
    assert current.context.fusion_axial_index is None
    apply(drawing(frame, op="annotation", sliceIndex=0))
    view.view_group.fusion_axial_index = 8
    moved = present(view)
    assert moved.annotations[0].slice_index == 0
    assert not service.render_view_by_id(view.view_id, fast_preview=True).meta.supports_frame_check


def _drawing_positions(frame):
    projection = frame.fusion_projection
    return np.array([
        np.asarray(projection.normalized_to_world_origin)
        + np.asarray(projection.normalized_to_world_x) * point.x
        + np.asarray(projection.normalized_to_world_y) * point.y
        for item in (*frame.measurements, *frame.annotations)
        for point in item.points
    ])


@pytest.mark.parametrize("scope", ["image", "series"])
@pytest.mark.parametrize("tool", ["rect", "freeform"])
def test_stable_ct_drawings_follow_the_source_lattice_when_pet_changes_extent(pair, scope, tool):
    view, original = opened(pair, CT)
    points = BOX if tool == "rect" else [BOX[0], {"x": .6, "y": .3}, BOX[1], {"x": .4, "y": .7}]
    apply(drawing(original, subOpType=tool, points=points, scope=scope))
    apply(drawing(original, op="annotation", scope=scope))
    base = present(view)
    expected = _drawing_positions(base)
    source_points = view.measurements[0].points
    initial_shape = view.fusion_drawing_frame.pixels.shape
    group = view.view_group
    for dx, angle in [(7.25, 0), (2.25, 17), (0, 0)]:
        group.fusion_registration.translate_col_mm = dx
        group.fusion_registration.rotation_degrees = angle
        group.fusion_revision += 1
        resized = present(view)
        assert (view.fusion_drawing_frame.pixels.shape != initial_shape) == bool(dx)
        assert len(resized.measurements) == len(resized.annotations) == 1
        np.testing.assert_allclose(_drawing_positions(resized), expected, atol=1e-8)
        assert "Mean 420 HU" in resized.measurements[0].label_lines
        assert view.measurements[0].points == source_points
        refused(drawing(base, action="delete"))

    group.fusion_registration.translate_row_mm = 5
    group.fusion_axial_index += 1
    service._sync_fusion_view_state_from_group(view)
    other = present(view)
    if scope == "image":
        assert not other.measurements and not other.annotations
        refused(drawing(other, action="delete"))
    else:
        np.testing.assert_allclose(_drawing_positions(other)[:, :2], expected[:, :2], atol=1e-8)
        assert "Mean 520 HU" in other.measurements[0].label_lines


def test_ct_edited_on_a_padded_plane_follows_the_source_when_registration_is_reset(pair):
    view, base = opened(pair, CT)
    apply(drawing(base))
    apply(drawing(base, op="annotation"))
    group = view.view_group
    group.fusion_registration.translate_row_mm = 6.1
    padded = present(view)
    apply(drawing(padded, points=BOX))
    apply(drawing(padded, op="annotation", points=BOX))
    expected = _drawing_positions(present(view))
    group.fusion_registration.translate_row_mm = 0
    reset = present(view)
    assert len(reset.measurements) == len(reset.annotations) == 1
    np.testing.assert_allclose(_drawing_positions(reset), expected, atol=1e-8)
    apply(drawing(reset, action="delete"))
    apply(drawing(reset, op="annotation", action="delete"))
    assert not view.measurements and not view.annotations


@pytest.mark.parametrize("different", ["source", "axis", "spacing"])
def test_ct_drawings_require_the_same_source_and_patient_axes(pair, different, monkeypatch):
    from app.services.viewer import fusion

    view, base = opened(pair, CT)
    apply(drawing(base))
    apply(drawing(base, op="annotation"))
    if different == "source":
        identity = service._build_remote_frame_identity

        def revision(*args, **kwargs):
            frame_id, version = identity(*args, **kwargs)
            return frame_id, version + "-new"

        monkeypatch.setattr(service, "_build_remote_frame_identity", revision)
    else:
        original = fusion.render_fusion_pixels

        def reoriented(**kwargs):
            frame = original(**kwargs)
            if different == "axis":
                return replace(frame, row_world=-frame.row_world)
            return replace(frame, spacing_xy=(.75, .85))

        monkeypatch.setattr(fusion, "render_fusion_pixels", reoriented)
    changed = present(view)
    assert not changed.measurements and not changed.annotations


@pytest.mark.parametrize("kind", [PET, OVERLAY])
def test_ct_expansion_does_not_allow_past_pet_measurements_on_another_registration(pair, kind):
    view, base = opened(pair, kind)
    apply(drawing(base))
    apply(drawing(base, op="annotation"))
    view.view_group.fusion_registration.translate_col_mm = 1
    changed = present(view)
    assert not changed.measurements and not changed.annotations
    refused(drawing(changed, action="delete"))
    view.view_group.fusion_registration.translate_col_mm = 0
    assert len(present(view).measurements) == 1


@pytest.mark.parametrize("kind", PANES)
def test_fusion_preview_cannot_commit_or_replace_an_active_full_frame(pair, kind):
    view, final = opened(pair, kind)
    preview = service.render_view_by_id(view.view_id, fast_preview=True, fast_preview_full_resolution=True).meta
    assert preview.frame_id != final.frame_id
    assert not preview.supports_frame_check
    refused(drawing(preview))
    assert not view.measurements
    apply(drawing(final))
    assert len(view.measurements) == 1


@pytest.mark.parametrize("kind", PANES)
@pytest.mark.parametrize("rotation, mirror", [(0, False), (90, True)])
def test_fusion_marker_is_normalized_from_the_edges_of_the_displayed_bitmap(pair, kind, rotation, mirror):
    view, _ = opened(pair, kind)
    resize(view, 381, 244)
    view.zoom, view.offset_x, view.offset_y = 3.5, 12.25, -9.5
    view.rotation_degrees, view.hor_flip = rotation, mirror
    projection = present(view).fusion_projection
    # Both calibrated synthetic grids have a physical center of (31.5, 31.5, 8) mm.
    # The MIP projection uses the middle Y plane as its reference, not a sampled depth.
    p = np.array([31.5, 31.5, 8.])
    np.testing.assert_allclose(projection.reference_world, p)
    center = np.array([.5 + 12.25/381, .5 - 9.5/244])
    np.testing.assert_allclose([projection.reference_x, projection.reference_y], center)
    basis = np.array([projection.normalized_to_world_x, projection.normalized_to_world_y])
    np.testing.assert_allclose(projection.normalized_to_world_origin + center @ basis, p)
    # A displacement of seven canvas pixels along the displayed source columns equals two mm.
    step = [7/381, 0.] if not mirror else [0., -7/244]
    np.testing.assert_allclose(projection.normalized_to_world_origin + (center + step) @ basis, p+[2., 0., 0.])


@pytest.mark.parametrize("cached", [False, True])
def test_registration_pivot_uses_bitmap_edges_with_and_without_a_cached_layer(pair, cached):
    view, _ = opened(pair, OVERLAY)
    view.zoom, view.offset_x, view.offset_y = 4., 3., -8.
    present(view)
    origin = view.view_group.fusion_registration if cached else None
    assert (service._resolve_fusion_registration_cached_canvas_mapping(view, origin) is not None) == cached
    # A point 12 pixels right and 8 pixels above the panned center is (3,-2) mm.
    row, col = service._map_fusion_registration_canvas_point_to_plane_mm(
        view, canvas_x=128+3+12, canvas_y=128-8-8, origin_registration=origin)
    assert (row, col) == pytest.approx((-2., 3.))


def test_rotating_around_the_translated_center_preserves_the_existing_registration(pair):
    view, _ = opened(pair, OVERLAY)
    resize(view, 385, 404)
    view.zoom = 385 / 64
    present(view)

    def gesture(kind, pivot, **end):
        for action in ("start", "end"):
            apply(dict(viewId=view.view_id, opType="fusionRegistration", subOpType=kind,
                       actionType=action, pivotX=pivot[0], pivotY=pivot[1],
                       **(end if action == "end" else dict(x=0, y=0))))
        present(view)
        pose = view.view_group.fusion_registration
        return pose.translate_col_mm, pose.translate_row_mm, pose.rotation_degrees

    # Web gestures specify a pivot from the outside edge, in natural bitmap pixels.
    pivot = np.array([385., 404.]) / 2
    x, y, _ = gesture("translate", pivot, x=23, y=12)
    assert (x, y) == pytest.approx((23 / view.zoom, 12 / view.zoom))
    rotated = gesture("rotate", pivot + [23, 12], rotationDeltaDegrees=120.576)
    assert rotated == pytest.approx((x, y, -120.576), abs=1e-8)


@pytest.mark.parametrize("op", ["measurement", "annotation"])
@pytest.mark.parametrize("change", ["same-pet-slice", "different-ct", "registration", "resize"])
def test_legacy_fusion_write_cannot_follow_another_displayed_frame(pair, change, op):
    view, original = opened(pair, CT if change == "different-ct" else PET)
    legacy = drawing(original, op, name="late", sliceIndex=original.slice_info.current)
    del legacy["expectedFrameId"]
    # Repainting precisely the same sampling grid is still safe for older clients.
    assert present(view).frame_id == original.frame_id
    apply({**legacy, "actionType": "move"})
    original_index = view.view_group.fusion_axial_index
    if change == "registration":
        view.view_group.fusion_registration.translate_col_mm += 2
    elif change == "resize":
        resize(view, 320, 256)
    else:
        view.view_group.fusion_axial_index += 1
    current = present(view)
    assert current.frame_id != original.frame_id
    if change == "same-pet-slice":
        assert current.slice_info == original.slice_info

    refused(legacy)
    refused(drawing(original, op, name="stale"))
    assert not view.measurements and not view.annotations
    apply(drawing(current, op, name="new"))
    assert len(view.measurements) + len(view.annotations) == 1
    assert present(view).frame_id == current.frame_id
    refused({**legacy, "actionType": "delete", op + "Id": "new"})
    assert len(view.measurements) + len(view.annotations) == 1

    # The second plane's delayed command can also arrive after returning to the first.
    if change == "same-pet-slice":
        view.view_group.fusion_axial_index = original_index
        returned = present(view)
        assert returned.frame_id == original.frame_id
        refused(legacy)
        apply(drawing(returned, op, name="on-return"))
        assert len(view.measurements) + len(view.annotations) == 2
