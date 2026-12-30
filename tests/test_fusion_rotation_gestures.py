"""Exercise registration from actual CT/PT frames, including the sign of the sampled image."""
from io import BytesIO
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydicom import dcmread
from pydicom.uid import generate_uid

from app.main import fastapi_app
from app.schemas.view import FusionRegistrationArtifactExportRequest, ViewHoverRequest
from app.services.slice_service import sample_view
from app.services.viewer_service import viewer_service as service
from tests.support.dicom_phantoms import CT_PATIENT_ID, write_ct_series, write_pet_bqml_series
from tests.test_fusion_export_grid import _read, _submit
from tests.test_fusion_registration_source import _load_registration, _open_pair, clean  # noqa: F401
from tests.test_remote_drawing_frame import apply, present, resize


# Physical coordinates are in the displayed CT plane, relative to its center.
RIGHT_TO_DOWN = np.array([[0, -1], [1, 0]])
CENTER_LPS = np.array([8., 10., 4.])
MARKER = np.array([3., -1.])
OFFSET = np.array([2., 1.])


def _phantom(root, reverse=False):
    # The same 16 x 20 mm center-to-center span, at two different Y spacings.
    frame = generate_uid()
    write_ct_series(root / "ct", np.zeros((5, 21, 33)), frame_of_reference_uid=frame,
                    spacing_zyx_mm=(2., 1., .5), file_order=(3, 1, 0, 4, 2),
                    origin_patient_mm=(16., 0., 8.) if reverse else (0., 0., 0.),
                    orientation=(-1., 0., 0., 0., 1., 0.) if reverse else (1., 0., 0., 0., 1., 0.))
    pet = np.zeros((5, 41, 33))
    pet[2, 18, 22] = 1000  # LPS (11,9,4).
    files = write_pet_bqml_series(root / "pet", pet, spacing_zyx_mm=(2., .5, .5), patient_id=CT_PATIENT_ID)
    for path in files.paths:
        ds = dcmread(path)
        ds.FrameOfReferenceUID = frame
        ds.PatientName = "Synthetic^Truth"
        ds.save_as(path, enforce_file_format=True)
    view = _open_pair(root)
    resize(view, 129, 129)
    present(view)
    view.zoom, view.offset_x, view.offset_y = 4., 7., -3.
    group = view.view_group
    group.fusion_pet_unit = "source"
    group.fusion_alpha = 1.
    group.fusion_pet_pseudocolor_preset = "bw"
    group.fusion_pet_window.window_width, group.fusion_pet_window.window_center = 1000., 500.
    group.window.window_width, group.window.window_center = 1., 40.
    group.fusion_registration.translate_col_mm, group.fusion_registration.translate_row_mm = OFFSET
    service._sync_fusion_view_state_from_group(view)
    return view


def _canvas(view, point):
    return np.array([64.5 + 7, 64.5 - 3]) + _display(view) @ point * 4


def _display(view):
    turns = int(view.rotation_degrees // 90)
    flips = np.diag([-1 if view.hor_flip else 1, -1 if view.ver_flip else 1])
    return np.linalg.matrix_power(RIGHT_TO_DOWN, turns) @ flips


def _check_marker(view, point, *, preview=False):
    frame = service.render_view_by_id(view.view_id, image_format="png", fast_preview=preview,
                                      metadata_mode="fusion-registration-layer-preview" if preview else "full")
    image = np.asarray(Image.open(BytesIO(frame.image_bytes)).convert("RGB"))
    expected = _canvas(view, point)
    x, y = np.floor(expected).astype(int)
    assert image[y, x].max() > 200
    # One physical hot spot. A preview may use nearest-neighbor resampling.
    if preview:
        return
    assert image[y, x].max() == image.max()
    hover = service.handle_view_hover(ViewHoverRequest(
        viewId=view.view_id, x=expected[0]/129, y=expected[1]/129, frameId=frame.meta.frame_id))
    assert not hover.stale and hover.pixel_value == pytest.approx(1000)
    numeric = sample_view(service, service.snapshot_view_by_id_for_render(view.view_id))
    grid = numeric.header.geometry
    layers = np.frombuffer(numeric.pixels, dtype="<f4").reshape(2, grid.height, grid.width)
    row, col = np.unravel_index(np.nanargmax(layers[1]), layers[1].shape)
    assert layers[1, row, col] == pytest.approx(1000)
    physical = np.asarray(grid.pixel_to_patient) @ [col, row, 0., 1.]
    np.testing.assert_allclose(physical[:3], CENTER_LPS + [*point, 0.], atol=1e-6)


def _rotate(view, style, pivot, turns, *, cold=False):
    revision = view.view_group.fusion_revision
    origin = _canvas(view, pivot)
    start = np.array([12., 0.])
    stop = np.array([0., 12.*turns])
    for action in ("start", "move", "end"):
        message = dict(viewId=view.view_id, opType="fusionRegistration", subOpType="rotate",
                       actionType=action, interactionId="quarter-turn")
        vector = start if action == "start" else stop
        angle = 0 if action == "start" else turns * 90
        if style == "patient":
            def patient(delta):
                within = pivot + _display(view).T @ delta / 4
                return (CENTER_LPS + [*within, 0.]).tolist()
            message.update(coordinateSpace="patient-lps", expectedFusionRevision=revision,
                           patientAnchor=patient(start), patientPivot=patient(np.zeros(2)),
                           patientPoint=patient(vector))
        elif style == "native":
            # The original iOS gesture supplies a delta but no canvas pivot.
            message.update(x=angle * 3, rotationDeltaDegrees=angle)
        else:
            message.update(pivotX=origin[0], pivotY=origin[1])
            if style == "bitmap":
                message.update(rotationDeltaDegrees=angle)
            elif style == "pointer":
                message.update(anchorX=origin[0]+12, anchorY=origin[1])
            if style in {"pointer", "incremental"}:
                message.update(currentX=origin[0]+vector[0], currentY=origin[1]+vector[1])
        if cold and action != "start":
            service._clear_fusion_registration_overlay_frame_locks(view.view_group)
            service._fusion_registration_pet_layer_cache.clear()
        apply(message)
        if action != "start":
            yield action


@pytest.mark.parametrize("style", ["bitmap", "pointer", "incremental", "native", "patient"])
@pytest.mark.parametrize("turns,rotation,flip_x,flip_y,reverse", [
    (1, 0, False, False, False), (-1, 90, True, False, True),
    (1, 270, False, True, False), (-1, 180, True, True, True),
])
def test_grabbed_marker_follows_the_pointer_in_both_renderers(
        tmp_path, style, turns, rotation, flip_x, flip_y, reverse):
    view = _phantom(tmp_path, reverse=reverse)
    view.rotation_degrees, view.hor_flip, view.ver_flip = rotation, flip_x, flip_y
    origin = OFFSET + MARKER
    _check_marker(view, origin)
    pivot = np.zeros(2) if style == "native" else np.array([1., -1.])
    # Compose known screen-space quarter turns. No server rotation/geometry
    # helper participates in computing the expected physical landmark.
    rot = _display(view).T @ (turns * RIGHT_TO_DOWN) @ _display(view)
    expected = pivot + rot @ (origin - pivot)
    translation = pivot + rot @ (OFFSET - pivot)
    for action in _rotate(view, style, pivot, turns, cold=reverse and style == "bitmap"):
        _check_marker(view, expected, preview=action == "move")
        pose = view.view_group.fusion_registration
        assert (pose.translate_col_mm, pose.translate_row_mm) == pytest.approx(translation)
        assert pose.rotation_degrees == pytest.approx(-90 * rot[1, 0])


def _sidecar(view):
    result = service.export_fusion_registration_artifact(
        FusionRegistrationArtifactExportRequest(viewId=view.view_id, mode="br"))
    return json.loads(result.file_bytes)


def _check_dicom(view, destination, point):
    with TestClient(fastapi_app) as client:
        reply = _submit(client, view, destination, False, _sidecar(view)["registration"])
    result = _read(reply, False)
    assert len(result) == 5
    middle, = [ds for ds in result if ds.ImagePositionPatient[2] == 4.]
    image = middle.pixel_array.astype(float)
    image[image == middle.get("PixelPaddingValue", -1)] = np.nan
    actual = image * float(middle.RescaleSlope) + float(middle.RescaleIntercept)
    row, col = np.unravel_index(np.nanargmax(actual), actual.shape)
    assert (row, col) == (10 + point[1], 16 + 2 * point[0])
    assert actual[row, col] == pytest.approx(1000, abs=.02)


@pytest.mark.parametrize("style", ["bitmap", "patient"])
def test_existing_sampling_angle_survives_sidecar_and_dicom_round_trip(tmp_path, style):
    view = _phantom(tmp_path)
    legacy = _sidecar(view)
    # A preexisting +90 on the standard acquisition is a positive *sampling*
    # angle. It has always placed (3,-1) at (-1,-3), plus translation.
    legacy["registration"]["rotationDegrees"] = 90.
    assert _load_registration(view, legacy)
    _check_marker(view, np.array([1., -2.]))
    _check_dicom(view, tmp_path / "legacy", np.array([1., -2.]))
    assert _sidecar(view)["registration"] == legacy["registration"]
    # A clockwise drag around the translated center cancels that stored angle.
    list(_rotate(view, style, OFFSET, 1))
    _check_marker(view, OFFSET + MARKER)
    sidecar = _sidecar(view)
    assert sidecar["registration"] == pytest.approx(
        dict(translateRowMm=1., translateColMm=2., rotationDegrees=0.))
    assert _load_registration(view, legacy)
    assert _load_registration(view, sidecar)
    _check_marker(view, OFFSET + MARKER)
    _check_dicom(view, tmp_path / "zero", OFFSET + MARKER)
    # A second turn gives a newly written, nonzero sampling angle.
    list(_rotate(view, style, OFFSET, 1))
    current = _sidecar(view)
    assert current["registration"] == pytest.approx(
        dict(translateRowMm=1., translateColMm=2., rotationDegrees=-90.))
    assert _load_registration(view, legacy)
    assert _load_registration(view, current)
    _check_marker(view, np.array([3., 4.]))
    _check_dicom(view, tmp_path / "new", np.array([3., 4.]))
