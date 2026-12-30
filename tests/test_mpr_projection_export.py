"""Projected images are captures of a slab, not spatial references to a source slice."""
import base64
from io import BytesIO

import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image
from pydicom import dcmread
from pydicom.uid import SecondaryCaptureImageStorage

from app.schemas.view import ViewOperationRequest
from app.services.viewer_service import viewer_service as service
from app.sockets.runtime import RenderRequest, ViewSocketHub
from tests.test_numeric_dicom_export import snapshot_for
from tests.test_numeric_slice import create_view, volume_series  # noqa: F401


def _set_projection(view, enabled, algorithm="maximum", thickness=(5, 10, 20)):
    config = {
        "enabled": enabled, "algorithm": algorithm,
        "viewports": {key: {"thickness": mm}
                      for key, mm in zip(("mpr-ax", "mpr-cor", "mpr-sag"), thickness, strict=True)},
    }
    service.handle_view_operation(ViewOperationRequest(
        viewId=view.view_id, opType="mprMipConfig", actionType="end", mprMipConfig=config,
    ), defer_render=True)


def _frame(view, image_format="png"):
    return service.render_view_by_id(view.view_id, image_format=image_format)


def _export(view, kind, **kwargs):
    return service.export_view_by_id(view.view_id, kind, workspace_id=view.workspace_id, **kwargs).file_bytes


def _capture(view, numeric):
    rendered = _frame(view)
    if not numeric:
        return {"expected_frame_id": rendered.meta.frame_id}, rendered.image_bytes
    # Use a distinct client raster. The saved capture must preserve it rather
    # than silently replacing it with a new server-rendered presentation.
    _, snapshot = snapshot_for(view)
    with Image.open(BytesIO(rendered.image_bytes)) as original:
        rgb = original.convert("RGB")
        rgb.putpixel((7, 5), (1, 200, 199))
        output = BytesIO()
        rgb.save(output, format="PNG")
    snapshot.image_png = base64.b64encode(output.getvalue()).decode()
    return {"client_snapshot": snapshot}, output.getvalue()


@pytest.mark.parametrize("plane,mm", [("AX", 5), ("COR", 10), ("SAG", 20)])
@pytest.mark.parametrize("numeric", [False, True])
def test_mip_captures_describe_the_projected_pane_without_burning_pixels(volume_series, plane, mm, numeric):
    view = create_view(volume_series[0], plane)
    _frame(view)
    _set_projection(view, True)
    args, shown = _capture(view, numeric)
    sc = dcmread(BytesIO(_export(view, "dicom", **args)))
    with Image.open(BytesIO(shown)) as source, Image.open(BytesIO(_export(view, "png", **args))) as png:
        np.testing.assert_array_equal(np.asarray(png.convert("RGB")), np.asarray(source.convert("RGB")))
        np.testing.assert_array_equal(sc.pixel_array, np.asarray(source.convert("RGB")))
        description = png.info.get("Description")
    assert sc.SOPClassUID == SecondaryCaptureImageStorage
    for tag in ("SliceThickness", "ImagePositionPatient", "ImageOrientationPatient", "SourceImageSequence"):
        assert tag not in sc
    for text in (description, sc.SeriesDescription, sc.get("DerivationDescription")):
        assert text and plane in text and "MIP" in text and f"{mm} mm" in text
    assert description == sc.DerivationDescription
    for item in (view.view_id, view.series_id, str(sc.PatientID), str(sc.PatientName), str(sc.StudyInstanceUID)):
        assert item not in description
    with pytest.raises(HTTPException) as rejected:
        _export(view, "dicom-sr", **args)
    assert rejected.value.status_code == 422


@pytest.mark.parametrize("image_format", ["png", "webp"])
@pytest.mark.parametrize("long_edge", [None, 512])
def test_frozen_still_uses_its_own_projection_after_next_change(volume_series, image_format, long_edge):
    view = create_view(volume_series[0], "COR")
    _frame(view)

    def freeze():
        result = _frame(view, image_format)
        payload = ViewSocketHub.build_still_payload(view.view_id, result, RenderRequest(image_format=image_format))
        return payload["exportFrameToken"], result.image_bytes

    plain, _ = freeze()
    _set_projection(view, True)
    slab, shown = freeze()
    _set_projection(view, True, "minimum", (20, 40, 5))
    with Image.open(BytesIO(_export(view, "png", export_frame_token=slab, png_long_edge=long_edge))) as frozen:
        if long_edge:
            assert max(frozen.size) == long_edge
        else:
            with Image.open(BytesIO(shown)) as original:
                np.testing.assert_array_equal(np.asarray(frozen.convert("RGB")), np.asarray(original.convert("RGB")))
        description = frozen.info.get("Description", "")
        assert "COR" in description and "MIP" in description and "10 mm" in description
        assert "40 mm" not in description
    with Image.open(BytesIO(_export(view, "png", export_frame_token=plain))) as original:
        assert "Description" not in original.info


@pytest.mark.parametrize("algorithm,label", [
    ("minimum", "MinIP"), ("average", "Average"), ("sum", "Sum"),
])
def test_other_slab_algorithms_and_inactive_panes_are_not_marked_as_maximum(volume_series, algorithm, label):
    view = create_view(volume_series[0], "SAG")
    _frame(view)
    _set_projection(view, True, algorithm)
    with Image.open(BytesIO(_export(view, "png"))) as projected:
        description = projected.info.get("Description", "")
        assert label in description and "20 mm" in description
    _set_projection(view, True, algorithm, (10, 20, 0))
    for enabled in (True, False):
        if not enabled:
            _set_projection(view, False)
        plain = _frame(view)
        assert _export(view, "png") == plain.image_bytes
        sc = dcmread(BytesIO(_export(view, "dicom")))
        assert sc.SeriesDescription == "Exported SAG" and "DerivationDescription" not in sc


@pytest.mark.parametrize("numeric", [False, True])
def test_earlier_projection_cannot_be_exported_as_a_newer_plane(volume_series, numeric):
    view = create_view(volume_series[0], "AX")
    _frame(view)
    _set_projection(view, True)
    args, _ = _capture(view, numeric)
    _set_projection(view, False)
    for kind in ("png", "dicom", "dicom-sr"):
        with pytest.raises(HTTPException) as failure:
            _export(view, kind, **args)
        assert failure.value.status_code == 409
