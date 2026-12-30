"""Measurement text on narrow exports must not cover a small ROI when a clear placement exists."""
import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydicom import dcmread

from app.main import fastapi_app
from app.schemas.view import ViewExportOverlaysPayload
from app.services.viewer_service import viewer_service
from tests.test_numeric_dicom_export import snapshot_for
from tests.test_numeric_fusion_interaction import fusion


LINES = [
    "Width 7.7 mm", "Height 9.9 mm", "Area 76.0 mm2",
    "CT Mean 78 HU", "CT Min 75 HU", "CT Max 81 HU", "CT SD 1.58 HU",
    "PET Mean 14.9 g/ml (SUVbw)", "PET Min 14.4 g/ml (SUVbw)",
    "PET Max 15.4 g/ml (SUVbw)", "PET SD 0.319 g/ml (SUVbw)",
]


@pytest.mark.parametrize("fmt", ["png", "dicom"])
def test_numeric_fusion_export_preserves_rect_and_all_label_lines(fusion, fmt):
    view, _ = fusion
    frame, capture = snapshot_for(view)
    body = capture.model_dump(by_alias=True, exclude_none=True)
    buf = io.BytesIO()
    Image.new("RGB", (305, 315), (71, 54, 50)).save(buf, "PNG")
    body.update(width=305, height=315, imagePng=base64.b64encode(buf.getvalue()).decode(),
                expectedMprRevision=frame.header.metadata["fusionInfo"]["revision"],
                screenToPixel=[1/64, 0, 0, 1/64, 0, 0])
    body["measurements"][0].update(toolType="rect", layer="pet", labelLines=LINES,
        pixelPoints=[[x/64, y/64] for x,y in [(146,141),(171,141),(171,173),(146,173),(146,141)]])
    client = TestClient(fastapi_app)

    def export(lines):
        roi = dict(toolType="rect", measurementId="m1", points=[], labelLines=lines)
        result = client.post("/api/v1/view/export", json=dict(viewId=view.view_id, exportFormat=fmt,
                             clientSnapshot=body, overlays=dict(measurements=[roi])))
        result.raise_for_status()
        stream = io.BytesIO(result.content)
        return np.asarray(Image.open(stream).convert("RGB")) if fmt == "png" else dcmread(stream).pixel_array

    labelled = export(LINES)
    plain = export([])
    np.testing.assert_array_equal(labelled[138:177,143:175], plain[138:177,143:175])
    # Every line of the real combined CT and PET label remains visible.
    occupied = (labelled.min(axis=2) > 180).any(axis=1)
    assert np.count_nonzero(np.diff(np.r_[False, occupied].astype(int)) == 1) == len(LINES)


@pytest.mark.parametrize("kind", ["rect", "ellipse", "freeform"])
@pytest.mark.parametrize("left", [32, 146, 251])
def test_remote_measurement_text_avoids_its_own_outline(kind, left):
    def export(lines):
        points = [(left, 141), (left + 25, 173)]
        if kind == "freeform":
            points.append((left, 173))
        overlays = ViewExportOverlaysPayload(measurements=[dict(
            measurementId="roi", toolType=kind, labelLines=lines,
            points=[dict(x=x/305, y=y/315) for x,y in points],
        )])
        return np.asarray(viewer_service._apply_export_overlays(Image.new("RGB", (305,315)), overlays))

    labelled, plain = export(LINES), export([])
    assert np.any(labelled != plain)
    np.testing.assert_array_equal(labelled[138:177, left-3:left+29], plain[138:177, left-3:left+29])


@pytest.mark.parametrize("annotation", [False, True])
def test_clear_measurement_and_explicit_arrow_keep_original_label_position(annotation):
    points = [{"x": 0.25, "y": 0.5}, {"x": 0.5, "y": 0.5}]
    if annotation:
        overlays = ViewExportOverlaysPayload(annotations=[dict(
            annotationId="a", toolType="arrow", text="Note", points=points,
        )])
        x, y = 100 + 12, 160 - 30
    else:
        overlays = ViewExportOverlaysPayload(measurements=[dict(
            measurementId="m", toolType="line", labelLines=["20 mm"], points=points,
        )])
        x, y = 200 + 12, 160 - 32
    image = viewer_service._apply_export_overlays(Image.new("RGB", (400, 320)), overlays)
    assert image.getpixel((x + 8, y)) == (108, 201, 255)
    assert image.getpixel((x + 8, y - 1)) == (0, 0, 0)
