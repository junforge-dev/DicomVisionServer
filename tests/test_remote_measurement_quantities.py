"""Read the saved DICOM numbers independently from the displayed, rounded labels."""
from __future__ import annotations

import io
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydicom import dcmread

from app.main import fastapi_app
from app.services.series_registry import series_registry
from tests.test_fusion_drawing_frame import pair
from tests.test_live_export_identity import PATH, request
from tests.test_remote_drawing_frame import apply, drawing, opened, present


def _save(view, meta, *, stale=False, kind="dicom-sr"):
    body = request(view, kind, meta.frame_id)
    items = [i.model_dump(by_alias=True, exclude_none=True) for i in meta.measurements]
    assert items
    if stale:
        # Simulate a lagging overlay, not the contents of the selected record.
        for item in items:
            item["labelLines"] = ["Old: 9999.0 mm"]
            item["quantities"] = [{"name": "Length", "value": 9999.0, "unit": "mm"}]
    body["overlays"] = {"measurements": items, "annotations": []}
    response = TestClient(fastapi_app).post(PATH, json=body)
    assert response.status_code == 200, response.content[:256]
    return dcmread(io.BytesIO(response.content))


def _read_numbers(doc):
    def children(dataset):
        for child in getattr(dataset, "ContentSequence", []):
            if child.ValueType == "NUM":
                yield child
            yield from children(child)

    numbers = {}
    for child in children(doc):
        name = child.ConceptNameCodeSequence[0].CodeMeaning.casefold()
        assert name not in numbers
        value, = child.MeasuredValueSequence
        assert hasattr(value, "FloatingPointValue"), (name, value.NumericValue)
        full = float(value.FloatingPointValue)
        assert float(value.NumericValue) == pytest.approx(full, rel=6e-12, abs=1e-13)
        unit, = value.MeasurementUnitsCodeSequence
        numbers[name] = full, unit.CodeValue
    return numbers


def _check(numbers, name, expected, unit):
    value, code = numbers[name]
    assert value == pytest.approx(expected, rel=1e-10, abs=1e-10)
    assert code == unit


@pytest.mark.parametrize("kind", ["Stack", "PET"])
@pytest.mark.parametrize("stale", [False, True])
def test_length_keeps_sub_display_precision_and_uses_registered_geometry(pair, kind, stale):
    view, first = opened(pair[int(kind == "PET")].series_id, kind)
    scale = 64 / (.98 if kind == "PET" else 1.)
    delta = 35.915384615 / scale / 2
    points = [dict(x=.5-delta, y=.5), dict(x=.5+delta, y=.5)]
    apply(drawing(first, points=points))
    view.zoom *= 1.25
    view.rotation_degrees = 90
    view.hor_flip = True
    view.offset_x, view.offset_y = 3, -2
    doc = _save(view, present(view), stale=stale)
    coords = next(e.value for e in doc.iterall() if e.keyword == "GraphicData")
    assert math.dist(coords[:2], coords[2:]) == pytest.approx(35.915384615, abs=4e-6)
    numbers = _read_numbers(doc)
    assert set(numbers) == {"length"}
    _check(numbers, "length", 35.915384615, "mm")
    texts = [str(e.value) for e in doc.iterall() if e.keyword == "TextValue"]
    assert "35.9 mm" in texts
    assert not any("9999.0" in s for s in texts)


@pytest.mark.parametrize("tool", ["rect", "ellipse"])
def test_series_roi_resamples_current_plane_and_keeps_physical_dimensions(pair, tool):
    view, first = opened(pair[0].series_id)
    points = [dict(x=.31, y=.405), dict(x=.572, y=.795)]
    apply(drawing(first, subOpType=tool, scope="series", sliceIndex=view.current_index, points=points))
    previous = view.current_index
    view.current_index += 1
    current = present(view)
    doc = _save(view, current, stale=True)
    source = series_registry.get(view.series_id).instances[previous + 1]
    assert {e.value for e in doc.iterall() if e.keyword == "ReferencedSOPInstanceUID"} == {source.sop_instance_uid}
    numbers = _read_numbers(doc)
    w, h = 64 * (.572 - .31), 64 * (.795 - .405)
    _check(numbers, "width", w, "mm")
    _check(numbers, "height", h, "mm")
    _check(numbers, "area", w * h * (math.pi / 4 if tool == "ellipse" else 1), "mm2")
    for name in ("mean", "min", "max"):
        _check(numbers, name, (previous + 1) * 100 + 20, "[hnsf'U]")
    _check(numbers, "sd", 0, "[hnsf'U]")
    yy, xx = np.indices((64, 64))
    # The wire points are bitmap center indices divided by 256. Each
    # 64-pixel source axis occupies the full canvas at four pixels per cell.
    cx = (.441 * 256 + .5) / 4 - .5
    cy = (.60 * 256 + .5) / 4 - .5
    dx, dy = (xx - cx) * 2 / w, (yy - cy) * 2 / h
    inside = np.maximum(abs(dx), abs(dy)) <= 1 if tool == "rect" else (dx**2 + dy**2 <= 1)
    _check(numbers, "sample count", np.count_nonzero(inside), "1")


@pytest.mark.parametrize("tool", ["angle", "alignment-horizontal", "alignment-vertical"])
def test_angle_uses_degrees_and_preserves_precision(pair, tool):
    view, first = opened(pair[0].series_id)
    origin, end = dict(x=.25, y=.65), dict(x=.71, y=.4)
    points = ([dict(x=.75, y=.65)] if tool == "angle" else []) + [origin, end]
    apply(drawing(first, subOpType=tool, points=points))
    numbers = _read_numbers(_save(view, present(view)))
    degree = math.degrees(math.atan2(.25, .46))
    if tool == "angle":
        _check(numbers, "angle", degree, "deg")
    else:
        _check(numbers, "deviation", degree if tool.endswith("horizontal") else 90 - degree, "deg")
        _check(numbers, "length", 64 * math.hypot(.46, .25), "mm")


def test_source_record_supplies_gsps_label_as_well_as_outline(pair):
    view, first = opened(pair[0].series_id)
    apply(drawing(first, points=[dict(x=.31, y=.5), dict(x=.572, y=.5)]))
    doc = _save(view, present(view), stale=True, kind="dicom-gsps")
    labels = " ".join(str(e.value) for e in doc.iterall() if e.keyword == "UnformattedTextValue")
    assert "9999.0" not in labels
    assert "16.8 mm" in labels
