"""A physical threshold box has three independent, perpendicular directions."""
import asyncio
from math import sqrt
from unittest.mock import AsyncMock

import numpy as np
import pytest

from app.schemas.view import MprThresholdRegionBox
from app.sockets import handlers
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_mpr_intensity import command, frame, register
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import apply, present


@pytest.fixture
def ct(tmp_path):
    _clear_viewer_state()
    series, image = register(tmp_path, "CT")
    yield create_view(series.series_id, "AX"), image
    _clear_viewer_state()


@pytest.mark.parametrize("row,col,normal", [
    ((1, 0, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 2, 0), (1, 0, 0), (0, -3, 0)),
    ((0, 2, 0), (1, 0, 0), (-1, 0, 0)),
    ((1, 1, 0), (2, 1, 0), (0, 0, 1)),
    ((0, 1, 0), (1, 0, 0), (.00011, 0, 1)),
    ((0, 1, 0), (1, 0, 0), (0, 0, 0)),
    ((0, 1, 0), (1, 0, 0), (0, 0, 1.e-7)),
    ((0, 1, 0), (1, 0, 0), (0, 0, 1.e250)),
    ((0, 1, 0), (float("nan"), 0, 0), (0, 0, 1)),
])
@pytest.mark.parametrize("bounded", [True, False])
def test_invalid_box_does_not_replace_active_region(ct, monkeypatch, row, col, normal, bounded):
    view, _ = ct
    good = command(view, {"thresholdValue": 200})
    apply(good)
    previous = view.mpr_segmentation
    bad = command(view, {"thresholdValue": 260, **({"upperThreshold": 450} if bounded else {})})
    region = bad["mprSegmentationConfig"]["thresholdRegions"][0]
    region["box"].update(rowWorld=row, colWorld=col, normalWorld=normal)
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", bad))
    assert reply == {"ok": False, "code": "invalid-region-geometry"}
    assert view.mpr_segmentation is previous
    server.emit.assert_not_called()
    apply(good)
    assert view.mpr_segmentation.statistics_confirmed


@pytest.mark.parametrize("slope", [-1, 1])
@pytest.mark.parametrize("direction", [-1, 1])
def test_oblique_axes_preserve_physical_selection_in_both_handednesses(ct, slope, direction):
    view, image = ct
    data = command(view, {"thresholdValue": 2300.5, "upperThreshold": 2570.5})
    box = data["mprSegmentationConfig"]["thresholdRegions"][0]["box"]
    box.update(centerWorld=(6, 6, 4), widthMm=9.8, heightMm=4.7, depthMm=2.5,
               rowWorld=(3 * slope, 4, 0), colWorld=(4, -3 * slope, 0),
               normalWorld=(0, 0, direction * 2))
    apply(data)
    # The phantom has 2 mm isotropic spacing. Only slice z=2 intersects.
    # Resolve the 3-4-5 directions directly at the original sample centers.
    expected = [v for (y, x), v in np.ndenumerate(image[2])
                if abs(3 * slope * (x - 3) + 4 * (y - 3)) <= 5.875
                and abs(4 * (x - 3) - 3 * slope * (y - 3)) <= 12.25
                and 2300.5 < v <= 2570.5]
    assert expected
    for result in (frame(view), present(view).model_dump(by_alias=True)):
        region = result["mprSegmentationConfig"]["thresholdRegions"][0]
        stats = region["stats"]
        assert stats["sampleCount"] == len(expected)
        assert stats["huMean"] == pytest.approx(np.mean(expected))
        assert stats["huMin"] == min(expected) and stats["huMax"] == max(expected)
        assert region["box"]["normalWorld"][2] == direction


@pytest.mark.parametrize("invalid", [
    {"centerWorld": [0, 0, float("inf")]},
    {"heightMm": float("inf")},
    {"rowWorld": [0, 1]},
    {"normalWorld": [0, None, 1]},
])
def test_bad_box_shape_returns_validation_error_without_clearing(ct, monkeypatch, invalid):
    view, _ = ct
    data = command(view, {"thresholdValue": 260}, action="move")
    data["mprSegmentationConfig"]["thresholdRegions"][0]["box"].update(invalid)
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    assert asyncio.run(handlers._handle_operation(server, "sid", data)) == {
        "ok": False, "code": "invalid-region-geometry",
    }
    server.emit.assert_not_called()


def test_normalized_direction_accepts_inclusive_angle_tolerance():
    MprThresholdRegionBox(
        centerWorld=[0, 0, 0], rowWorld=[2, 0, 0], colWorld=[1, sqrt(1e8 - 1), 0],
        normalWorld=[0, 0, -1],
    )
