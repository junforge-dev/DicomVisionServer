from __future__ import annotations

from base64 import b64decode
from io import BytesIO

import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image

from app.models.viewer import ViewGroupRecord, ViewRecord
from app.schemas.slice import MprLocatorRequest
from app.services import mpr_locator
from app.services.view_registry import view_registry
from tests.test_mpr_oblique import _build_service_with_stubbed_series
from tests.test_mpr_volume_projection import CAMERA, _fixture, _points, _truth


@pytest.fixture()
def case(monkeypatch):
    service, series, _ = _build_service_with_stubbed_series(monkeypatch)
    series.instances = [object()]
    series.volume_cache_key = "fixture"
    data, geom, state = _fixture()
    monkeypatch.setattr(service, "_get_series_volume", lambda *_: data)
    monkeypatch.setattr(service, "_get_series_volume_geometry", lambda *_: geom)
    group = ViewGroupRecord(group_id="g", group_type="mpr", workspace_id="a", series_id=series.series_id,
                            mpr_revision=3, mpr_segmentation=state)
    service._refresh_mpr_segmentation_stats(state, data, geom)
    ax = ViewRecord("ax", series.series_id, "AX", workspace_id="a", view_group=group, is_initialized=True)
    vr = ViewRecord("vr", series.series_id, "3D", workspace_id="a", is_initialized=True, source_revision=1)
    vr.width, vr.height = 140, 60
    monkeypatch.setitem(view_registry._view_by_id, "ax", ax)
    monkeypatch.setitem(view_registry._view_by_id, "vr", vr)
    frame, version = service._build_remote_frame_identity(vr, series)
    vr.volume_camera = (frame, CAMERA)
    request = MprLocatorRequest(viewId="vr", mprViewId="ax", frameId=frame, dataVersion=version,
                                volumeClipToken=service._volume_clip_token(vr, *vr.volume_camera),
                                expectedMprRevision=3, clientRevision=5)
    return service, request, ax, vr, data


def test_locator_transparent_png_and_workspace_ownership(case):
    service, request, _, _, data = case
    res = mpr_locator.request_locator(service, request, "a")
    with Image.open(BytesIO(b64decode(res.png, validate=True))) as image:
        assert _points(np.asarray(image)) == _truth(np.argwhere(data > 300))
    assert res.model_dump(exclude={"png"}) == request.model_dump()
    with pytest.raises(HTTPException) as exc:
        mpr_locator.request_locator(service, request, "b")
    assert exc.value.status_code == 404


@pytest.mark.parametrize("change", [
    "mpr", "volume", "settings", "replaced", "series", "selection", "camera",
    "series-id", "phase", "clipped", "table", "closed", "reanchor",
])
@pytest.mark.parametrize("when", ["before", "during"])
def test_locator_does_not_publish_after_camera_or_selection_change(case, monkeypatch, change, when):
    service, request, ax, vr, data = case

    def alter():
        if change == "mpr":
            ax.view_group.mpr_revision += 1
        elif change == "volume":
            vr.source_revision += 1
        elif change == "settings":
            vr.width += 1
        elif change == "replaced":
            ax.view_group.mpr_segmentation.client_revision += 1
        elif change == "series":
            ax.series_id = "other"
        elif change == "selection":
            ax.view_group.mpr_segmentation.enabled = False
        elif change == "camera":
            vr.volume_camera = (request.frame_id, CAMERA[:1] + (1.,) + CAMERA[2:])
        elif change == "series-id":
            vr.series_id = "other"
        elif change == "phase":
            ax.uses_four_d_source = True
        elif change == "clipped":
            vr.volume_clip_points = ((0., 0.), (.5, 0.), (0., .5))
        elif change == "table":
            vr.volume_remove_bed = True
        elif change == "reanchor":
            ax.view_group.pending_mpr_reanchor = object()
        elif change == "closed":
            monkeypatch.delitem(view_registry._view_by_id, "vr")
        return data

    if when == "before":
        alter()
        monkeypatch.setattr(service, "_get_series_volume", lambda *_: pytest.fail("stale view touched volume"))
    else:
        monkeypatch.setattr(service, "_get_series_volume", lambda *_: alter())

    with pytest.raises(HTTPException) as exc:
        mpr_locator.request_locator(service, request, "a")
    assert exc.value.status_code in (404, 409, 422)


@pytest.mark.parametrize("phase", ["start", "move"])
@pytest.mark.parametrize("old_revision", [True, False])
def test_projection_requires_a_committed_selection(case, phase, old_revision):
    from app.schemas.view import ViewOperationRequest

    service, request, ax, _, data = case
    config = service._serialize_mpr_segmentation_config(ax.view_group.mpr_segmentation)
    # Desktop drags intentionally retain the prior statistics for the panel.
    assert config.threshold_regions[0].stats is not None
    config.threshold_regions[0].threshold_value = 680.0
    if not old_revision:
        config.client_revision += 1
        request.client_revision += 1
    edit = ViewOperationRequest(viewId="ax", opType="mprSegmentation", actionType=phase,
                                mprSegmentationConfig=config)
    service._handle_mpr_segmentation_config(ax, edit, refresh_stats=phase != "move")
    with pytest.raises(HTTPException) as exc:
        mpr_locator.request_locator(service, request, "a")
    assert exc.value.status_code == 409

    edit.action_type = "end"
    service._handle_mpr_segmentation_config(ax, edit)
    res = mpr_locator.request_locator(service, request, "a")
    with Image.open(BytesIO(b64decode(res.png, validate=True))) as image:
        assert _points(np.asarray(image)) == _truth(np.argwhere(data > 680))


def test_locator_only_applies_matching_local_palette_without_changing_stats(case):
    service, request, ax, _, _ = case
    state = ax.view_group.mpr_segmentation
    stats = state.threshold_regions[0].stats
    payload = request.model_dump()
    payload.update(palette=[dict(kind="box", id="T", color="#0123f0")], opacity=.75)
    res = mpr_locator.request_locator(service, MprLocatorRequest.model_validate(payload), "a")
    assert res.model_dump(exclude={"png"}) == payload
    with Image.open(BytesIO(b64decode(res.png, validate=True))) as image:
        values = np.asarray(image)
        assert np.any(values[:, :, 3])
        assert np.all(values[values[:, :, 3] > 0] == [1, 35, 240, 191])
    assert state.threshold_regions[0].stats is stats
    assert state.threshold_regions[0].color == "#ff00ff" and state.opacity == .45
    for invalid in ([], payload["palette"] * 2, [dict(kind="sphere", id="T", color="#123456")],
                    [dict(kind="box", id="other", color="#123456")]):
        with pytest.raises(HTTPException) as exc:
            mpr_locator.request_locator(service, MprLocatorRequest.model_validate({**payload, "palette": invalid}), "a")
        assert exc.value.status_code == 409
