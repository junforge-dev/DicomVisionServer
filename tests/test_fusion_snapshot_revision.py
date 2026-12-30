"""Numeric export must check the revision emitted by the displayed fusion group."""
import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydicom import dcmread

from app.main import fastapi_app
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewCreateRequest
from app.services.slice_service import request_slice
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.test_fusion_drawing_frame import BOX, CT, MIP, OVERLAY, PANES, PET, pair
from tests.test_numeric_fusion_interaction import fusion, operation
from tests.test_remote_drawing_frame import apply, drawing, present, refused, resize


def translated(view, plane):
    group = view.view_group
    old = group.fusion_revision
    pivot = plane.center_world
    anchor = pivot + plane.row_world * 2
    point = anchor + plane.col_world
    for action, current in (("start", anchor), ("move", point), ("end", point)):
        result = viewer_service.handle_view_operation(
            operation(view, old, action, current, anchor, pivot), defer_render=True
        )
    # app.sockets.runtime copies this revision into the numeric frame's mprRevision.
    assert result.mpr_revision == group.fusion_revision != group.mpr_revision
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    assert frame.header.metadata["fusionInfo"]["revision"] == result.mpr_revision
    return frame, result.mpr_revision


@pytest.mark.parametrize("kind", ["png", "dicom"])
def test_registered_fusion_exports_current_revision_but_rejects_stale_revision(fusion, kind):
    view, plane = fusion
    frame, revision = translated(view, plane)
    client = TestClient(fastapi_app)
    pixels = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(8, 12, 3)
    image = io.BytesIO()
    Image.fromarray(pixels).save(image, format="PNG")
    snapshot = dict(
        frameId=frame.header.frame_id, dataVersion=frame.header.data_version,
        sliceIndex=frame.header.metadata["slice_info"]["current"], width=12, height=8,
        imagePng=base64.b64encode(image.getvalue()).decode(),
    )

    def export(**fields):
        return client.post("/api/v1/view/export", json={
            "viewId": view.view_id, "clientSnapshot": {**snapshot, **fields}, "exportFormat": kind,
        })

    current = export(expectedMprRevision=revision)
    assert current.status_code == 200, current.text[:120]
    encoded = io.BytesIO(current.content)
    actual = np.asarray(Image.open(encoded).convert("RGB")) if kind == "png" else dcmread(encoded).pixel_array
    np.testing.assert_array_equal(actual, pixels)
    assert export(expectedMprRevision=view.view_group.mpr_revision).status_code == 409
    assert export(expectedMprRevision=revision + 1).status_code == 409
    assert export(expectedMprRevision=revision, frameId="different").status_code == 409
    assert export(expectedMprRevision=revision, dataVersion="different").status_code == 409
    assert export().status_code == 200  # A legacy caller has no revision to compare.


def test_fusion_slice_accepts_only_the_current_sampling_revision(fusion):
    view, plane = fusion
    frame, revision = translated(view, plane)
    client = TestClient(fastapi_app)

    def sample(value):
        return client.post("/api/v1/view/slice", json={
            "viewId": view.view_id, "expectedMprRevision": value,
        })

    assert sample(view.view_group.mpr_revision).status_code == 409
    current = sample(revision)
    assert current.status_code == 200
    assert current.headers["x-slice-frame-id"] == frame.header.frame_id


def _linked_panes(series):
    panes = {}
    for kind in PANES:
        item = view_registry.create(ViewCreateRequest(
            seriesId=series[0].series_id, secondarySeriesId=series[1].series_id,
            viewType=kind, viewGroupKey="test-linked-revisions",
        ))
        view = view_registry.get(item.view_id)
        resize(view, 256, 256)
        panes[kind] = view
    assert len({id(view.view_group) for view in panes.values()}) == 1
    return panes


def test_registered_ct_grid_is_sent_to_numeric_subscribers(pair):
    panes = _linked_panes(pair)
    ct, overlay = panes[CT], panes[OVERLAY]

    def sample():
        return request_slice(viewer_service, SliceRequest(viewId=ct.view_id), ct.workspace_id).header

    original = sample()
    group = ct.view_group
    start = group.fusion_revision
    pivot = np.asarray(original.geometry.pixel_to_patient)[:3, 3]
    anchor = pivot + np.array([10., 10., 0.])
    for action in ("start", "move", "end"):
        point = anchor if action == "start" else anchor + [0., 2., 0.]
        sent = viewer_service.handle_view_operation(
            operation(overlay, start, action, point, anchor, pivot), defer_render=True
        )
        if action == "move":
            assert set(sent.broadcast_view_ids) == {overlay.view_id, panes[PET].view_id}
            assert sent.broadcast_fast_preview
    current = sample()
    assert current.geometry.height > original.geometry.height
    assert current.frame_id != original.frame_id
    assert sent.mpr_revision == current.metadata["fusionInfo"]["revision"] > start
    assert not sent.broadcast_fast_preview
    assert ct.view_id in sent.broadcast_view_ids


@pytest.mark.parametrize("kind", [CT, MIP])
def test_registration_end_replaces_the_write_identity_of_every_linked_bitmap(pair, kind):
    panes = _linked_panes(pair)
    before = {role: present(view) for role, view in panes.items()}
    overlay = panes[OVERLAY]
    for action in ("start", "end"):
        sent = apply(dict(viewId=overlay.view_id, opType="fusionRegistration", subOpType="translate",
                          actionType=action, x=0, y=0 if action == "start" else 8))
    # Only the frames actually delivered to connected panes can be used to draw.
    delivered = {role: present(view) if view.view_id in sent.broadcast_view_ids else before[role]
                 for role, view in panes.items()}
    refused(drawing(before[kind], op="annotation"))
    assert delivered[kind].frame_id != before[kind].frame_id
    apply(drawing(delivered[kind], subOpType="rect", points=BOX))
    assert len(present(panes[kind]).measurements) == 1


@pytest.mark.parametrize("kind", PANES)
def test_fusion_exposes_independent_original_versions_for_tags(pair, kind):
    from tests.test_fusion_drawing_frame import opened

    view, remote = opened(pair, kind)
    numeric = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    expected = {series.series_id: series.data_version for series in pair}
    assert len(expected) == 2 and all(expected.values())
    assert remote.source_data_versions == numeric.header.metadata["sourceDataVersions"] == expected
    client = TestClient(fastapi_app)
    for row, count in zip(pair, (9, 5), strict=True):
        lookup = {"seriesId": row.series_id, "expectedDataVersion": row.data_version}
        tags = client.post("/api/v1/dicom/tags", json=lookup).json()
        assert tags["total"] == count and tags["dataVersion"] == row.data_version
        for version in (remote.data_version, numeric.header.data_version):
            assert client.post("/api/v1/dicom/tags", json={
                **lookup, "expectedDataVersion": version,
            }).status_code == 409
