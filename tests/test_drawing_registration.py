"""Stored drawings must not decorate another acquisition that reuses a series ID."""
from io import BytesIO

from fastapi.testclient import TestClient
import numpy as np
from pydicom import dcmread
from pydicom.uid import generate_uid
import pytest

from app.main import fastapi_app
from tests.support.dicom_phantoms import write_ct_series
from tests.test_interleaved_unclassified import register
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_remote_drawing_frame import apply, drawing, opened, present, refused


@pytest.fixture
def series(tmp_path):
    _clear_viewer_state()
    client = TestClient(fastapi_app)
    pixels = np.arange(5, dtype=np.int16)[:, None, None] * 100 + np.zeros((5, 48, 48), np.int16)
    paths = write_ct_series(tmp_path, pixels, spacing_zyx_mm=(2, 1, 1)).paths
    sid = register(client, tmp_path)["seriesId"]
    yield client, sid, paths
    _clear_viewer_state()


def save_drawings(sid, kind, scope="image"):
    view, frame = opened(sid, kind)
    points = [dict(x=x, y=y) for x, y in ((.35, .4), (.6, .4), (.6, .7), (.35, .7))]
    apply(drawing(frame, name="roi", scope=scope, subOpType="freeform", points=points))
    apply(drawing(frame, op="annotation", name="arrow", scope=scope))
    result = present(view)
    assert len(result.measurements) == len(result.annotations) == 1
    return view, result


def export(client, meta, records, fmt):
    body = {"viewId": meta.view_id, "expectedFrameId": meta.frame_id, "exportFormat": fmt,
            "overlays": {key: [r.model_dump(by_alias=True, exclude_none=True) for r in entries]
                         for key, entries in records.items()}}
    return client.post("/api/v1/view/export", json=body)


@pytest.mark.parametrize("kind", ["Stack", "AX"])
@pytest.mark.parametrize("change", ["pixels", "sop"])
@pytest.mark.parametrize("scope", ["image", "series"])
def test_changed_source_hides_prior_marks_but_restoring_identical_files_recovers_them(series, kind, change, scope):
    client, sid, paths = series
    view, saved = save_drawings(sid, kind, scope)
    source = paths[saved.slice_info.current]
    original = source.read_bytes()
    ds = dcmread(source)
    if change == "pixels":
        ds.PixelData = np.full((48, 48), 721, dtype="<i2").tobytes()
    else:
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.save_as(source, enforce_file_format=True)
    assert register(client, source.parent)["seriesId"] == sid
    updated = present(view)
    assert updated.frame_id != saved.frame_id
    assert not updated.measurements and not updated.annotations
    for op, name in (("measurement", "roi"), ("annotation", "arrow")):
        refused(drawing(updated, op=op, name=name, action="delete"))
    assert len(view.measurements) == len(view.annotations) == 1

    source.write_bytes(original)
    source.rename(source.with_name("renamed.dcm"))
    assert register(client, source.parent)["seriesId"] == sid
    restored = present(view)
    assert restored.measurements == saved.measurements
    assert restored.annotations == saved.annotations


@pytest.mark.parametrize("kind,fmt", [
    ("Stack", "png"), ("Stack", "dicom"), ("Stack", "dicom-sr"), ("Stack", "dicom-gsps"),
    ("AX", "png"), ("AX", "dicom"), ("AX", "dicom-sr"),
])
@pytest.mark.parametrize("scope", ["image", "series"])
def test_live_export_rejects_earlier_server_drawings_even_with_current_frame(series, kind, fmt, scope):
    client, sid, paths = series
    view, saved = save_drawings(sid, kind, scope)
    records = {"measurements": saved.measurements}
    if fmt == "dicom-gsps":
        records = {"annotations": saved.annotations}
    ok = export(client, saved, records, fmt)
    assert ok.status_code == 200, ok.text[:200]
    if fmt.startswith("dicom"):
        assert dcmread(BytesIO(ok.content)).SOPInstanceUID
    source = paths[saved.slice_info.current]
    ds = dcmread(source)
    ds.PixelData = np.full((48, 48), 721, dtype="<i2").tobytes()
    ds.save_as(source, enforce_file_format=True)
    assert register(client, source.parent)["seriesId"] == sid
    updated = present(view)
    assert export(client, updated, records, fmt).status_code == 409
    if fmt in {"png", "dicom"}:
        assert export(client, updated, {"annotations": saved.annotations}, fmt).status_code == 409
        assert export(client, updated, {}, fmt).status_code == 200


def test_stack_marks_follow_the_unchanged_original_without_relabelling_another_layer(series):
    client, sid, paths = series
    source = paths[0]
    initial = source.read_bytes()
    source.unlink()
    register(client, source.parent)
    view, saved = save_drawings(sid, "Stack")
    previous_index = saved.slice_info.current
    original_sop = dcmread(paths[previous_index + 1]).SOPInstanceUID
    source.write_bytes(initial)
    register(client, source.parent)
    view.current_index = previous_index
    unchanged_index = present(view)
    assert not unchanged_index.measurements and not unchanged_index.annotations
    view.current_index = previous_index + 1
    target = present(view)
    assert target.measurements[0].slice_index == target.annotations[0].slice_index == view.current_index
    response = export(client, target, {"measurements": target.measurements}, "dicom-sr")
    assert response.status_code == 200
    doc = dcmread(BytesIO(response.content))
    assert {e.value for e in doc.iterall() if e.keyword == "ReferencedSOPInstanceUID"} == {original_sop}
    apply(drawing(target, name="roi", action="delete"))
    apply(drawing(target, op="annotation", name="arrow", action="delete"))
    assert not view.measurements and not view.annotations


@pytest.mark.parametrize("op,name", [("measurement", "roi"), ("annotation", "arrow")])
@pytest.mark.parametrize("action", ["end", "delete"])
def test_legacy_edit_cannot_replace_a_hidden_record_but_new_drawings_still_work(series, op, name, action):
    client, sid, paths = series
    view, meta = save_drawings(sid, "Stack")
    source = paths[meta.slice_info.current]
    ds = dcmread(source)
    ds.PixelData = np.full((48, 48), 777, dtype="<i2").tobytes()
    ds.save_as(source, enforce_file_format=True)
    register(client, source.parent)
    stale = drawing(meta, op=op, name=name, action=action)
    stale.pop("expectedFrameId")
    refused(stale)
    apply({**stale, op + "Id": "current", "actionType": "end"})
    fresh = present(view)
    assert len(fresh.measurements) + len(fresh.annotations) == 1
    assert len(view.measurements) + len(view.annotations) == 3


def test_unstored_coordinates_still_export_while_other_records_are_hidden(series):
    client, sid, paths = series
    view, meta = save_drawings(sid, "Stack")
    source = paths[meta.slice_info.current]
    ds = dcmread(source)
    ds.PixelData = np.full((48, 48), 777, dtype="<i2").tobytes()
    ds.save_as(source, enforce_file_format=True)
    register(client, source.parent)
    now = present(view)
    arrow = meta.annotations[0].model_copy(update={"annotation_id": "external"})
    assert export(client, now, {"annotations": [arrow]}, "dicom-gsps").status_code == 200
    for record in (meta.measurements[0], meta.annotations[0]):
        wire = record.model_dump_json(by_alias=True)
        assert "instanceDigest" not in wire and "sourceVersion" not in wire
        assert view.measurements[0].slice_context.instance_digest.hex() not in wire
