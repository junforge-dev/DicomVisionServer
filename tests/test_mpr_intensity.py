"""The intensity attached to an MPR edit belongs to its source volume."""
import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pydicom
import pytest
from fastapi import HTTPException

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewCreateRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.view_registry import view_registry
from app.sockets import handlers
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import apply, present, service


@pytest.fixture(autouse=True)
def clean():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def register(path, modality):
    image = np.arange(7 * 9 * 11, dtype=np.int16).reshape(7, 9, 11) * 10 + 100
    if modality in {"PT", "no-weight"}:
        write_pet_bqml_series(path, image.astype(np.float32))
    else:
        write_ct_series(path, image, spacing_zyx_mm=(2, 2, 2))
    if modality not in {"PT", "CT"}:
        for p in path.glob("*.dcm"):
            ds = pydicom.dcmread(p)
            if modality == "no-weight":
                del ds.PatientWeight
            elif modality == "non-HU":
                ds.RescaleType = "BQML"
            else:
                ds.Modality = modality
                ds.RescaleType = "US"
            ds.save_as(p)
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(path))).series_list[0]
    return series, image


def frame(view):
    return request_slice(service, SliceRequest(viewId=view.view_id), view.workspace_id).header.metadata


def command(view, region=None, context=None, action="end"):
    cfg = {"enabled": True}
    if context is not None:
        cfg["intensityContext"] = context
    meta = frame(view)
    if region is not None:
        plane = meta["mprPlane"]
        box = {key: plane[key] for key in ("centerWorld", "rowWorld", "colWorld", "normalWorld")}
        box.update(widthMm=40, heightMm=40, depthMm=40, sourceViewport="mpr-ax")
        cfg["thresholdRegions"] = [dict(id="r", componentMode="all", box=box, **region)]
    return dict(viewId=view.view_id, opType="mprSegmentation", actionType=action,
                coordinateSpace="patient-lps", expectedMprSamplingRevision=meta["mprSamplingRevision"],
                mprSegmentationConfig=cfg)


@pytest.mark.parametrize("source,modality,unit", [
    ("PT", "PT", "SUVbw"), ("no-weight", "PT", "kBqml"), ("CT", "CT", "HU"),
])
@pytest.mark.parametrize("first", ["bitmap", "numeric", "metadata"])
def test_first_empty_frame_enable_and_reset_use_registered_source(tmp_path, source, modality, unit, first):
    series, _ = register(tmp_path, source)
    view = create_view(series.series_id, "AX")

    def check(stage):
        if stage == "bitmap":
            ctx = present(view).mpr_segmentation_config.intensity_context.model_dump(by_alias=True)
        else:
            data = frame(view) if stage == "numeric" else service.build_mpr_state_update_payload(view.view_id)
            ctx = data["mprSegmentationConfig"]["intensityContext"]
        assert (ctx["modality"], ctx["unit"], ctx["valueType"]) == (modality, unit, unit)

    check(first)
    apply(command(view, context={"modality": "CT", "unit": "HU"}))
    for kind in ("metadata", "bitmap", "numeric"):
        check(kind)
    apply(dict(viewId=view.view_id, opType="reset"))
    check("numeric")


@pytest.mark.parametrize("source,context,region", [
    ("PT", None, {"thresholdMode": "hu", "thresholdValue": 300, "thresholdHu": 300}),
    ("no-weight", None, {"thresholdMode": "hu", "thresholdHu": 300}),
    ("PT", None, {"thresholdHu": 300}),
    ("PT", {"unit": "HU"}, {"thresholdMode": "absolute", "thresholdValue": 1}),
    ("no-weight", {"modality": "PT", "valueType": "SUVbw"}, {"thresholdValue": 1}),
    ("CT", {"modality": "PET", "unit": "SUVbw"}, {"thresholdMode": "absolute", "thresholdValue": 1}),
    ("CT", {"unit": "SUVbw"}, {"thresholdMode": "percentMax", "thresholdPercentMax": 40}),
    ("CBCT", None, {"thresholdMode": "hu", "thresholdHu": 300}),
])
@pytest.mark.parametrize("action", ["move", "end"])
def test_wrong_threshold_rejected_without_overwriting_state(tmp_path, source, context, region, action):
    series, _ = register(tmp_path, source)
    view = create_view(series.series_id, "AX")
    data = command(view, region, context, action)
    old = view.mpr_segmentation
    with pytest.raises(HTTPException) as exc:
        apply(data)
    assert exc.value.status_code == 422
    assert exc.value.detail["code"] == "segmentation-intensity-mismatch"
    assert view.mpr_segmentation is old
    if source == "CBCT":
        assert old.intensity_context.modality == "CBCT" and old.intensity_context.unit != "HU"


def test_non_hu_ct_not_offered_a_threshold_volume(tmp_path):
    series, _ = register(tmp_path, "non-HU")
    with pytest.raises(HTTPException) as exc:
        frame(create_view(series.series_id, "AX"))
    assert exc.value.status_code == 422


@pytest.mark.parametrize("context", [None, {"modality": "CT", "unit": "HU", "valueType": "HU"}])
def test_legacy_ct_maximum_percentage_retains_its_distinct_semantics(tmp_path, context):
    series, volume = register(tmp_path, "CT")
    view = create_view(series.series_id, "AX")
    apply(command(view, {"thresholdMode": "percentMax", "thresholdPercentMax": 40,
                         "thresholdPercentile": 80}, context))
    region = frame(view)["mprSegmentationConfig"]["thresholdRegions"][0]
    expected = np.max(volume) * .4
    assert region["thresholdMode"] == "percentMax"
    assert region["thresholdPercentile"] == region["thresholdPercentMax"] == 40
    assert region["stats"]["effectiveThresholdValue"] == pytest.approx(expected)
    assert region["stats"]["sampleCount"] == np.count_nonzero(volume > expected)


@pytest.mark.parametrize("source", ["PT", "no-weight"])
def test_pet_percent_and_absolute_kept_in_source_domain(tmp_path, source):
    series, volume = register(tmp_path, source)
    view = create_view(series.series_id, "AX")
    apply(command(view, {"thresholdMode": "percentMax", "thresholdPercentMax": 40}))
    stats = frame(view)["mprSegmentationConfig"]["thresholdRegions"][0]["stats"]
    assert stats["sampleCount"] == np.count_nonzero(volume > volume.max() * .4)
    apply(dict(viewId=view.view_id, opType="petConfig", petUnit="kBqml"))
    apply(command(view, {"thresholdMode": "absolute", "thresholdValue": 2.005, "thresholdHu": 0},
                  {"modality": "PET", "unit": "kBqml"}))
    cfg = frame(view)["mprSegmentationConfig"]
    assert cfg["intensityContext"]["unit"] == "kBqml"
    assert cfg["thresholdRegions"][0]["stats"]["sampleCount"] == np.count_nonzero(volume > 2005)


def test_pet_empty_unit_change_and_old_client_end_ack(tmp_path, monkeypatch):
    series, _ = register(tmp_path, "PT")
    view = create_view(series.series_id, "AX")
    frame(view)
    apply(dict(viewId=view.view_id, opType="petConfig", petUnit="kBqml"))
    assert frame(view)["mprSegmentationConfig"]["intensityContext"]["unit"] == "kBqml"
    data = command(view, {"thresholdMode": "absolute", "thresholdValue": 5}, {"unit": "SUVbw"})
    monkeypatch.setattr(handlers.view_socket_hub, "get_sid_workspace", lambda _: view.workspace_id)
    server = AsyncMock()
    reply = asyncio.run(handlers._handle_operation(server, "sid", data))
    assert not reply["ok"] and reply["code"] == "segmentation-intensity-mismatch"
    server.emit.assert_not_called()
    assert view.mpr_segmentation.threshold_regions == []


@pytest.mark.parametrize("kind", ["PT", "no-weight", "CBCT"])
def test_threshold_arriving_before_initial_render_cannot_assume_ct(tmp_path, kind):
    series, _ = register(tmp_path, kind)
    source = create_view(series.series_id, "AX")
    data = command(source, {"thresholdMode": "hu", "thresholdHu": 300})
    other = view_registry.create(ViewCreateRequest(seriesId=series.series_id, viewType="AX", viewGroupKey="cold"))
    data["viewId"] = other.view_id
    data.pop("coordinateSpace")
    with pytest.raises(HTTPException) as exc:
        apply(data)
    assert exc.value.status_code == 422
    assert not view_registry.get(other.view_id).mpr_segmentation.threshold_regions
