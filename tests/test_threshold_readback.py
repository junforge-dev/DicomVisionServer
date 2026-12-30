"""A read-modify-write cycle must use the value edited in the active mode."""
import numpy as np
import pytest

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewOperationRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture
def source(tmp_path, request):
    _clear_viewer_state()
    # The entire 3D box fits inside the requested bounds, so expected
    # thresholds and counts can be computed directly on the stored array.
    volume = np.arange(7 * 9 * 11, dtype=np.int16).reshape(7, 9, 11)
    if request.param == "PT":
        volume = volume * 10 + 100
        write_pet_bqml_series(tmp_path, volume.astype(np.float32))
    else:
        volume -= 200
        write_ct_series(tmp_path, volume, spacing_zyx_mm=(2., 1., 1.))
    series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0]
    view = create_view(series.series_id, "AX")
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    metadata = frame.header.metadata
    plane = metadata["mprPlane"]
    box = {**{k: plane[k] for k in ("centerWorld", "rowWorld", "colWorld", "normalWorld")},
           "widthMm": 40, "heightMm": 40, "depthMm": 40, "sourceViewport": "mpr-ax"}

    def apply(region, number=1):
        viewer_service.handle_view_operation(ViewOperationRequest(
            viewId=view.view_id, opType="mprSegmentation", actionType="end",
            coordinateSpace="patient-lps", expectedMprSamplingRevision=metadata["mprSamplingRevision"],
            mprSegmentationConfig={"enabled": True, "clientRevision": number, "thresholdRegions": [
                {"id": "r1", "enabled": True, "box": box, "componentMode": "all", **region}
            ]}), defer_render=True)
        now = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
        return now.header.metadata["mprSegmentationConfig"]["thresholdRegions"][0]

    yield volume, apply
    _clear_viewer_state()


@pytest.mark.parametrize("source", ["CT"], indirect=True)
@pytest.mark.parametrize("second", [0., 24.5, 63., 100.])
def test_ct_percentile_after_previous_response(source, second):
    volume, apply = source
    first = apply({"thresholdMode": "percentile", "thresholdPercentile": 80})
    assert first["stats"]["effectiveThresholdValue"] == pytest.approx(np.percentile(volume, 80))
    edited = apply({**first, "thresholdPercentile": second}, 2)
    assert edited["thresholdPercentile"] == second
    expected = np.percentile(volume, second)
    assert edited["stats"]["effectiveThresholdValue"] == pytest.approx(expected)
    assert edited["stats"]["sampleCount"] == int((volume > expected).sum())


@pytest.mark.parametrize("source", ["CT"], indirect=True)
@pytest.mark.parametrize("mode,key", [("hu", "thresholdHu"), ("absolute", "thresholdValue")])
def test_ct_absolute_after_previous_response(source, mode, key):
    volume, apply = source
    first = apply({"thresholdHu": 60, "thresholdMode": mode})
    edited = apply({**first, "thresholdMode": mode, key: -41}, 2)
    assert edited["thresholdValue"] == edited["thresholdHu"] == -41
    assert edited["stats"]["sampleCount"] == int((volume > -41).sum())


@pytest.mark.parametrize("source", ["PT"], indirect=True)
def test_pet_percent_of_maximum_does_not_turn_into_a_percentile(source):
    volume, apply = source
    first = apply({"thresholdMode": "percentMax", "thresholdPercentMax": 40})
    edited = apply({**first, "thresholdPercentMax": 67}, 2)
    assert edited["thresholdMode"] == "percentMax" and edited["thresholdPercentMax"] == 67
    assert edited["stats"]["effectiveThresholdValue"] == pytest.approx(
        first["stats"]["effectiveThresholdValue"] * 67 / 40)
    assert edited["stats"]["sampleCount"] == int((volume > np.max(volume) * .67).sum())


@pytest.mark.parametrize("source", ["CT"], indirect=True)
@pytest.mark.parametrize("mode,field,expected", [
    ("hu", "thresholdValue", 74.),
    ("absolute", "thresholdHu", 74.),
    ("percentile", "thresholdPercentMax", 74.),
])
def test_missing_alias_does_not_replace_the_only_explicit_value(source, mode, field, expected):
    volume, apply = source
    edited = apply({"thresholdMode": mode, field: expected})
    value = np.percentile(volume, expected) if mode == "percentile" else expected
    assert edited["stats"]["effectiveThresholdValue"] == pytest.approx(value)
    assert edited["stats"]["sampleCount"] == int((volume > value).sum())
