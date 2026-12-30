"""A reconstructed view is not a single source image for SCOORD or GSPS."""
import io

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydicom import dcmread
from pydicom.uid import Comprehensive3DSRStorage, SecondaryCaptureImageStorage

from app.main import fastapi_app
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service as service
from tests.test_fusion_drawing_frame import CT, PET, OVERLAY, MIP, PANES, opened, pair
from tests.test_live_export_identity import PATH, request
from tests.test_numeric_dicom_export import export, snapshot_for


@pytest.mark.parametrize("kind", PANES)
def test_remote_fusion_report_cannot_claim_a_single_ct_sop(pair, kind):
    view, frame = opened(pair, kind)
    body = request(view, "dicom-sr", frame.frame_id)
    client = TestClient(fastapi_app)
    for expected in (True, False):
        if not expected:
            body.pop("expectedFrameId")
        response = client.post(PATH, json=body)
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "fusion-sr-requires-derived-reference"
    response = client.post(PATH, json=request(view, "dicom", frame.frame_id))
    assert response.status_code == 200
    ds = dcmread(io.BytesIO(response.content))
    assert ds.SOPClassUID == SecondaryCaptureImageStorage
    assert ds.Modality == "OT" and ds.BurnedInAnnotation == "YES"
    assert ds.ImageType[:2] == ["DERIVED", "SECONDARY"]
    assert not set(ds.dir()).intersection({"FrameOfReferenceUID", "PixelSpacing", "ImageOrientationPatient"})
    assert not any(e.keyword == "ReferencedSOPInstanceUID" for e in ds.iterall())
    assert tuple(ds.pixel_array.shape[:2]) == (256, 256)


@pytest.mark.parametrize("kind", [OVERLAY, MIP])
def test_numeric_composite_and_projection_cannot_claim_a_single_source(pair, kind):
    view, _ = opened(pair, kind)
    frame, snapshot = snapshot_for(view)
    snapshot.measurements[0].layer = "pet"
    with pytest.raises(HTTPException) as exc:
        export(view, snapshot, "dicom-sr")
    assert exc.value.status_code == 422
    assert exc.value.detail["code"] == "fusion-sr-requires-derived-reference"
    assert not frame.header.metadata.get("supportsSourceGeometryExport")


@pytest.mark.parametrize("kind", [CT, PET])
def test_numeric_single_layer_report_uses_matching_source_and_physical_points(pair, kind):
    view, _ = opened(pair, kind)
    frame, snapshot = snapshot_for(view)
    snapshot.measurements[0].layer = frame.header.layers[0].key
    ds = export(view, snapshot, "dicom-sr")
    origin = series_registry.get(pair[int(kind == PET)].series_id)
    assert ds.SOPClassUID == Comprehensive3DSRStorage
    refs = {e.value for e in ds.iterall() if e.keyword == "ReferencedSOPInstanceUID"}
    assert refs and refs == {i.sop_instance_uid for i in origin.instances}
    assert ds.StudyInstanceUID == origin.study_instance_uid
    assert {e.value for e in ds.iterall() if e.keyword == "ReferencedFrameOfReferenceUID"} == {
        i.frame_of_reference_uid for i in origin.instances}
    graphic = next(e.value for e in ds.iterall() if e.keyword == "GraphicData")
    np.testing.assert_allclose(graphic, [1, 1, 8, 3, 4, 8])
    assert frame.header.metadata["supportsSourceGeometryExport"] is True
    with pytest.raises(HTTPException):
        export(view, snapshot, "dicom-gsps")


@pytest.mark.parametrize("kind", [CT, PET])
def test_numeric_fusion_single_layer_refuses_inconsistent_frame_ids(pair, kind):
    series = series_registry.get(pair[int(kind == PET)].series_id)
    view, _ = opened(pair, kind)
    series.instances[-1].frame_of_reference_uid = None
    frame, snapshot = snapshot_for(view)
    snapshot.measurements[0].layer = frame.header.layers[0].key
    with pytest.raises(HTTPException) as exc:
        export(view, snapshot, "dicom-sr")
    assert exc.value.status_code == 422
    assert not frame.header.metadata.get("supportsSourceGeometryExport")
