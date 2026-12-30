"""Verify the actual patient ID namespace in derived files, on both transports."""
import base64
import io

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from pydicom import dcmread

from app.main import fastapi_app
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_live_export_identity import PATH, request
from tests.test_numeric_dicom_export import export, snapshot_for
from tests.test_patient_authority import A, B, _load, _qualify, clean
from tests.test_remote_drawing_frame import opened

NAMESPACE = ("TypeOfPatientID", "IssuerOfPatientID", "IssuerOfPatientIDQualifiersSequence")


def registered(tmp_path, state):
    path = write_ct_series(tmp_path, np.ones((1, 32, 32))).paths[0]
    source = _qualify(path, A)
    source.TypeOfPatientID = "TEXT"
    if state == "identity-removed":
        source.PatientID = "ANON"
        source.PatientIdentityRemoved = "YES"
    elif state == "no-id":
        source.PatientID = ""
    source.save_as(path, enforce_file_format=True)
    view, meta = opened(_load(tmp_path).series_list[0].series_id)
    return view, meta, source


def numeric_snapshot(view, kind):
    _, snapshot = snapshot_for(view, index=0)
    if kind == "dicom":
        png = io.BytesIO()
        Image.new("RGB", (snapshot.width, snapshot.height)).save(png, "PNG")
        snapshot.image_png = base64.b64encode(png.getvalue()).decode()
    return snapshot


@pytest.mark.parametrize("state", ["qualified", "no-id", "identity-removed"])
@pytest.mark.parametrize("kind", ["dicom", "dicom-sr", "dicom-gsps"])
@pytest.mark.parametrize("numeric", [False, True])
def test_only_real_qualified_ids_keep_their_actual_namespace(tmp_path, kind, state, numeric):
    view, meta, source = registered(tmp_path, state)
    if numeric:
        doc = export(view, numeric_snapshot(view, kind), kind)
    else:
        result = TestClient(fastapi_app).post(PATH, json=request(view, kind, meta.frame_id))
        assert result.status_code == 200, result.content[:200]
        doc = dcmread(io.BytesIO(result.content))
    assert (doc.get("PatientID") or "") == source.PatientID
    if state == "qualified":
        for tag in NAMESPACE:
            assert doc.get(tag) == source.get(tag)
    else:
        assert not any(tag in doc for tag in NAMESPACE)
    _, cached = viewer_service._get_indexed_instance_and_cache(series_registry.get(view.series_id), 0)
    assert cached.dataset.IssuerOfPatientIDQualifiersSequence[0].UniversalEntityID == A


@pytest.mark.parametrize("kind", ["dicom", "dicom-sr", "dicom-gsps"])
@pytest.mark.parametrize("numeric", [False, True])
def test_issuer_change_without_a_patient_id_change_is_not_silently_accepted(tmp_path, kind, numeric):
    view, meta, _ = registered(tmp_path, "qualified")
    if numeric:
        snapshot = numeric_snapshot(view, kind)
    _, cached = viewer_service._get_indexed_instance_and_cache(series_registry.get(view.series_id), 0)
    cached.dataset.IssuerOfPatientIDQualifiersSequence[0].UniversalEntityID = B
    if numeric:
        with pytest.raises(HTTPException) as exc:
            export(view, snapshot, kind)
        assert exc.value.status_code == 409
    else:
        result = TestClient(fastapi_app).post(PATH, json=request(view, kind, meta.frame_id))
        assert result.status_code == 409
