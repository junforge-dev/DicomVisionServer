"""Fusion registration imports verify available source evidence before changing a view."""

import json
from copy import deepcopy
from shutil import copytree

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread

from app.schemas.view import FusionRegistrationArtifactExportRequest, ViewCreateRequest, ViewOperationRequest
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import CT_PATIENT_ID, write_ct_series, write_pet_bqml_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_patient_authority import A, B, _load, _qualify


@pytest.fixture(autouse=True)
def clean():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def _open_pair(root):
    ct, pet = sorted(_load(root).series_list, key=lambda s: s.modality)
    request = ViewCreateRequest(seriesId=ct.series_id, secondarySeriesId=pet.series_id, viewType="FusionOverlayAxial")
    view = view_registry.get(view_registry.create(request).view_id)
    view.view_group.fusion_pet_unit = "source"
    view.view_group.fusion_pet_window.window_width = 100
    view.view_group.fusion_pet_window.window_center = 50
    return view


def _export(root, *, authority=A):
    pixels = np.ones((3, 5, 5))
    write_ct_series(root / "ct", pixels)
    write_pet_bqml_series(root / "pet", pixels, patient_id=CT_PATIENT_ID)
    frame = dcmread(next((root / "ct").glob("*.dcm"))).FrameOfReferenceUID
    for path in (root / "pet").glob("*.dcm"):
        pet = dcmread(path)
        pet.FrameOfReferenceUID = frame
        pet.save_as(path, enforce_file_format=True)
    if authority:
        for path in root.glob("*/*.dcm"):
            _qualify(path, authority)
    view = _open_pair(root)
    view.view_group.fusion_registration.translate_row_mm = 8
    artifact = viewer_service.export_fusion_registration_artifact(
        FusionRegistrationArtifactExportRequest(viewId=view.view_id, mode="br"))
    view.view_group.fusion_registration.translate_row_mm = 0
    return view, json.loads(artifact.file_bytes)


def _load_registration(view, payload):
    return viewer_service._handle_fusion_registration(view, ViewOperationRequest(
        viewId=view.view_id, opType="fusionRegistration", subOpType="load", fusionRegistrationFile=payload))


def _reject_unchanged(view, payload):
    before = deepcopy(view.view_group)
    with pytest.raises(HTTPException) as error:
        _load_registration(view, payload)
    assert error.value.status_code in (400, 409)
    assert A not in error.value.detail and B not in error.value.detail
    assert view.view_group == before


@pytest.mark.parametrize("change", ["move", "ct", "pet", "patient", "authority"])
def test_registration_tracks_both_original_sources_across_reopen(tmp_path, change):
    root = tmp_path / "first"
    _, payload = _export(root)
    serialized = json.dumps(payload)
    assert payload["version"] == 2 and A not in serialized and CT_PATIENT_ID not in serialized
    assert str(root) not in serialized
    assert all(len(payload[role]["sourceFingerprint"]) == 64 for role in ("ct", "pet"))
    _clear_viewer_state()
    moved = root.rename(tmp_path / "moved")
    if change in ("ct", "pet"):
        path = sorted((moved / change).glob("*.dcm"))[-1]
        ds = dcmread(path)
        ds.PixelData = (ds.pixel_array + 1).tobytes()
        ds.save_as(path, enforce_file_format=True)
    if change in ("patient", "authority"):
        for path in moved.glob("*/*.dcm"):
            if change == "authority":
                _qualify(path, B)
            else:
                ds = dcmread(path)
                ds.PatientID = "Other"
                ds.save_as(path, enforce_file_format=True)
    view = _open_pair(moved)
    assert view.series_id != payload["ct"]["seriesId"]
    if change == "move":
        assert _load_registration(view, payload)
        assert view.view_group.fusion_registration.translate_row_mm == 8
    else:
        _reject_unchanged(view, payload)


@pytest.mark.parametrize("damage", [
    "no-version", "no-version-partial", "old-version", "new-version", "ct", "pet", "both", "uid", "changed-file",
])
def test_registration_rejects_corrupt_or_incomplete_evidence(tmp_path, damage):
    view, payload = _export(tmp_path)
    if damage in ("no-version", "no-version-partial"):
        del payload["version"]
        if damage == "no-version-partial":
            del payload["ct"]["sourceFingerprint"]
    elif damage in ("old-version", "new-version"):
        payload["version"] = 1 if damage == "old-version" else 99
    elif damage == "uid":
        payload["ct"]["seriesInstanceUid"] = "9.8.7"
    elif damage == "changed-file":
        _qualify(next((tmp_path / "pet").glob("*.dcm")), B)
    else:
        for role in (("ct", "pet") if damage == "both" else (damage,)):
            del payload[role]["sourceFingerprint"]
    _reject_unchanged(view, payload)


@pytest.mark.parametrize("case", [
    "known", "moved", "identical", "missing-version", "different-uid", "qualified", "ambiguous", "stale",
])
def test_legacy_registration_accepts_only_consistent_available_evidence(tmp_path, case):
    root = tmp_path / "first"
    view, payload = _export(root, authority=A if case in ("known", "qualified") else None)
    payload["version"] = 1
    if case == "missing-version":
        del payload["version"]
    for role in ("ct", "pet"):
        del payload[role]["sourceFingerprint"]
        if case not in ("known", "different-uid"):
            payload[role]["seriesId"] = "old-" + role
    if case == "different-uid":
        payload["pet"]["seriesInstanceUid"] = "9.8.7"
    if case == "stale":
        _qualify(next((root / "ct").glob("*.dcm")), B)
    if case in ("ambiguous", "identical"):
        other = copytree(root, tmp_path / "duplicate")
        if case == "ambiguous":
            for path in other.glob("*/*.dcm"):
                _qualify(path, B)
        _load(tmp_path)
    if case in ("known", "moved", "identical", "missing-version"):
        assert _load_registration(view, payload)
        assert view.view_group.fusion_registration.translate_row_mm == 8
    else:
        _reject_unchanged(view, payload)


@pytest.mark.parametrize("field", ["translateColMm", "rotationDegrees", "window", "reversed", "overflow"])
def test_invalid_registration_input_preserves_both_transform_and_interaction(tmp_path, field, monkeypatch):
    view, payload = _export(tmp_path)
    if field == "window":
        payload["pet"]["window"] = {"min": 0, "max": "bad"}
    elif field == "reversed":
        payload["pet"]["window"] = {"min": 10, "max": 1}
    elif field == "overflow":
        payload["pet"]["window"] = {"min": -1e308, "max": 1e308}
    else:
        payload["registration"][field] = "bad"
    group_id = view.view_group.group_id
    active = object()
    monkeypatch.setitem(viewer_service._fusion_patient_drags, group_id, active)
    monkeypatch.setitem(viewer_service._fusion_registration_preview_drags, group_id, active)
    _reject_unchanged(view, payload)
    assert viewer_service._fusion_patient_drags[group_id] is active
    assert viewer_service._fusion_registration_preview_drags[group_id] is active
