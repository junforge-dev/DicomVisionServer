"""Local identity must survive a move without transferring results to a different owner."""
from dataclasses import replace

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread

from app.models.segmentation import SegmentationValidationError
from app.schemas.ramp import RampReferenceRequest
from app.schemas.view import ViewQaWaterAnalyzeRequest
from app.services.qa_source import qa_source_fingerprint
from app.services.segmentation.mask_archive import decode_mask_archive, encode_mask_archive
from app.services.segmentation.source import capture_source
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mask_archive import build, mask, parts
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_patient_authority import _load, _view


@pytest.fixture(autouse=True)
def clear_registry():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def rewrite(paths, *, patient="SAME-724", issuer="SITE-LEFT", name="Demo^Alpha"):
    for path in paths:
        ds = dcmread(path)
        ds.PatientID, ds.IssuerOfPatientID, ds.PatientName = patient, issuer, name
        ds.save_as(path, enforce_file_format=True)


OWNERS = [
    pytest.param({}, {"issuer": "SITE-RIGHT"}, id="issuer"),
    pytest.param({}, {"patient": "OTHER-891"}, id="patient-id"),
    pytest.param({"patient": ""}, {"patient": "", "name": "Demo^Beta"}, id="name-without-id"),
]


def moved_series(tmp_path, original, replacement):
    paths = write_ct_series(tmp_path / "first", np.ones((3, 5, 6))).paths
    rewrite(paths, **original)
    copies = []
    for folder, changes in (("moved", original), ("other", replacement)):
        moved = tmp_path / folder
        moved.mkdir()
        for path in paths:
            (moved / path.name).write_bytes(path.read_bytes())
        files = sorted(moved.iterdir())
        rewrite(files, **changes)
        copies.append(files)
    return (paths, *copies)


@pytest.mark.parametrize("original,replacement", OWNERS)
def test_mask_import_checks_ordinary_identity_even_when_all_other_data_match(tmp_path, original, replacement):
    sources = []
    for paths in moved_series(tmp_path, original, replacement):
        _clear_viewer_state()
        series = series_registry.get(_load(paths[0].parent).series_id)
        sources.append(capture_source(series, phase_id=None))
    source, moved, other = sources
    assert source.frames == moved.frames == other.frames
    assert source.fingerprint == moved.fingerprint == other.fingerprint
    np.testing.assert_array_equal(source.hu_zyx, other.hu_zyx)
    np.testing.assert_array_equal(source.ijk_to_lps, other.ijk_to_lps)
    original_mask = mask(source)
    data = encode_mask_archive(source, (original_mask,), None, original_mask.id)
    assert all(secret not in data for secret in (b"SAME-724", b"SITE-LEFT", b"Demo^Alpha"))
    restored, selected = decode_mask_archive(data, moved, None)
    assert len(restored) == 1 and selected == restored[0].id
    np.testing.assert_array_equal(restored[0].voxels_zyx, original_mask.voxels_zyx)
    with pytest.raises(SegmentationValidationError) as exc:
        decode_mask_archive(data, other, None)
    assert exc.value.code == "mask-archive-source-mismatch"


def test_new_masks_fail_closed_without_matching_owner_and_legacy_import_upgrades(tmp_path):
    paths = write_ct_series(tmp_path, np.ones((3, 5, 6))).paths
    rewrite(paths)
    source = capture_source(series_registry.get(_load(tmp_path).series_id), phase_id=None)
    old = replace(source, archive_fingerprint=None)
    legacy = encode_mask_archive(old, (mask(old),), None)
    assert legacy.startswith(b"DVMSK001")
    records, _ = decode_mask_archive(legacy, source, None)
    data = encode_mask_archive(source, records, None)
    magic, header, bits = parts(data)
    assert magic == b"DVMSK002" and header["version"] == 2
    assert header["binding"]["fingerprint"] == source.archive_fingerprint != source.fingerprint
    with pytest.raises(SegmentationValidationError):
        decode_mask_archive(data, old, None)
    with pytest.raises(SegmentationValidationError):
        decode_mask_archive(build(magic, dict(header, version=1), bits), source, None)
    header["binding"]["fingerprint"] = source.fingerprint
    with pytest.raises(SegmentationValidationError) as exc:
        decode_mask_archive(build(magic, header, bits), source, None)
    assert exc.value.code == "mask-archive-source-mismatch"


@pytest.mark.parametrize("domain", ["ramp-source-v1:MONOCHROME2:HU:", "air-qa-hu-v1"])
@pytest.mark.parametrize("original,replacement", OWNERS)
def test_qa_identity_is_stable_across_paths_but_not_owners(tmp_path, original, replacement, domain):
    def key(paths):
        ds = dcmread(paths[0])
        return qa_source_fingerprint(ds, ds.pixel_array, (0.5, 1.), domain=domain)
    first, moved, other = map(key, moved_series(tmp_path, original, replacement))
    assert first and other and first == moved and first != other


@pytest.mark.parametrize("field", ["patient_id", "patient_id_issuer"])
def test_unqualified_registration_must_still_match_each_plane(tmp_path, field, monkeypatch):
    paths = write_ct_series(tmp_path, np.ones((3, 5, 6))).paths
    rewrite(paths)
    series = series_registry.get(_load(tmp_path).series_id)
    # Preserve object identity so the registration check cannot mask a
    # mismatch between the registered patient and the source DICOM planes.
    monkeypatch.setattr(series, field, "NOT-REGISTERED")
    with pytest.raises(SegmentationValidationError) as exc:
        capture_source(series, phase_id=None)
    assert exc.value.code == "inconsistent-reference"


def test_ramp_source_rejects_local_issuer_change_after_open(tmp_path):
    paths = write_ct_series(tmp_path, np.ones((1, 5, 6))).paths
    rewrite(paths)
    view = _view(series_registry.get(_load(tmp_path).series_id))
    viewer_service._ramp_source(view.view_id, 0, view.workspace_id)
    rewrite(paths, issuer="SITE-RIGHT")
    with pytest.raises(HTTPException) as exc:
        viewer_service._ramp_source(view.view_id, 0, view.workspace_id)
    assert exc.value.status_code == 409


def test_legacy_ramp_digest_cannot_authorize_rendering_and_is_cached_once(tmp_path, monkeypatch):
    from app.services.viewer import interaction

    paths = write_ct_series(tmp_path, np.ones((1, 5, 6))).paths
    rewrite(paths)
    view = _view(series_registry.get(_load(tmp_path).series_id))
    _, proof, _ = viewer_service._ramp_source(view.view_id, 0, view.workspace_id)
    assert proof.fingerprint and proof.legacy_fingerprint and proof.fingerprint != proof.legacy_fingerprint
    encoded = proof.model_dump_json(by_alias=True)
    assert "legacyFingerprint" in encoded
    assert all(s not in encoded for s in ("SAME-724", "SITE-LEFT", "Demo^Alpha"))
    monkeypatch.setattr(interaction, "qa_source_proofs", lambda *a, **kw: pytest.fail("reread pixels"))
    assert viewer_service._ramp_source(view.view_id, 0, view.workspace_id)[1] == proof
    request = RampReferenceRequest(viewId=view.view_id, sourceSlice=proof.source_slice,
                                   fingerprint=proof.legacy_fingerprint)
    with pytest.raises(HTTPException) as exc:
        viewer_service.render_qa_ramp_reference(request, view.workspace_id)
    assert exc.value.status_code == 409


def test_air_layout_requires_the_registered_local_issuer_before_sampling(tmp_path, monkeypatch):
    paths = write_ct_series(tmp_path, np.ones((1, 5, 6))).paths
    rewrite(paths)
    series = series_registry.get(_load(tmp_path).series_id)
    view = _view(series)
    payload = ViewQaWaterAnalyzeRequest(viewId=view.view_id, viewportKey="single", metrics=["air"])
    sampled = []
    monkeypatch.setattr(viewer_service._water_phantom_qa_service, "analyze",
                        lambda *args, source_dataset: sampled.append(source_dataset.IssuerOfPatientID))
    viewer_service.analyze_qa_water(payload, view.workspace_id)
    series.patient_id_issuer = "NOT-REGISTERED"
    with pytest.raises(HTTPException) as exc:
        viewer_service.analyze_qa_water(payload, view.workspace_id)
    assert exc.value.status_code == 409 and sampled == ["SITE-LEFT"]


@pytest.mark.parametrize("field", ["PatientID", "IssuerOfPatientID", "PatientName"])
def test_qa_ambiguous_identifiers_do_not_generate_restorable_keys(tmp_path, field):
    ds = dcmread(write_ct_series(tmp_path, np.ones((1, 5, 6))).paths[0])
    if field == "PatientName":
        del ds.PatientID
    setattr(ds, field, ["first", "second"])
    assert qa_source_fingerprint(ds, ds.pixel_array, (0.5, 1.), domain="air-qa-hu-v1") is None


def test_qa_keeps_same_id_with_corrected_name_and_trims_padding(tmp_path):
    ds = dcmread(write_ct_series(tmp_path, np.ones((1, 5, 6))).paths[0])
    ds.PatientID, ds.IssuerOfPatientID = "P-71", "SITE-LEFT"
    before = qa_source_fingerprint(ds, ds.pixel_array, (0.5, 1.), domain="air-qa-hu-v1")
    ds.PatientName, ds.PatientID, ds.IssuerOfPatientID = "Demo^Updated", "P-71 ", "SITE-LEFT "
    assert before and before == qa_source_fingerprint(ds, ds.pixel_array, (0.5, 1.), domain="air-qa-hu-v1")
