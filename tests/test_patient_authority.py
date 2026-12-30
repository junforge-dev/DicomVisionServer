"""Synthetic sources with a common local patient number and distinct assigning authorities."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.uid import BasicTextSRStorage, generate_uid

from app.core.patient_identity import patient_id_scope
from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewCreateRequest, ViewOperationRequest
from app.services.dicom_cache import dicom_cache
from app.services.four_d_service import four_d_service
from app.services.qa_source import qa_source_fingerprint, qa_source_proofs
from app.services.segmentation.source import capture_source
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series
from tests.test_gsps_import import _create_gsps
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state

A, B = "1.2.840.990001", "1.2.840.990002"


@pytest.fixture(autouse=True)
def clean():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def _qualify(path, authority, kind="ISO"):
    ds = dcmread(path)
    ds.IssuerOfPatientID = "local"
    if authority is not None:
        item = Dataset()
        item.UniversalEntityID = authority
        item.UniversalEntityIDType = kind
        ds.IssuerOfPatientIDQualifiersSequence = [item]
    elif "IssuerOfPatientIDQualifiersSequence" in ds:
        del ds.IssuerOfPatientIDQualifiersSequence
    ds.save_as(path, enforce_file_format=True)
    return ds


def _load(path):
    return series_registry.load_folder(LoadFolderRequest(folderPath=str(path)))


def _view(record, pane="Stack"):
    created = view_registry.create(ViewCreateRequest(
        seriesId=record.series_id, viewType=pane, viewGroupKey=record.series_id))
    view = view_registry.get(created.view_id)
    view.width = view.height = 48
    return view


@pytest.mark.parametrize("bad", ["type", "code", "sequence", "region"])
def test_multivalued_or_wrong_vr_authorities_do_not_become_stable_keys(bad):
    source, item = Dataset(), Dataset()
    item.UniversalEntityID, item.UniversalEntityIDType = A, "ISO"
    source.IssuerOfPatientIDQualifiersSequence = [item]
    if bad == "type":
        source.TypeOfPatientID = ["TEXT", "RFID"]
    elif bad == "code":
        item.IdentifierTypeCode = ["PI", "MR"]
    elif bad == "sequence":
        source.add_new(0x00100024, "LO", "x")
    else:
        item.add_new(0x00400039, "LO", "x")
    assert patient_id_scope(source) is None


@pytest.mark.parametrize("incremental", [False, True])
def test_missing_initial_scope_is_not_a_wildcard_for_later_issuers(tmp_path, incremental):
    paths = write_ct_series(tmp_path, np.ones((4, 5, 5))).paths
    for path, authority in zip(paths, (None, A, B, A)):
        _qualify(path, authority)
    for target in (paths if incremental else (tmp_path,)):
        _load(target)
    assert {tuple(i.path for i in s.instances) for s in series_registry.list_all()} == {
        (paths[0],), (paths[1], paths[3]), (paths[2],),
    }


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("with_id", [False, True])
def test_late_conflicting_names_require_a_known_common_patient_id(tmp_path, incremental, with_id):
    paths = write_ct_series(tmp_path, np.ones((4, 5, 5))).paths
    for path, name in zip(paths, ("", "Synthetic^One", "", "Synthetic^Two")):
        ds = dcmread(path)
        if not with_id:
            ds.PatientID = ""
        ds.PatientName = name
        ds.save_as(path, enforce_file_format=True)
    if incremental:
        for path in paths[:-1]:
            _load(path)
    target = paths[-1] if incremental else tmp_path
    if with_id:
        assert _load(target).series_list[0].instance_count == 4
        return
    previous = series_registry.list_all()
    with pytest.raises(HTTPException) as error:
        _load(target)
    assert error.value.status_code == 422 and "Synthetic" not in error.value.detail
    assert series_registry.list_all() == previous


@pytest.mark.parametrize("mode", ["folder", "files", "roots"])
@pytest.mark.parametrize("second,kind", [(B, "ISO"), (A, "DNS"), (None, "ISO")])
def test_numeric_first_frame_and_scroll_stay_inside_one_authority(tmp_path, mode, second, kind):
    volume = np.full((3, 5, 5), 111, dtype=np.int16)
    volume[1, 1:4, 1:4] = 999
    a, b, c = write_ct_series(tmp_path, volume).paths
    _qualify(a, A)
    _qualify(b, second, kind)
    _qualify(c, A)
    if mode == "roots":
        other = tmp_path / "other"
        other.mkdir()
        b = b.rename(other / b.name)
        a_dir = tmp_path / "source"
        a_dir.mkdir()
        a, c = (p.rename(a_dir / p.name) for p in (a, c))
        scans = [a_dir, other]
    else:
        scans = [tmp_path] if mode == "folder" else [a, b, c]
    responses = [_load(path) for path in scans]
    assert all(A not in response.model_dump_json() and B not in response.model_dump_json() for response in responses)
    sources = [s for s in series_registry.list_all() if any(i.path == a for i in s.instances)]
    assert len(sources) == 1
    source = sources[0]
    view = _view(source)
    for index in (None, 0, 1):
        frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=index), view.workspace_id)
        assert set(np.frombuffer(frame.pixels, dtype="<f4")) == {111}
        assert frame.header.metadata["slice_info"]["total"] == 2
        assert A not in frame.header.model_dump_json()
    with pytest.raises(HTTPException, match="outside"):
        request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=2), view.workspace_id)
    assert {tuple(i.path for i in s.instances) for s in series_registry.list_all()} == {(a, c), (b,)}


@pytest.mark.parametrize("authority", [None, A])
def test_reload_keeps_identical_registration_and_existing_numeric_version(tmp_path, authority):
    paths = write_ct_series(tmp_path, np.ones((2, 5, 5))).paths
    for path in paths:
        _qualify(path, authority)
    first = _load(tmp_path)
    series = series_registry.get(first.series_id)
    expected = "\n".join(dicom_cache.build_registered_content_key(i) for i in series.instances)
    assert viewer_service._build_series_volume_cache_key(series) == "volume::" + hashlib.sha256(expected.encode()).hexdigest()
    repeated = _load(tmp_path)
    assert repeated.series_id == first.series_id and not repeated.changed_series_ids
    if authority:
        for path in paths:
            _qualify(path, B)
        replacement = _load(tmp_path)
        assert replacement.series_id != first.series_id and first.series_id in replacement.removed_series_ids
        assert viewer_service._build_series_volume_cache_key(series_registry.get(replacement.series_id)) != series.volume_cache_key


def test_incremental_authority_change_at_a_registered_path_requires_a_folder_refresh(tmp_path):
    a, b = write_ct_series(tmp_path, np.ones((2, 5, 5))).paths
    for path in (a, b):
        _qualify(path, A)
    original = series_registry.get(_load(tmp_path).series_id)
    _qualify(a, B)
    with pytest.raises(HTTPException) as error:
        _load(a)
    assert error.value.status_code == 409 and series_registry.list_all() == [original]
    _load(tmp_path)
    assert {tuple(i.path for i in s.instances) for s in series_registry.list_all()} == {(a,), (b,)}
    assert series_registry.get(original.series_id).instances[0].path == b


def test_mask_archive_binding_separates_identical_grids_from_different_authorities(tmp_path):
    paths = write_ct_series(tmp_path, np.ones((3, 5, 5))).paths
    fingerprints = []
    for issuer in (A, A, B):
        for path in paths:
            _qualify(path, issuer)
        series = series_registry.get(_load(tmp_path).series_id)
        fingerprints.append(capture_source(series, phase_id=None).fingerprint)
    assert fingerprints[0] == fingerprints[1] and fingerprints[0] != fingerprints[2]


def test_qa_reference_identity_binds_qualifiers_without_changing_legacy_keys(tmp_path):
    source = write_ct_series(tmp_path, np.ones((1, 5, 5))).paths[0]
    fingerprints = []
    for issuer in (A, A, B, None):
        ds = _qualify(source, issuer)
        fingerprints.append(qa_source_fingerprint(ds, ds.pixel_array, (0.5, 1.0), domain="qa-test"))
    assert fingerprints[0] == fingerprints[1] and len(set(fingerprints)) == 3
    legacy = ["qa-test", [ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.SOPInstanceUID, ds.FrameOfReferenceUID],
              [5, 5], [0.5, 1.0], [list(ds.ImageOrientationPatient), list(ds.ImagePositionPatient)]]
    data = json.dumps(legacy, separators=(",", ":")).encode("ascii") + ds.pixel_array.astype("<f8").tobytes()
    current, old = qa_source_proofs(ds, ds.pixel_array, (0.5, 1.0), domain="qa-test")
    assert current == fingerprints[-1] and current != old
    assert old == hashlib.sha256(data).hexdigest()
    invalid = _qualify(source, A)
    assert qa_source_proofs(invalid, invalid.pixel_array, (0.5, 1.0), domain="qa-test")[1] is None
    del invalid.IssuerOfPatientIDQualifiersSequence[0].UniversalEntityID
    assert qa_source_fingerprint(invalid, invalid.pixel_array, (0.5, 1.0), domain="qa-test") is None


def test_ramp_rejects_replaced_authority_before_producing_a_new_qa_reference(tmp_path):
    source = write_ct_series(tmp_path, np.ones((1, 5, 5))).paths[0]
    _qualify(source, A)
    view = _view(series_registry.get(_load(source).series_id))
    viewer_service._ramp_source(view.view_id, 0, view.workspace_id)
    _qualify(source, B)
    with pytest.raises(HTTPException) as error:
        viewer_service._ramp_source(view.view_id, 0, view.workspace_id)
    assert error.value.status_code == 409


@pytest.mark.parametrize("ct_scope,pet_scope", [(A, A), (A, B), (A, None), (None, A), (None, None)])
def test_pet_ct_fusion_requires_compatible_qualified_sources(tmp_path, ct_scope, pet_scope):
    volume = np.ones((2, 5, 5))
    for path in write_ct_series(tmp_path / "ct", volume).paths:
        source = _qualify(path, ct_scope)
    for path in write_pet_bqml_series(tmp_path / "pet", volume).paths:
        ds = _qualify(path, pet_scope)
        ds.PatientID = source.PatientID
        ds.save_as(path, enforce_file_format=True)
    ct, pet = sorted(_load(tmp_path).series_list, key=lambda s: s.modality)
    payload = ViewCreateRequest(seriesId=ct.series_id, secondarySeriesId=pet.series_id, viewType="FusionOverlayAxial")
    if ct_scope != pet_scope:
        with pytest.raises(HTTPException) as error:
            view_registry.create(payload)
        assert error.value.status_code == 422
        return
    view = view_registry.get(view_registry.create(payload).view_id)
    viewer_service._resolve_fusion_group_series(view)
    if ct_scope:
        series_registry.get(pet.series_id).patient_id_scope = ()
        with pytest.raises(HTTPException) as error:
            viewer_service._resolve_fusion_group_series(view)
        assert error.value.status_code == 422


@pytest.mark.parametrize("conflict", ["PatientID", "IssuerOfPatientID"])
def test_unqualified_patient_conflicts_block_fusion_but_allow_independent_views(tmp_path, conflict):
    volume = np.ones((2, 5, 5))
    ct_files = write_ct_series(tmp_path / "ct", volume).paths
    pet_files = write_pet_bqml_series(tmp_path / "pet", volume).paths
    # The default, independent phantoms have different local PatientIDs.
    if conflict == "IssuerOfPatientID":
        patient_id = dcmread(ct_files[0]).PatientID
        for path in (*ct_files, *pet_files):
            ds = dcmread(path)
            ds.PatientID = patient_id
            ds.IssuerOfPatientID = "site-a" if path in ct_files else "site-b"
            ds.save_as(path, enforce_file_format=True)
    ct, pet = sorted(_load(tmp_path).series_list, key=lambda s: s.modality)
    for record in (ct, pet):
        independent = _view(record)
        frame = request_slice(viewer_service, SliceRequest(viewId=independent.view_id), independent.workspace_id)
        assert frame.header.metadata["slice_info"]["total"] == 2
    payload = ViewCreateRequest(seriesId=pet.series_id, secondarySeriesId=ct.series_id, viewType="FusionOverlayAxial")
    with pytest.raises(HTTPException) as error:
        view_registry.create(payload)
    assert error.value.status_code == 422

    # Revalidate on a live group too, before publishing a new numeric frame.
    source, other = series_registry.get(ct.series_id), series_registry.get(pet.series_id)
    field = "patient_id" if conflict == "PatientID" else "patient_id_issuer"
    previous = getattr(other, field)
    setattr(other, field, getattr(source, field))
    view = view_registry.get(view_registry.create(payload).view_id)
    view.width = view.height = 48
    setattr(other, field, previous)
    with pytest.raises(HTTPException) as error:
        request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    assert error.value.status_code == 422 and "fusion" in error.value.detail
    before = deepcopy(view.view_group)
    with pytest.raises(HTTPException) as error:
        viewer_service.handle_view_operation(ViewOperationRequest(
            viewId=view.view_id, opType="fusionRegistration", subOpType="reset"), defer_render=True)
    assert error.value.status_code == 422 and view.view_group == before


@pytest.mark.parametrize("field", ["PatientID", "IssuerOfPatientID"])
def test_local_identity_replacement_cannot_reuse_registration_or_a_view(tmp_path, field):
    path = write_ct_series(tmp_path, np.ones((1, 5, 5))).paths[0]
    _qualify(path, None)
    first = _load(path)
    view = _view(series_registry.get(first.series_id))
    ds = dcmread(path)
    setattr(ds, field, "other")
    ds.save_as(path, enforce_file_format=True)
    with pytest.raises(HTTPException) as error:
        _load(path)
    assert error.value.status_code == 409
    replacement = _load(tmp_path)
    assert first.series_id in replacement.removed_series_ids and replacement.series_id != first.series_id
    with pytest.raises(HTTPException) as error:
        request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    assert error.value.status_code == 404


@pytest.mark.parametrize("malformed", ["missing-id", "missing-type", "ambiguous"])
def test_incomplete_or_multiple_authorities_cannot_silently_match_an_unqualified_series(tmp_path, malformed):
    a, b = write_ct_series(tmp_path, np.ones((2, 5, 5))).paths
    _qualify(a, None)
    original = _load(a)
    ds = _qualify(b, A)
    item = ds.IssuerOfPatientIDQualifiersSequence[0]
    if malformed == "missing-id":
        del item.UniversalEntityID
    elif malformed == "missing-type":
        del item.UniversalEntityIDType
    else:
        other = deepcopy(item)
        other.UniversalEntityID = B
        ds.IssuerOfPatientIDQualifiersSequence.append(other)
    ds.save_as(b, enforce_file_format=True)
    with pytest.raises(HTTPException) as error:
        _load(tmp_path)
    assert error.value.status_code == 422 and A not in error.value.detail
    assert [i.path for i in series_registry.get(original.series_id).instances] == [a]


def test_incomplete_authority_allows_an_isolated_image_but_no_incremental_join(tmp_path):
    a, b = write_ct_series(tmp_path, np.ones((2, 5, 5))).paths
    ds = _qualify(a, A)
    del ds.IssuerOfPatientIDQualifiersSequence[0].UniversalEntityIDType
    ds.save_as(a, enforce_file_format=True)
    _qualify(b, None)
    record = series_registry.get(_load(a).series_id)
    view = _view(record)
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    assert frame.header.metadata["slice_info"]["total"] == 1
    with pytest.raises(HTTPException) as error:
        _load(b)
    assert error.value.status_code == 422 and series_registry.list_all() == [record]


def test_a_changed_partial_authority_cannot_inherit_an_isolated_view(tmp_path):
    image = write_ct_series(tmp_path, np.ones((1, 5, 5))).paths[0]
    for authority in (A, B):
        ds = _qualify(image, authority)
        del ds.IssuerOfPatientIDQualifiersSequence[0].UniversalEntityIDType
        ds.save_as(image, enforce_file_format=True)
        if authority == A:
            original = _load(image)
            assert _load(image).series_id == original.series_id
    with pytest.raises(HTTPException) as error:
        _load(image)
    assert error.value.status_code == 409
    refreshed = _load(tmp_path)
    assert refreshed.series_id != original.series_id and original.series_id in refreshed.removed_series_ids


@pytest.mark.parametrize("keyword", ["TypeOfPatientID", "IdentifierTypeCode", "AssigningJurisdictionCodeSequence",
                                      "AssigningAgencyOrDepartmentCodeSequence"])
def test_patient_scope_compares_codes_instead_of_display_names(tmp_path, keyword):
    paths = write_ct_series(tmp_path, np.ones((3, 5, 5))).paths
    for index, path in enumerate(paths):
        ds = _qualify(path, A)
        item = ds.IssuerOfPatientIDQualifiersSequence[0]
        if keyword == "TypeOfPatientID":
            ds.TypeOfPatientID = "RFID" if index == 2 else "TEXT"
        elif keyword == "IdentifierTypeCode":
            item.IdentifierTypeCode = "MR" if index == 2 else "PI"
        else:
            code = Dataset()
            code.CodingSchemeDesignator = "99TEST"
            code.CodeValue = "west" if index == 2 else "east"
            code.CodeMeaning = f"Label {index}"
            setattr(item, keyword, [code])
        ds.save_as(path, enforce_file_format=True)
    _load(tmp_path)
    assert {tuple(i.path for i in s.instances) for s in series_registry.list_all()} == {paths[:2], paths[2:]}


def _phase_pair(root, authority):
    study, frame = generate_uid(), generate_uid()
    for index, issuer in enumerate((A, authority)):
        paths = write_ct_series(root / str(index), np.ones((2, 5, 5)), study_uid=study,
                                frame_of_reference_uid=frame, series_description=f"Gated phase {index}").paths
        for path in paths:
            _qualify(path, issuer)
    return sorted(_load(root).series_list, key=lambda s: s.series_description)


@pytest.mark.parametrize("second", [B, None])
def test_4d_manifest_and_direct_mpr_sync_reject_different_authorities(tmp_path, second):
    a, b = _phase_pair(tmp_path, second)
    src, dst = _view(a, "AX"), _view(b, "COR")
    before = deepcopy(dst.view_group)
    with pytest.raises(HTTPException) as error:
        viewer_service.handle_view_operation(ViewOperationRequest(
            viewId=dst.view_id, sourceViewId=src.view_id, opType="mprStateSync"), defer_render=True)
    assert error.value.status_code == 422 and dst.view_group == before
    assert not a.is_four_d_series and not b.is_four_d_series
    assert four_d_service.resolve_stable_phase_key(a.series_id, b.series_id, series_registry.list_all()) is None


def test_4d_and_direct_mpr_do_not_join_conflicting_names_when_ids_are_absent(tmp_path):
    _phase_pair(tmp_path, None)
    for path in tmp_path.glob("*/*.dcm"):
        ds = _qualify(path, None)
        ds.PatientID = ""
        ds.PatientName = f"Synthetic^{path.parent.name}"
        ds.save_as(path, enforce_file_format=True)
    a, b = _load(tmp_path).series_list
    assert not a.is_four_d_series and not b.is_four_d_series
    src, dst = _view(a, "AX"), _view(b, "COR")
    with pytest.raises(HTTPException) as error:
        viewer_service.handle_view_operation(ViewOperationRequest(
            viewId=dst.view_id, sourceViewId=src.view_id, opType="mprStateSync"), defer_render=True)
    assert error.value.status_code == 422


def test_workspace_restoration_never_reuses_phase_keys_for_another_authority(tmp_path):
    a, b = _phase_pair(tmp_path, A)
    resolve = four_d_service.resolve_stable_phase_key
    original = resolve(a.series_id, b.series_id, series_registry.list_all())
    assert original and A not in original
    for authority in (A, B, None):
        series_registry.clear()
        for path in tmp_path.glob("*/*.dcm"):
            _qualify(path, authority)
        a, b = sorted(_load(tmp_path).series_list, key=lambda s: s.series_description)
        records = series_registry.list_all()
        key = resolve(a.series_id, b.series_id, records)
        assert key and (key == original) == (authority == A)
        if authority is None:
            def digest(data):
                return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode("ascii")).hexdigest()
            def legacy_member(record):
                return digest([record.study_instance_uid, record.series_instance_uid,
                               sorted((i.sop_instance_uid, 1) for i in record.instances)])
            group = digest(["4d-phase-group-v1", sorted(legacy_member(s) for s in records)])
            assert key == digest([group, legacy_member(series_registry.get(b.series_id))])


@pytest.mark.parametrize("second", [A, B])
def test_virtual_phases_retain_the_scope_of_their_physical_source(tmp_path, second):
    paths = write_ct_series(tmp_path, np.ones((4, 5, 5))).paths
    for index, path in enumerate(paths):
        ds = _qualify(path, A if index < 2 else second)
        ds.TemporalPositionIdentifier = index // 2 + 1
        ds.ImagePositionPatient = [0, 0, (index % 2) * 2.5]
        ds.save_as(path, enforce_file_format=True)
    loaded = _load(tmp_path)
    assert len(loaded.series_list) == (1 if second == A else 2)
    records = series_registry.list_all()
    phases = [s for s in records if s.is_virtual]
    if second == A:
        root = series_registry.get(loaded.series_id)
        assert len(phases) == 2 and root.patient_id_scope
        assert all(p.patient_id_scope == root.patient_id_scope for p in phases)
        assert all(four_d_service.resolve_stable_phase_key(root.series_id, p.series_id, records) for p in phases)
    else:
        assert not phases and not any(s.is_four_d_series for s in loaded.series_list)


@pytest.mark.parametrize("authority", [A, B, None])
def test_presentation_state_requires_the_same_authority(tmp_path, authority):
    image = write_ct_series(tmp_path, np.ones((1, 5, 5))).paths[0]
    source = _qualify(image, A)
    doc = tmp_path / "overlay.dcm"
    _create_gsps(doc, source)
    _qualify(doc, authority)
    _load(doc)
    record = series_registry.get(_load(image).series_id)
    view = _view(record)
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    assert bool(frame.header.metadata.get("presentationPolylines")) == (authority == A)
    assert len(series_registry.list_all()) == (1 if authority == A else 2)


@pytest.mark.parametrize("authority", [None, A])
def test_gsps_preserves_real_issuer_and_legacy_missing_issuer_compatibility(tmp_path, authority):
    image = write_ct_series(tmp_path, np.ones((1, 5, 5))).paths[0]
    source = _qualify(image, authority)
    doc = tmp_path / "overlay.dcm"
    _create_gsps(doc, source)
    exported = dcmread(doc)
    assert exported.IssuerOfPatientID == source.IssuerOfPatientID
    del exported.IssuerOfPatientID
    exported.save_as(doc, enforce_file_format=True)
    assert len(_load(tmp_path).series_list) == (2 if authority else 1)


def test_qualified_gsps_round_trip_preserves_real_source_scope(tmp_path):
    image = write_ct_series(tmp_path, np.ones((1, 5, 5))).paths[0]
    source = _qualify(image, A)
    doc = tmp_path / "overlay.dcm"
    _create_gsps(doc, source)
    exported = dcmread(doc)
    assert exported.IssuerOfPatientID == source.IssuerOfPatientID
    assert exported.IssuerOfPatientIDQualifiersSequence == source.IssuerOfPatientIDQualifiersSequence
    assert len(_load(tmp_path).series_list) == 1


@pytest.mark.parametrize("removed", ["flag", "empty-id"])
def test_gsps_adapter_does_not_restore_qualifiers_on_a_deidentified_export(tmp_path, monkeypatch, removed):
    from app.services import dicom_gsps_export_service as gsps

    image = write_ct_series(tmp_path, np.ones((1, 5, 5))).paths[0]
    source = _qualify(image, A)
    if removed == "flag":
        source.PatientIdentityRemoved = "YES"
        source.PatientID = "ANON"
    else:
        source.PatientID = ""
    original = gsps._build_gsps_dicom_bytes

    def writer(**kwargs):
        # Newer writers may copy the whole namespace from this argument.
        assert "IssuerOfPatientID" not in kwargs["reference_dataset"]
        assert "IssuerOfPatientIDQualifiersSequence" not in kwargs["reference_dataset"]
        return original(**kwargs)

    monkeypatch.setattr(gsps, "_build_gsps_dicom_bytes", writer)
    doc = tmp_path / "overlay.dcm"
    _create_gsps(doc, source)
    assert source.IssuerOfPatientIDQualifiersSequence[0].UniversalEntityID == A
    exported = dcmread(doc)
    assert "IssuerOfPatientIDQualifiersSequence" not in exported
    assert "IssuerOfPatientID" not in exported


def test_sr_documents_with_reused_uids_are_separate_tag_series(tmp_path):
    for path, issuer in zip(write_ct_series(tmp_path, np.ones((2, 5, 5))).paths, (A, B)):
        doc = _qualify(path, issuer)
        doc.Modality = "SR"
        doc.SOPClassUID = doc.file_meta.MediaStorageSOPClassUID = BasicTextSRStorage
        del doc.PixelData
        doc.save_as(path, enforce_file_format=True)
    cards = _load(tmp_path).series_list
    assert len(cards) == 2 and all(s.standard_object_type == "DICOM_SR" and s.instance_count == 1 for s in cards)
