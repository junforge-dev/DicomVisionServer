import asyncio
import gc
import io
import os
import shutil
import time
from contextlib import nullcontext
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pydicom
import pytest
from fastapi import UploadFile
from pydicom.uid import EnhancedCTImageStorage, generate_uid

from app.models.segmentation import SourceFrame, SourceKey, SourceSnapshot, SegmentationValidationError
from app.schemas.dicom import LoadFolderRequest
from app.services.dicom_cache import dicom_cache
from app.services.dicom_upload_service import DicomUploadService
from app.services.segmentation.source import assert_source_current, capture_source
from app.services.series_registry import series_registry
from tests.support.dicom_phantoms import write_ct_series


@pytest.fixture(autouse=True)
def isolated_source_state():
    series_registry.clear()
    dicom_cache.clear()
    yield
    series_registry.clear()
    dicom_cache.clear()


def _load(root: Path, workspace: str = "source-test"):
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)), workspace_id=workspace)
    return series_registry.get(loaded.series_id, workspace_id=workspace)


def _phantom(root: Path, **kwargs):
    # Different slopes in each spatial axis expose any transpose, flip or truncation.
    k, j, i = np.indices((3, 4, 5))
    return write_ct_series(
        root, (100 * k + 10 * j + i) * 0.5 - 1023.25,
        rescale_slope=0.5, rescale_intercept=-1023.25, **kwargs,
    )


@pytest.mark.parametrize("units_present,image_type_value_2,multienergy", [
    (True, "PRIMARY", None),
    (False, "PRIMARY", None),
    (False, "SECONDARY", None),
    (False, "SECONDARY", "NO"),
])
@pytest.mark.parametrize("orientation,spacing,order", [
    ((1, 0, 0, 0, 1, 0), (1, 1, 1), (0, 1, 2)),
    ((1, 0, 0, 0, 1, 0), (2.5, 1.5, 0.75), (2, 1, 0)),
    ((0, 1, 0, 0, 0, 1), (3, 2, 0.5), (1, 2, 0)),
    ((0.8, 0.6, 0, -0.36, 0.48, 0.8), (3.25, 1.5, 0.75), (2, 0, 1)),
])
def test_source_uses_native_lps_not_display_axes(
    tmp_path, orientation, spacing, order, units_present, image_type_value_2, multienergy,
):
    phantom = _phantom(tmp_path, orientation=orientation, spacing_zyx_mm=spacing,
                       origin_patient_mm=(17, -23, 41), file_order=order)
    for path in phantom.paths:
        dataset = pydicom.dcmread(path)
        dataset.ImageType = ["ORIGINAL", image_type_value_2, "AXIAL"]
        if not units_present:
            del dataset.RescaleType
        if multienergy is not None:
            dataset.MultienergyCTAcquisition = multienergy
        dataset.save_as(path, enforce_file_format=True)
    series = _load(tmp_path)
    series.instances.reverse()
    series.volume_cache_key = "display-geometry-is-not-authoritative"
    snapshot = capture_source(series, phase_id=None)

    assert isinstance(snapshot, SourceSnapshot)
    assert isinstance(snapshot.key, SourceKey)
    assert snapshot.key.workspace_id == "source-test"
    assert snapshot.key.series_id == series.series_id
    assert snapshot.key.phase_id is None
    assert snapshot.key.data_revision
    assert snapshot.hu_zyx.shape == (3, 4, 5)
    assert snapshot.hu_zyx.dtype == np.float32
    assert snapshot.ijk_to_lps.dtype == np.float64
    assert snapshot.hu_zyx.nbytes + snapshot.ijk_to_lps.nbytes == 368
    np.testing.assert_array_equal(snapshot.hu_zyx, phantom.stored_volume.astype(np.float64) * 0.5 - 1023.25)
    np.testing.assert_array_equal(snapshot.ijk_to_lps[3], [0, 0, 0, 1])
    for k, frame in enumerate(snapshot.frames):
        assert isinstance(frame, SourceFrame)
        path = next(path for path in phantom.paths if str(pydicom.dcmread(path).SOPInstanceUID) == frame.sop_instance_uid)
        dataset = pydicom.dcmread(path)
        assert frame.sop_class_uid == str(dataset.SOPClassUID)
        assert frame.frame_number is None  # Classic single-frame CT has no ReferencedFrameNumber.
        assert snapshot.frame_of_reference_uid == str(dataset.FrameOfReferenceUID)
        np.testing.assert_allclose(frame.position_lps, dataset.ImagePositionPatient, atol=1e-6, rtol=0)
        expected_hu = dataset.pixel_array.astype(np.float64) * float(dataset.RescaleSlope) + float(dataset.RescaleIntercept)
        np.testing.assert_array_equal(snapshot.hu_zyx[k], expected_hu)
        for j in range(4):
            for i in range(5):
                expected_lps = (np.asarray(dataset.ImagePositionPatient)
                                + i * float(dataset.PixelSpacing[1]) * np.asarray(orientation[:3])
                                + j * float(dataset.PixelSpacing[0]) * np.asarray(orientation[3:]))
                np.testing.assert_allclose((snapshot.ijk_to_lps @ [i, j, k, 1])[:3], expected_lps, atol=1e-6, rtol=0)
    assert_source_current(snapshot, series)
    # Reordering records and changing display-only state must not change source identity.
    series.instances.reverse()
    series.volume_cache_key = "new-display-state"
    assert capture_source(series, phase_id=None).key == snapshot.key
    assert capture_source(series, phase_id=None).fingerprint == snapshot.fingerprint


@pytest.mark.parametrize("tag,value,code", [
    ("Modality", "MR", "unsupported-modality"),
    ("RescaleType", "US", "non-hu"),
    ("RescaleType", "", "non-hu"),
    ("RescaleSlope", None, "invalid-calibration"),
    ("RescaleSlope", 0, "invalid-calibration"),
    ("RescaleIntercept", float("nan"), "invalid-calibration"),
    ("ImagePositionPatient", None, "missing-geometry"),
    ("ImageOrientationPatient", None, "missing-geometry"),
    ("PixelSpacing", None, "missing-geometry"),
    ("PixelSpacing", [0, 1], "invalid-geometry"),
    ("PixelSpacing", [1, 1], "inconsistent-geometry"),
    ("PixelSpacing", [1, 0.5000005], "inconsistent-geometry"),
    ("ImageOrientationPatient", [1, 0, 0, 0.6, 0.8, 0], "non-orthogonal-grid"),
    ("ImageOrientationPatient", [0, 1, 0, 1, 0, 0], "inconsistent-geometry"),
    ("ImagePositionPatient", [0, 0, 6], "irregular-spacing"),
    ("ImagePositionPatient", [1, 0, 5], "sheared-grid"),
    ("ImagePositionPatient", [0, 0, 0], "duplicate-position"),
    ("FrameOfReferenceUID", None, "missing-reference"),
    ("FrameOfReferenceUID", "1.2.3.4", "inconsistent-reference"),
    ("SOPInstanceUID", None, "missing-reference"),
    ("SOPInstanceUID", "not-a-uid", "invalid-reference"),
    ("SeriesInstanceUID", "1.2.3.4", "inconsistent-reference"),
    ("Rows", 5, "inconsistent-dimensions"),
    ("ImageType", ["DERIVED", "PRIMARY", "AXIAL"], "unsupported-derived-ct"),
    ("ImageType", ["ORIGINAL", "PRIMARY", "LOCALIZER"], "unsupported-derived-ct"),
    ("ImageType", None, "unsupported-derived-ct"),
    ("MultienergyCTAcquisition", "YES", "unsupported-derived-ct"),
    ("NumberOfFrames", 2, "unsupported-multiframe"),
    ("SOPClassUID", EnhancedCTImageStorage, "unsupported-sop-class"),
    ("SamplesPerPixel", 3, "unsupported-pixels"),
])
def test_rejects_non_hu_irregular_or_missing_geometry(tmp_path, tag, value, code):
    phantom = _phantom(tmp_path)
    series = _load(tmp_path)
    # Mutate disk after registration to ensure cached viewer geometry isn't trusted.
    dataset = pydicom.dcmread(phantom.paths[-1])
    expected_warning = (
        pytest.warns(UserWarning, match="Invalid value for VR UI: 'not-a-uid'")
        if tag == "SOPInstanceUID" and value == "not-a-uid" else nullcontext()
    )
    with expected_warning:
        if value is None:
            delattr(dataset, tag)
        else:
            setattr(dataset, tag, value)
        dataset.save_as(phantom.paths[-1], enforce_file_format=True)
        with pytest.raises(SegmentationValidationError) as caught:
            capture_source(series, phase_id=None)
    assert caught.value.code == code
    assert caught.value.message


@pytest.mark.parametrize("image_type,multienergy,code", [
    (["SECONDARY", "ORIGINAL", "AXIAL"], None, "non-hu"),
    (["ORIGINAL", "SECONDARY"], None, "non-hu"),
    (["ORIGINAL", "SECONDARY", ""], None, "non-hu"),
    (["ORIGINAL", "SECONDARY", "AXIAL"], "", "non-hu"),
    (["ORIGINAL", "SECONDARY", "AXIAL"], "UNKNOWN", "non-hu"),
    (["ORIGINAL", "SECONDARY", "AXIAL"], "YES", "unsupported-derived-ct"),
    (["ORIGINAL", "SECONDARY", "LOCALIZER"], None, "unsupported-derived-ct"),
    (["DERIVED", "SECONDARY", "AXIAL"], None, "unsupported-derived-ct"),
])
def test_absent_rescale_type_requires_standard_hu_conditions(tmp_path, image_type, multienergy, code):
    phantom = _phantom(tmp_path)
    series = _load(tmp_path)
    dataset = pydicom.dcmread(phantom.paths[0])
    del dataset.RescaleType
    dataset.ImageType = image_type
    if multienergy is not None:
        dataset.MultienergyCTAcquisition = multienergy
    dataset.save_as(phantom.paths[0], enforce_file_format=True)
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(series, phase_id=None)
    assert caught.value.code == code


@pytest.mark.parametrize("units", [None, "", " ", "US"])
def test_present_invalid_rescale_type_is_not_treated_as_absent(tmp_path, units):
    phantom = _phantom(tmp_path)
    series = _load(tmp_path)
    dataset = pydicom.dcmread(phantom.paths[0])
    dataset.RescaleType = units
    dataset.save_as(phantom.paths[0], enforce_file_format=True)
    assert "RescaleType" in pydicom.dcmread(phantom.paths[0])
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(series, phase_id=None)
    assert caught.value.code == "non-hu"


def test_derived_secondary_with_explicit_us_remains_rejected(tmp_path):
    phantom = _phantom(tmp_path)
    series = _load(tmp_path)
    dataset = pydicom.dcmread(phantom.paths[0])
    dataset.ImageType = ["DERIVED", "SECONDARY"]
    dataset.RescaleType = "US"
    dataset.save_as(phantom.paths[0], enforce_file_format=True)
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(series, phase_id=None)
    assert caught.value.code == "unsupported-derived-ct"


def test_explicit_local_derived_approval_binds_every_file_and_does_not_change_dicom(tmp_path, monkeypatch):
    import hashlib
    from app.services.segmentation.source import _file_content_key, _json_bytes, verification_candidate
    from shutil import copytree
    root = tmp_path / 'original'
    files = _phantom(root)
    for path in files.paths:
        ds = pydicom.dcmread(path)
        ds.ImageType = ['DERIVED', 'SECONDARY', 'AXIAL']
        ds.save_as(path, enforce_file_format=True)
    original = _load(root)
    with pytest.raises(SegmentationValidationError, match='ORIGINAL'):
        capture_source(original, phase_id=None)
    candidate, digest = verification_candidate(original)
    legacy = hashlib.sha256(_json_bytes(["derived-axial-hu-ct-v1",
                            sorted(_file_content_key(i) for i in original.instances)])).hexdigest()
    monkeypatch.setenv('DICOMVISION_VERIFIED_DERIVED_CT_SHA256', legacy)
    with pytest.raises(SegmentationValidationError, match='verified locally'):
        capture_source(original, phase_id=None)
    monkeypatch.setenv('DICOMVISION_VERIFIED_DERIVED_CT_SHA256', digest)
    copytree(root, tmp_path / 'uploaded')
    uploaded = _load(tmp_path / 'uploaded', workspace='imported')
    assert capture_source(uploaded, phase_id=None).fingerprint == candidate.fingerprint
    path = uploaded.instances[0].path
    ds = pydicom.dcmread(path)
    assert ds.ImageType[0] == 'DERIVED'
    ds.SeriesDescription = 'Same UID and geometry, but different source bytes'
    ds.save_as(path, enforce_file_format=True)
    with pytest.raises(SegmentationValidationError) as exc:
        capture_source(uploaded, phase_id=None)
    assert exc.value.code == 'unsupported-derived-ct'
    for tag, val in [('RescaleType','US'),('ImageType',['DERIVED','SECONDARY','MIP'])]:
        ds = pydicom.dcmread(path); ds.RescaleType='HU'; setattr(ds,tag,val)
        ds.save_as(path, enforce_file_format=True)
        with pytest.raises(SegmentationValidationError):
            verification_candidate(uploaded)


def test_rejects_2d_duplicate_references_and_nonfinite_pixels(tmp_path):
    _phantom(tmp_path)
    series = _load(tmp_path)
    original = list(series.instances)
    series.instances = original[:1]
    with pytest.raises(SegmentationValidationError, match="(?i)volume") as caught:
        capture_source(series, phase_id=None)
    assert caught.value.code == "not-volume"
    series.instances = [original[0], original[0], original[2]]
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(series, phase_id=None)
    assert caught.value.code == "duplicate-reference"
    series.instances = original
    cached = dicom_cache.get(original[0].sop_instance_uid, original[0].path)
    cached.source_pixels[0, 0] = np.nan
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(series, phase_id=None)
    assert caught.value.code == "nonfinite-pixels"


def test_snapshot_is_deeply_readonly_and_owns_pixels(tmp_path):
    _phantom(tmp_path)
    series = _load(tmp_path)
    snapshot = capture_source(series, phase_id=None)
    before = snapshot.hu_zyx.copy()
    for array in (snapshot.hu_zyx, snapshot.ijk_to_lps):
        with pytest.raises(ValueError):
            array.flat[0] = 0
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(ValueError):
            array.shape = (array.size,)
        with pytest.raises(ValueError):
            array.resize((array.size,))
        with pytest.raises(ValueError):
            array.dtype = np.uint8
    with pytest.raises(FrozenInstanceError):
        snapshot.fingerprint = "modified"
    with pytest.raises(FrozenInstanceError):
        snapshot.key.series_id = "other"
    with pytest.raises(FrozenInstanceError):
        snapshot.frames[0].position_lps = (0, 0, 0)
    instance = series.instances[0]
    cached = dicom_cache.get(instance.sop_instance_uid, instance.path)
    assert not np.shares_memory(snapshot.hu_zyx, cached.source_pixels)
    cached.source_pixels[:] = 5
    dicom_cache.clear()
    np.testing.assert_array_equal(snapshot.hu_zyx, before)
    assert isinstance(snapshot.frames, tuple)
    assert isinstance(snapshot.source_leases, tuple)


def test_source_survives_registry_removal_but_cannot_be_applied(tmp_path):
    phantom = _phantom(tmp_path / "original")
    service = DicomUploadService(upload_root=tmp_path / "uploads", max_age_seconds=60)
    response = asyncio.run(service.upload_and_load(
        [UploadFile(io.BytesIO(path.read_bytes()), filename=path.name) for path in phantom.paths],
        workspace_id="lease-source",
    ))
    series = series_registry.get(response.series_id, workspace_id="lease-source")
    session = Path(series.folder_path)
    # Exercise instance-only ownership used by reloads as well as series ownership.
    series.source_lease = None
    snapshot = capture_source(series, phase_id=None)
    assert snapshot.source_leases == (series.instances[0].source_lease,)
    os.utime(session, (time.time() - 2400,) * 2)
    series_registry.clear(workspace_id="lease-source")
    dicom_cache.clear()
    with pytest.raises(SegmentationValidationError) as caught:
        assert_source_current(snapshot, series)
    assert caught.value.code == "source-not-current"
    del caught  # Tracebacks retain the source and snapshot until the exception is released.
    del series
    gc.collect()
    assert service.cleanup_uploads() == 0
    np.testing.assert_array_equal(snapshot.hu_zyx, phantom.volume_hu)
    del snapshot
    gc.collect()
    assert service.cleanup_uploads() == 1
    assert not session.exists()


@pytest.mark.parametrize("change", ["pixels", "calibration", "geometry", "reference", "reload", "delete"])
def test_replacement_with_same_uids_invalidates_results(tmp_path, change):
    phantom = _phantom(tmp_path)
    series = _load(tmp_path)
    snapshot = capture_source(series, phase_id=None)
    if change == "reload":
        series = _load(tmp_path)
        replacement = capture_source(series, phase_id=None)
        assert replacement.fingerprint == snapshot.fingerprint
        assert replacement.key.data_revision != snapshot.key.data_revision
    elif change == "delete":
        phantom.paths[0].unlink()
    else:
        for path in phantom.paths:
            ds = pydicom.dcmread(path)
            if change == "pixels":
                ds.PixelData = (ds.pixel_array + 2).astype(np.int16).tobytes()
            elif change == "calibration":
                ds.RescaleIntercept = -1000.25
            elif change == "geometry":
                ds.ImagePositionPatient = [float(ds.ImagePositionPatient[0]) + 7, 0, float(ds.ImagePositionPatient[2])]
            else:
                ds.FrameOfReferenceUID = "1.2.3.456"
            ds.save_as(path, enforce_file_format=True)
        replacement = capture_source(series, phase_id=None)
        assert replacement.fingerprint != snapshot.fingerprint
        assert replacement.key.data_revision != snapshot.key.data_revision
    with pytest.raises(SegmentationValidationError) as caught:
        assert_source_current(snapshot, series)
    assert caught.value.code == "source-not-current"


def test_fingerprint_survives_workspace_reopen_but_binds_sop_uid(tmp_path):
    original, reopened = tmp_path / "original", tmp_path / "reopened"
    phantom = _phantom(original)
    first = capture_source(_load(original), phase_id=None)
    series_registry.clear()
    dicom_cache.clear()
    shutil.copytree(original, reopened)
    second = capture_source(_load(reopened, workspace="reopened"), phase_id=None)
    assert second.key.workspace_id != first.key.workspace_id
    assert second.key.data_revision != first.key.data_revision
    assert second.fingerprint == first.fingerprint

    path = reopened / phantom.paths[0].relative_to(original)
    ds = pydicom.dcmread(path)
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.save_as(path, enforce_file_format=True)
    changed = capture_source(_load(reopened, workspace="reopened"), phase_id=None)
    assert changed.fingerprint != second.fingerprint


def test_virtual_phases_have_distinct_native_sources(tmp_path):
    study_uid, series_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
    for phase in (1, 2):
        phantom = write_ct_series(tmp_path / f"time-{phase}", np.arange(60).reshape(3, 4, 5) + phase * 100,
                                  study_uid=study_uid, series_uid=series_uid, frame_of_reference_uid=frame_uid,
                                  temporal_position_identifier=phase)
        for path in phantom.paths:
            path.rename(tmp_path / f"temporal-{phase}-{path.name}")
    parent = _load(tmp_path)
    phases = sorted((s for s in series_registry.list_all() if s.is_virtual), key=lambda s: s.four_d_phase_sort_value)
    assert len(phases) == 2
    snapshots = [capture_source(s, phase_id=s.series_id) for s in phases]
    assert snapshots[0].fingerprint != snapshots[1].fingerprint
    assert snapshots[0].key.phase_id != snapshots[1].key.phase_id
    assert {f.sop_instance_uid for f in snapshots[0].frames}.isdisjoint(f.sop_instance_uid for f in snapshots[1].frames)
    for index, (snapshot, phase) in enumerate(zip(snapshots, phases)):
        np.testing.assert_array_equal(snapshot.hu_zyx, np.arange(60).reshape(3, 4, 5) + (index + 1) * 100)
        assert_source_current(snapshot, phase)
        assert capture_source(parent, phase_id=phase.series_id).key == snapshot.key
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(parent, phase_id=None)
    assert caught.value.code == "phase-required"
    with pytest.raises(SegmentationValidationError) as caught:
        assert_source_current(snapshots[0], phases[1])
    assert caught.value.code == "source-not-current"
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(phases[0], phase_id=phases[1].series_id)
    assert caught.value.code == "phase-mismatch"

    reopened = _load(tmp_path, workspace="reopened")
    reopened_phases = sorted((s for s in series_registry.list_all(workspace_id=reopened.workspace_id)
                              if s.is_virtual), key=lambda s: s.four_d_phase_sort_value)
    for previous, phase in zip(snapshots, reopened_phases, strict=True):
        current = capture_source(reopened, phase_id=phase.series_id)
        assert current.fingerprint == previous.fingerprint
        assert current.key.phase_id != previous.key.phase_id


def test_wrong_workspace_and_unrelated_phase_rejected(tmp_path):
    _phantom(tmp_path / "a")
    _phantom(tmp_path / "b")
    series = _load(tmp_path / "a")
    unrelated = _load(tmp_path / "b", workspace="other")
    snapshot = capture_source(series, phase_id=None)
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(series, phase_id=unrelated.series_id)
    assert caught.value.code == "phase-mismatch"
    with pytest.raises(SegmentationValidationError) as caught:
        assert_source_current(snapshot, replace(series, workspace_id="other"))
    assert caught.value.code == "source-not-current"


def test_voxel_limit_checked_before_decoding_or_stacking(tmp_path, monkeypatch):
    phantom = _phantom(tmp_path)
    series = _load(tmp_path)
    for path in phantom.paths:
        ds = pydicom.dcmread(path)
        ds.Rows, ds.Columns = 10000, 10000  # 300 million voxels with a tiny on-disk payload.
        ds.save_as(path, enforce_file_format=True)

    def unexpected_decode(*args, **kwargs):
        pytest.fail("source voxel limit must be enforced before decoding pixels")

    monkeypatch.setattr(dicom_cache, "get", unexpected_decode)
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(series, phase_id=None)
    assert caught.value.code == "source-voxel-limit"
    assert "256000000" in caught.value.message


def test_change_between_header_and_pixel_read_cannot_publish_mixed_source(tmp_path, monkeypatch):
    _phantom(tmp_path)
    series = _load(tmp_path)
    read = pydicom.dcmread
    changed = False

    def read_then_replace(path, *args, **kwargs):
        nonlocal changed
        result = read(path, *args, **kwargs)
        if kwargs.get("stop_before_pixels") and not changed:
            changed = True
            replacement = read(path)
            replacement.RescaleType = "US"
            replacement.save_as(path, enforce_file_format=True)
        return result

    monkeypatch.setattr(pydicom, "dcmread", read_then_replace)
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(series, phase_id=None)
    assert caught.value.code == "source-changed"


@pytest.mark.parametrize("tag,code", [("NumberOfFrames", "unsupported-multiframe"), ("SamplesPerPixel", "unsupported-pixels")])
def test_empty_numeric_header_has_explicit_rejection(tmp_path, tag, code):
    phantom = _phantom(tmp_path)
    series = _load(tmp_path)
    dataset = pydicom.dcmread(phantom.paths[0])
    setattr(dataset, tag, None)
    dataset.save_as(phantom.paths[0], enforce_file_format=True)
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(series, phase_id=None)
    assert caught.value.code == code


def test_same_size_same_mtime_replacement_fails_closed_on_stale_viewer_cache(tmp_path):
    phantom = _phantom(tmp_path)
    series = _load(tmp_path)
    snapshot = capture_source(series, phase_id=None)
    path = phantom.paths[0]
    before = path.stat()
    dataset = pydicom.dcmread(path)
    dataset.PixelData = (dataset.pixel_array + 4).astype(np.int16).tobytes()
    dataset.save_as(path, enforce_file_format=True)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    with pytest.raises(SegmentationValidationError) as caught:
        assert_source_current(snapshot, series)
    assert caught.value.code == "source-not-current"
    with pytest.raises(SegmentationValidationError) as caught:
        capture_source(series, phase_id=None)
    assert caught.value.code == "source-changed"
    dicom_cache.clear()
    assert capture_source(series, phase_id=None).fingerprint != snapshot.fingerprint


def test_tolerated_direction_rounding_has_order_independent_fingerprint(tmp_path):
    phantom = _phantom(tmp_path)
    series = _load(tmp_path)
    ds = pydicom.dcmread(phantom.paths[-1])
    ds.ImageOrientationPatient = [1, 0, 0, 1e-9, 1, 0]
    ds.save_as(phantom.paths[-1], enforce_file_format=True)
    snapshot = capture_source(series, phase_id=None)
    series.instances.reverse()
    reordered = capture_source(series, phase_id=None)
    assert reordered.fingerprint == snapshot.fingerprint
    np.testing.assert_array_equal(reordered.ijk_to_lps, snapshot.ijk_to_lps)


@pytest.mark.parametrize("endpoint", ["manifest", "preview", "member"])
def test_phase_manifest_refresh_does_not_invalidate_unchanged_parent_source(tmp_path, endpoint):
    from fastapi.testclient import TestClient
    from app.main import fastapi_app

    phantom = _phantom(tmp_path)
    for path in phantom.paths:
        dataset = pydicom.dcmread(path)
        dataset.TemporalPositionIdentifier = 1
        dataset.save_as(path, enforce_file_format=True)
        dataset.TemporalPositionIdentifier = 2
        dataset.SOPInstanceUID = dataset.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        dataset.PixelData = (dataset.pixel_array + 100).astype(np.int16).tobytes()
        dataset.save_as(tmp_path / f"second-{path.name}", enforce_file_format=True)
    parent = _load(tmp_path)
    phase = next(s for s in series_registry.list_all() if s.is_virtual)
    snapshot = capture_source(phase, phase_id=phase.series_id)
    # Another page can ask for a phase list or preview while a slice is being sampled.
    generation = series_registry.registration_version(parent.workspace_id)
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": parent.workspace_id})
    if endpoint == "preview":
        reply = client.get("/api/v1/dicom/fourD/preview", params=dict(
            seriesId=parent.series_id, phaseIndex=0, viewportKey="mpr-ax"))
    else:
        reply = client.post("/api/v1/dicom/fourD/phases", json={
            "seriesId": parent.series_id if endpoint == "manifest" else phase.series_id})
    client.close()
    assert reply.status_code == 200
    assert_source_current(snapshot, phase)
    assert series_registry.registration_version(parent.workspace_id) is generation
    refreshed = series_registry.get(phase.series_id, workspace_id=parent.workspace_id)
    assert refreshed is phase
    assert_source_current(snapshot, refreshed)
    assert capture_source(refreshed, phase_id=refreshed.series_id).key == snapshot.key
    parent = _load(tmp_path)
    with pytest.raises(SegmentationValidationError) as caught:
        assert_source_current(snapshot, parent)
    assert caught.value.code == "source-not-current"
