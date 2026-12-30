"""Capture calibrated classic CT on its original, orthogonal patient LPS grid.

phase_id is a registered phase series ID, never a phase index or label. Pass the
selected phase record, or its parent with a virtual phase ID. Ordinary CT uses
None. Derived CT is ineligible unless the exact calibrated axial series was verified offline.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from threading import RLock
from uuid import uuid4
import weakref

import numpy as np
import pydicom
from fastapi import HTTPException
from pydicom.dataset import Dataset
from pydicom.uid import CTImageStorage, UID

from app.core.patient_identity import dataset_patient_key
from app.core.upload_lease import UploadLease
from app.models.segmentation import SegmentationValidationError, SourceFrame, SourceKey, SourceSnapshot
from app.models.viewer import InstanceRecord, SeriesRecord
from app.services.dicom_cache import dicom_cache
from app.services.series_registry import series_registry


MAX_SOURCE_VOXELS = 256_000_000
GEOMETRY_ATOL_MM = 1e-6
DIRECTION_ATOL = 1e-6

_generation_lock = RLock()
_generations: dict[int, tuple[weakref.ReferenceType[SeriesRecord], str]] = {}


def _generation(series: SeriesRecord) -> str:
    """A weak, process-local generation detects replacement even with identical UIDs/data."""
    identity = id(series)
    with _generation_lock:
        previous = _generations.get(identity)
        if previous is not None and previous[0]() is series:
            return previous[1]

        def forget(reference: weakref.ReferenceType[SeriesRecord]) -> None:
            with _generation_lock:
                current = _generations.get(identity)
                if current is not None and current[0] is reference:
                    _generations.pop(identity)

        token = uuid4().hex
        _generations[identity] = (weakref.ref(series, forget), token)
        return token


def _registered(series: SeriesRecord) -> None:
    try:
        current = series_registry.get(series.series_id, workspace_id=series.workspace_id)
    except HTTPException:
        current = None
    if current is not series:
        raise SegmentationValidationError("source-not-current", "The source series was removed or replaced.")


def _resolve_source(series: SeriesRecord, phase_id: str | None) -> SeriesRecord:
    _registered(series)
    if phase_id is not None and phase_id != series.series_id:
        try:
            phase = series_registry.get(phase_id, workspace_id=series.workspace_id)
        except HTTPException:
            phase = None
        if series.is_virtual or phase is None or not phase.is_virtual or phase.source_series_id != series.series_id:
            raise SegmentationValidationError("phase-mismatch", "The phase ID does not identify a phase of this source.")
        series = phase
    if phase_id is None and (series.is_virtual or any(
        candidate.is_virtual and candidate.source_series_id == series.series_id
        for candidate in series_registry.list_all(workspace_id=series.workspace_id)
    )):
        raise SegmentationValidationError("phase-required", "Select an explicit registered phase series ID.")
    if series.is_virtual:
        try:
            series_registry.get(series.source_series_id, workspace_id=series.workspace_id)
        except HTTPException as exc:
            raise SegmentationValidationError("source-not-current", "The phase parent is no longer registered.") from exc
    return series


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _file_stamp(path: Path) -> tuple[int, int, int, int]:
    try:
        stat = path.stat()
    except OSError as exc:
        raise SegmentationValidationError("source-unavailable", "An original source file is unavailable.") from exc
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def _file_content_key(instance: InstanceRecord, *, expected_stamp: tuple[int, int, int, int] | None = None) -> str:
    # Independently hash the source so a viewer cache entry cannot certify its own freshness.
    before = _file_stamp(instance.path)
    if expected_stamp is not None and before != expected_stamp:
        raise SegmentationValidationError("source-changed", "The source changed after its header was read.")
    try:
        digest = hashlib.sha256()
        with instance.path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise SegmentationValidationError("source-unavailable", "An original source file is unavailable.") from exc
    after = _file_stamp(instance.path)
    if before != after:
        raise SegmentationValidationError("source-changed", "The source changed while it was being read.")
    return f"{instance.sop_instance_uid or instance.path.resolve().as_posix()}::{after[0]}:{digest.hexdigest()}"


def _revision(series: SeriesRecord, phase_id: str | None, keys: list[tuple[str, str]]) -> str:
    _registered(series)
    parent_generation = None
    if series.is_virtual:
        try:
            parent = series_registry.get(series.source_series_id, workspace_id=series.workspace_id)
        except HTTPException as exc:
            raise SegmentationValidationError("source-not-current", "The phase parent was removed.") from exc
        parent_generation = _generation(parent)
    return hashlib.sha256(_json_bytes({
        # Manifest refresh recreates virtual records, but not their underlying source.
        "generation": parent_generation if series.is_virtual else _generation(series),
        "workspace": series.workspace_id, "series": series.series_id, "phase": phase_id,
        "series_uid": series.series_instance_uid, "study_uid": series.study_instance_uid,
        "modality": series.modality, "is_image": series.is_image_series,
        "phase_source": series.source_series_id, "phase_value": series.four_d_phase_sort_value,
        "instances": sorted(keys),
    })).hexdigest()


def _uid(dataset: Dataset, name: str) -> str:
    value = str(getattr(dataset, name, "") or "").strip()
    if not value:
        raise SegmentationValidationError("missing-reference", f"Source requires {name}.")
    if not UID(value).is_valid:
        raise SegmentationValidationError("invalid-reference", f"Source has an invalid {name}.")
    return value


def _numbers(dataset: Dataset, name: str, length: int) -> np.ndarray:
    value = getattr(dataset, name, None)
    if value is None:
        raise SegmentationValidationError("missing-geometry", f"Source requires native {name}.")
    try:
        numbers = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SegmentationValidationError("invalid-geometry", f"Source has an invalid {name}.") from exc
    if numbers.shape != (length,) or not np.all(np.isfinite(numbers)):
        raise SegmentationValidationError("invalid-geometry", f"Source requires {length} finite values for {name}.")
    return numbers


@dataclass(frozen=True)
class _Plane:
    instance: InstanceRecord
    header: Dataset
    frame: SourceFrame
    orientation: np.ndarray
    spacing: np.ndarray
    shape: tuple[int, int]
    calibration: tuple[float, float]
    file_stamp: tuple[int, int, int, int]


def _read_plane(instance: InstanceRecord, series: SeriesRecord, *, consider_derived=False) -> _Plane:
    stamp = _file_stamp(instance.path)
    try:
        header = pydicom.dcmread(instance.path, stop_before_pixels=True)
    except (OSError, pydicom.errors.InvalidDicomError) as exc:
        raise SegmentationValidationError("source-unavailable", "Cannot read an original DICOM header.") from exc
    if _file_stamp(instance.path) != stamp:
        raise SegmentationValidationError("source-changed", "The source changed while its header was being read.")
    if str(getattr(header, "Modality", "")).upper() != "CT":
        raise SegmentationValidationError("unsupported-modality", "Local AI requires calibrated CT in HU.")
    sop_class = _uid(header, "SOPClassUID")
    if sop_class != str(CTImageStorage):
        raise SegmentationValidationError("unsupported-sop-class", "Only classic single-frame CT Image Storage is supported.")
    if getattr(header, "NumberOfFrames", 1) != 1 or any(name in header for name in (
        "SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"
    )):
        raise SegmentationValidationError("unsupported-multiframe", "Multi-frame CT functional groups are not supported.")
    image_type_values = tuple(str(value).upper() for value in (getattr(header, "ImageType", None) or ()))
    image_type = set(image_type_values)
    multienergy = str(getattr(header, "MultienergyCTAcquisition", "")).strip().upper()
    derived_candidate = (consider_derived and image_type_values == ("DERIVED", "SECONDARY", "AXIAL")
                         and str(getattr(header, "RescaleType", "")).strip().upper() == "HU"
                         and ("MultienergyCTAcquisition" not in header or multienergy == "NO")
                         and str(getattr(header, "VolumetricProperties", "VOLUME")).strip().upper() == "VOLUME")
    if not derived_candidate and ("ORIGINAL" not in image_type or image_type & {"DERIVED", "LOCALIZER", "SCOUT"}
                                  or multienergy == "YES"):
        raise SegmentationValidationError("unsupported-derived-ct", "Only explicitly ORIGINAL CT, excluding localizers and multi-energy CT, is supported.")
    if "RescaleType" in header:
        if str(header.RescaleType).strip().upper() != "HU":
            raise SegmentationValidationError("non-hu", "Present RescaleType must explicitly specify HU.")
    # DICOM C.8.2 defines HU for this original, non-localizer, non-multienergy case.
    elif not (
        len(image_type_values) >= 3
        and image_type_values[0] == "ORIGINAL"
        and image_type_values[2].strip() not in ("", "LOCALIZER")
        and ("MultienergyCTAcquisition" not in header or multienergy == "NO")
    ):
        raise SegmentationValidationError("non-hu", "Absent RescaleType requires standards-defined original CT HU semantics.")
    try:
        slope, intercept = float(header.RescaleSlope), float(header.RescaleIntercept)
    except (AttributeError, TypeError, ValueError) as exc:
        raise SegmentationValidationError("invalid-calibration", "CT requires explicit rescale slope and intercept.") from exc
    if not np.isfinite(slope) or slope == 0 or not np.isfinite(intercept) or any(name in header for name in (
        "ModalityLUTSequence", "RealWorldValueMappingSequence"
    )):
        raise SegmentationValidationError("invalid-calibration", "Only finite, nonzero linear HU calibration is supported.")
    if getattr(header, "SamplesPerPixel", 0) != 1 or str(getattr(header, "PhotometricInterpretation", "")) not in (
        "MONOCHROME1", "MONOCHROME2"
    ):
        raise SegmentationValidationError("unsupported-pixels", "CT requires single-channel monochrome pixels.")
    try:
        shape = (int(header.Rows), int(header.Columns))
    except (AttributeError, TypeError, ValueError) as exc:
        raise SegmentationValidationError("invalid-dimensions", "CT requires valid Rows and Columns.") from exc
    if min(shape) <= 0:
        raise SegmentationValidationError("invalid-dimensions", "CT dimensions must be positive.")
    sop_instance = _uid(header, "SOPInstanceUID")
    if sop_instance != instance.sop_instance_uid:
        raise SegmentationValidationError("inconsistent-reference", "Registered and original SOP identities differ.")
    for name, expected in (("SeriesInstanceUID", series.series_instance_uid), ("StudyInstanceUID", series.study_instance_uid)):
        if _uid(header, name) != expected:
            raise SegmentationValidationError("inconsistent-reference", f"Source {name} differs from the registered series.")
    _uid(header, "FrameOfReferenceUID")
    orientation = _numbers(header, "ImageOrientationPatient", 6)
    first, second = orientation[:3], orientation[3:]
    if (abs(np.linalg.norm(first) - 1) > DIRECTION_ATOL or abs(np.linalg.norm(second) - 1) > DIRECTION_ATOL
            or abs(np.dot(first, second)) > DIRECTION_ATOL):
        raise SegmentationValidationError("non-orthogonal-grid", "Native CT direction cosines must be orthonormal.")
    spacing = _numbers(header, "PixelSpacing", 2)
    if np.any(spacing <= 0):
        raise SegmentationValidationError("invalid-geometry", "Native PixelSpacing must be positive.")
    position = _numbers(header, "ImagePositionPatient", 3)
    return _Plane(instance, header, SourceFrame(sop_class, sop_instance, None, tuple(position)),
                  orientation, spacing, shape, (slope, intercept), stamp)


def read_source_key(series: SeriesRecord, *, phase_id: str | None) -> SourceKey:
    """Read content identity only; this does not establish calibrated HU eligibility."""
    series = _resolve_source(series, phase_id)
    instances = tuple(series.instances)
    keys = [(str(instance.path), _file_content_key(instance)) for instance in instances]
    return SourceKey(series.workspace_id, series.series_id, phase_id, _revision(series, phase_id, keys))


def capture_source(series: SeriesRecord, *, phase_id: str | None) -> SourceSnapshot:
    """Own an immutable float32 HU copy and Float64 [i,j,k,1] -> LPS affine."""
    return _capture_source(series, phase_id=phase_id, verification_only=False)[0]


def verification_candidate(series: SeriesRecord) -> tuple[SourceSnapshot, str]:
    """Offline comparator input only: neither grants access nor changes server configuration."""
    snapshot, digest = _capture_source(series, phase_id=None, verification_only=True)
    assert digest is not None
    return snapshot, digest


def _capture_source(series: SeriesRecord, *, phase_id: str | None, verification_only: bool) -> tuple[SourceSnapshot, str | None]:
    series = _resolve_source(series, phase_id)
    if not series.is_image_series or str(series.modality).upper() != "CT":
        raise SegmentationValidationError("unsupported-modality", "Local AI requires a CT image series.")
    instances = tuple(series.instances)
    if len(instances) < 2:
        raise SegmentationValidationError("not-volume", "Local AI requires a volume with at least two CT slices.")
    # Keep both ownership paths alive before any header or pixel IO, including reloads.
    leases: list[UploadLease] = []
    for lease in (series.source_lease, *(instance.source_lease for instance in instances)):
        if lease is not None and not any(lease is existing for existing in leases):
            leases.append(lease)
    approvals = os.environ.get("DICOMVISION_VERIFIED_DERIVED_CT_SHA256", "").split(",")
    approvals = {s for token in approvals if len(s := token.strip()) == 64 and all(c in "0123456789abcdef" for c in s)}
    consider_derived = (verification_only or bool(approvals)) and not series.is_virtual and phase_id is None
    planes = [_read_plane(instance, series, consider_derived=consider_derived) for instance in instances]
    # Resolve the no-ID name fallback once per series, including long stacks.
    owner = series.source_patient_key
    if owner is None or any(dataset_patient_key(p.header) != owner for p in planes):
        raise SegmentationValidationError("inconsistent-reference", "Source patient identification differs from registration.")
    derived = [str(p.header.ImageType[0]).upper() == "DERIVED" for p in planes]
    if (verification_only or any(derived)) and not all(derived):
        raise SegmentationValidationError("unsupported-derived-ct", "Verification requires one uniform derived axial CT series.")
    voxel_count = sum(plane.shape[0] * plane.shape[1] for plane in planes)
    if voxel_count > MAX_SOURCE_VOXELS:
        raise SegmentationValidationError("source-voxel-limit", f"Source exceeds {MAX_SOURCE_VOXELS} voxels.")
    # Use a deterministic reference even when direction cosines differ by roundoff.
    first = min(planes, key=lambda plane: plane.frame.sop_instance_uid)
    frame_uid = _uid(first.header, "FrameOfReferenceUID")
    seen: set[tuple[str, int | None]] = set()
    for plane in planes:
        reference = (plane.frame.sop_instance_uid, plane.frame.frame_number)
        if reference in seen:
            raise SegmentationValidationError("duplicate-reference", "Source contains duplicate SOP/frame references.")
        seen.add(reference)
        if plane.shape != first.shape:
            raise SegmentationValidationError("inconsistent-dimensions", "Source slices have inconsistent dimensions.")
        if _uid(plane.header, "FrameOfReferenceUID") != frame_uid:
            raise SegmentationValidationError("inconsistent-reference", "Source slices have different frames of reference.")
        if not np.allclose(plane.orientation, first.orientation, atol=DIRECTION_ATOL, rtol=0) or not np.allclose(
            plane.spacing, first.spacing, atol=GEOMETRY_ATOL_MM, rtol=0
        ):
            raise SegmentationValidationError("inconsistent-geometry", "Source slices have inconsistent orientations or spacing.")
        i_error = (plane.orientation[:3] * plane.spacing[1] - first.orientation[:3] * first.spacing[1]) * (first.shape[1] - 1)
        j_error = (plane.orientation[3:] * plane.spacing[0] - first.orientation[3:] * first.spacing[0]) * (first.shape[0] - 1)
        if any(np.any(np.abs(error) > GEOMETRY_ATOL_MM) for error in (i_error, j_error, i_error + j_error)):
            raise SegmentationValidationError("inconsistent-geometry", "Source in-plane corners do not share a single native grid.")
    normal = np.cross(first.orientation[:3], first.orientation[3:])
    normal /= np.linalg.norm(normal)
    planes.sort(key=lambda plane: float(np.dot(plane.frame.position_lps, normal)))
    positions = np.asarray([plane.frame.position_lps for plane in planes], dtype=np.float64)
    projections = positions @ normal
    steps = np.diff(projections)
    if np.any(steps <= GEOMETRY_ATOL_MM):
        raise SegmentationValidationError("duplicate-position", "Source contains coincident slice positions; select one phase.")
    step = float((projections[-1] - projections[0]) / (len(planes) - 1))
    offsets = positions - positions[0]
    residual = offsets - (projections - projections[0])[:, None] * normal
    if np.any(np.abs(residual) > GEOMETRY_ATOL_MM):
        raise SegmentationValidationError("sheared-grid", "Sheared CT grids are not supported.")
    if not np.allclose(steps, step, atol=GEOMETRY_ATOL_MM, rtol=0) or not np.allclose(
        offsets, np.arange(len(planes))[:, None] * step * normal, atol=GEOMETRY_ATOL_MM, rtol=0
    ):
        raise SegmentationValidationError("irregular-spacing", "CT slice positions must form a regular native grid.")
    affine = np.eye(4, dtype=np.float64)
    affine[:3, 0] = first.orientation[:3] * first.spacing[1]
    affine[:3, 1] = first.orientation[3:] * first.spacing[0]
    affine[:3, 2] = normal * step
    affine[:3, 3] = positions[0]
    keys = [(str(plane.instance.path), _file_content_key(plane.instance, expected_stamp=plane.file_stamp)) for plane in planes]
    proof = None
    if all(derived):
        # Independent of upload path, registration id and file order, but binds every source file byte.
        # v1 did not require proof of millimetres for a reference with unspecified units.
        proof = hashlib.sha256(_json_bytes(["derived-axial-hu-ct-v2", sorted(key for _, key in keys)])).hexdigest()
        if not verification_only and proof not in approvals:
            raise SegmentationValidationError("unsupported-derived-ct", "This specific derived CT has not been verified locally.")
    revision = _revision(series, phase_id, keys)
    frames = tuple(plane.frame for plane in planes)
    digest = hashlib.sha256(_json_bytes({
        "schema": 1, "dtype": "<f4", "shape_zyx": [len(planes), *first.shape],
        "ijk_to_lps": affine.tolist(), "frame_of_reference_uid": frame_uid,
        "series_uid": series.series_instance_uid, "study_uid": series.study_instance_uid,
        "frames": [[frame.sop_class_uid, frame.sop_instance_uid, frame.frame_number, frame.position_lps]
                   for frame in frames],
        "calibration": [plane.calibration for plane in planes],
    }))
    if series.patient_id_scope:
        digest.update(_json_bytes(series.qualified_patient_key))
    volume = np.empty((len(planes), *first.shape), dtype=np.float32)
    padding_ranges = []
    stored_padding_planes = {}
    for k, (plane, (_, content_key)) in enumerate(zip(planes, keys)):
        padding = None
        if 'PixelPaddingValue' in plane.header:
            slope, intercept = plane.calibration
            try:
                endpoints = np.asarray((
                    plane.header.PixelPaddingValue,
                    getattr(plane.header, 'PixelPaddingRangeLimit', plane.header.PixelPaddingValue)), dtype=np.float64)
                calibrated = (endpoints * slope + intercept).astype(np.float32)
                padding = tuple(sorted(float(value) for value in calibrated))
            except (TypeError, ValueError, OverflowError) as exc:
                raise SegmentationValidationError('invalid-padding', 'Invalid source padding range.') from exc
            if not np.isfinite(padding).all():
                raise SegmentationValidationError('invalid-padding', 'Invalid source padding range.')
        padding_ranges.append(padding)
        try:
            # A same-size, same-mtime rewrite is indistinguishable to the original
            # registration's clients. Keep their last displayed revision authoritative
            # until the viewer refreshes, the series is reimported, or its cache is cleared.
            stamp = plane.instance.registered_stamp
            if stamp is not None and plane.file_stamp[:2] == (stamp.size, stamp.mtime_ns):
                registered_key = dicom_cache.registered_content_key(
                    plane.instance.sop_instance_uid, plane.instance.path, stamp,
                )
                if registered_key is not None and registered_key != content_key:
                    raise SegmentationValidationError("source-changed", "The registered source changed; reload the series.")
            if dicom_cache.build_instance_content_key(plane.instance.sop_instance_uid, plane.instance.path) != content_key:
                raise SegmentationValidationError("source-changed", "Cached source identity is stale; reload the source cache.")
            cached = dicom_cache.get(plane.instance.sop_instance_uid, plane.instance.path)
        except (OSError, HTTPException) as exc:
            raise SegmentationValidationError("source-unavailable", "Cannot decode original CT source pixels.") from exc
        pixels = cached.source_pixels  # Already modality transformed. Never rescale again.
        if pixels.ndim != 2 or pixels.shape != first.shape:
            raise SegmentationValidationError("inconsistent-dimensions", "Decoded source dimensions differ from native headers.")
        if not np.all(np.isfinite(pixels)):
            raise SegmentationValidationError("nonfinite-pixels", "Source HU pixels must all be finite.")
        if padding is not None and cached.padding_mask is not None:
            from_hu = (pixels >= padding[0]) & (pixels <= padding[1])
            if not np.array_equal(from_hu, cached.padding_mask):
                stored_padding_planes[k] = np.packbits(cached.padding_mask, axis=1).tobytes()
        volume[k] = pixels
        digest.update(np.asarray(volume[k], dtype="<f4").tobytes(order="C"))
    current_keys = [(str(instance.path), _file_content_key(instance)) for instance in tuple(series.instances)]
    if _revision(series, phase_id, current_keys) != revision:
        raise SegmentationValidationError("source-changed", "Source changed during snapshot capture.")
    digest.update(_json_bytes(padding_ranges))
    if stored_padding_planes:
        digest.update(b"stored-padding-v1")
        for k, packed in sorted(stored_padding_planes.items()):
            digest.update(k.to_bytes(8, "little"))
            digest.update(packed)
    fingerprint = digest.hexdigest()
    digest.update(_json_bytes(["mask-source-v2", owner]))
    return SourceSnapshot(SourceKey(series.workspace_id, series.series_id, phase_id, revision),
                          fingerprint, volume, affine, frame_uid, frames, tuple(leases),
                          tuple(padding_ranges), stored_padding_planes, archive_fingerprint=digest.hexdigest()), proof


def assert_source_current(snapshot: SourceSnapshot, series: SeriesRecord) -> None:
    """Recheck registration/generation/content without allocating another volume.

    The eventual apply transaction must hold its own ownership/revision guard;
    this check cannot reserve the registry against a later concurrent mutation.
    """
    try:
        source = _resolve_source(series, snapshot.key.phase_id)
        if source.workspace_id != snapshot.key.workspace_id or source.series_id != snapshot.key.series_id:
            raise SegmentationValidationError("source-not-current", "The snapshot belongs to another source or workspace.")
        keys = [(str(instance.path), _file_content_key(instance)) for instance in tuple(source.instances)]
        if _revision(source, snapshot.key.phase_id, keys) != snapshot.key.data_revision:
            raise SegmentationValidationError("source-not-current", "Source data or registration changed after capture.")
    except SegmentationValidationError as exc:
        raise SegmentationValidationError("source-not-current", "The captured source can no longer receive results.") from exc
