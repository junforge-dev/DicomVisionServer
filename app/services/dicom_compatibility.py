from dataclasses import dataclass

import numpy as np
from isotome_core.dicom_grid import get_standardized_axis_mapping, standardized_stack_affine
from isotome_core.pet_grid import plan_pet_grid
from pydicom.uid import HTJ2K

from app.core.patient_identity import is_linkable_patient_id
from app.models.viewer import InstanceRecord, SeriesRecord

from app.schemas.dicom import DicomCompatibilityIssue, DicomCompatibilitySeverity, SeriesViewCapability


MISSING_SOP_VOLUME_REASON = "Volume reconstruction requires a SOPInstanceUID on every slice."


@dataclass(frozen=True)
class SeriesVolumeCompatibility:
    supported: bool
    blocked_code: str | None = None
    blocked_reason: str | None = None

    def to_view_capability(self) -> SeriesViewCapability:
        return SeriesViewCapability(
            supported=self.supported,
            blockedCode=self.blocked_code,
            blockedReason=self.blocked_reason,
        )


def _finite_vector(value: object, length: int) -> np.ndarray | None:
    if value is None:
        return None
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if vector.shape != (length,) or not bool(np.all(np.isfinite(vector))):
        return None
    return vector.copy()


def _normalized_orientation(value: object) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    orientation = _finite_vector(value, 6)
    if orientation is None:
        return None
    row = orientation[:3]
    column = orientation[3:]
    row_norm = float(np.linalg.norm(row))
    column_norm = float(np.linalg.norm(column))
    if not np.isclose(row_norm, 1.0, atol=1e-4) or not np.isclose(column_norm, 1.0, atol=1e-4):
        return None
    row /= row_norm
    column /= column_norm
    if abs(float(np.dot(row, column))) > 1e-4:
        return None
    normal = np.cross(row, column)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-6:
        return None
    return row, column, normal / normal_norm


def _normalized_pixel_spacing(value: object) -> np.ndarray | None:
    spacing = _finite_vector(value, 2)
    if spacing is None or bool(np.any(spacing <= 0.0)):
        return None
    return np.abs(spacing)


def interleaved_unclassified_slice(instances: list[InstanceRecord], candidates: list[InstanceRecord]) -> bool:
    """A separately readable plane must not turn two gaps into an apparently regular volume."""
    if len(instances) < 2 or not candidates:
        return False
    first = instances[0]
    axes = _normalized_orientation(first.image_orientation_patient)
    spacing = _normalized_pixel_spacing(first.pixel_spacing)
    if axes is None or spacing is None:
        return False  # The ordinary geometry checks handle this case.
    xyz = [_finite_vector(instance.image_position_patient, 3) for instance in instances]
    if any(p is None for p in xyz):
        return False
    normal = axes[2]
    points = np.asarray(xyz)
    points = points[np.argsort(points @ normal)]
    levels = points @ normal
    for item in candidates:
        if (item.sop_class_uid != first.sop_class_uid
                or item.frame_of_reference_uid != first.frame_of_reference_uid
                or (item.rows, item.columns) != (first.rows, first.columns)):
            continue
        position = _finite_vector(item.image_position_patient, 3)
        orientation = _normalized_orientation(item.image_orientation_patient)
        pitch = _normalized_pixel_spacing(item.pixel_spacing)
        if (position is None or orientation is None or pitch is None
                or not np.allclose(orientation, axes, atol=1e-5, rtol=1e-4)
                or not np.allclose(pitch, spacing, atol=1e-5, rtol=1e-4)):
            continue
        at = float(position @ normal)
        right = int(np.searchsorted(levels, at))
        if right == 0 or right == len(levels):
            continue
        left = right - 1
        if min(at - levels[left], levels[right] - at) <= 1e-3:
            continue
        # Interpolate all three coordinates to account for a uniform gantry tilt.
        t = (at - levels[left]) / (levels[right] - levels[left])
        if np.linalg.norm(position - ((1 - t) * points[left] + t * points[right])) <= 0.1:
            return True
    return False


def get_instances_volume_compatibility(instances: list[InstanceRecord], *, modality: str | None = "") -> SeriesVolumeCompatibility:
    if any(not instance.sop_instance_uid for instance in instances):
        return SeriesVolumeCompatibility(False, "missing-sop-instance-uid", MISSING_SOP_VOLUME_REASON)
    if any(item.has_unclassified_slice for item in instances):
        return SeriesVolumeCompatibility(False, "unclassified-slice",
            "A matching position between these slices has no Modality. Verify the source or use the native 2D view.")
    mr_error = next((item.mr_image_error for item in instances if item.mr_image_error), None)
    if mr_error:
        return SeriesVolumeCompatibility(False, "unsupported-mr-pixels", mr_error)
    if any(item.mr_localizer for item in instances):
        return SeriesVolumeCompatibility(False, "mr-localizer", "MR localizer images cannot be reconstructed as a volume.")
    signatures = {item.mr_volume_signature for item in instances if item.mr_volume_signature is not None}
    if len(signatures) > 1:
        return SeriesVolumeCompatibility(False, "mixed-mr-acquisition",
            "MR slices have different echo, timing, diffusion, component, or reference-space metadata. Select a homogeneous acquisition before MPR or 3D.")
    if any(instance.requires_frame_decoding for instance in instances):
        return SeriesVolumeCompatibility(
            supported=False,
            blocked_code="multiframe-unsupported",
            blocked_reason="Enhanced or multi-frame DICOM is not supported yet.",
        )
    calibrations = {item.scalar_calibration for item in instances if item.scalar_calibration is not None}
    if any(not calibration.valid for calibration in calibrations):
        return SeriesVolumeCompatibility(False, "invalid-scalar-calibration",
            "Pixel calibration is incomplete or invalid. Use the 2D view to inspect stored values.")
    if len(calibrations) > 1:
        return SeriesVolumeCompatibility(False, "mixed-scalar-units",
            "The slices have different or missing intensity units. Use the 2D view to inspect individual images.")
    if any(item.ct_hu_supported is False for item in instances):
        return SeriesVolumeCompatibility(False, "non-hu-ct",
            "CT reconstruction requires every slice to contain calibrated HU grayscale pixels. Use the 2D view for derived images.")
    if len(instances) <= 1:
        return SeriesVolumeCompatibility(
            supported=False,
            blocked_code="insufficient-slices",
            blocked_reason="MPR, 3D, and 4D require at least two image slices.",
        )

    if any((item.samples_per_pixel or 1) != 1 or
           (item.photometric_interpretation or "").upper() not in {"", "MONOCHROME1", "MONOCHROME2"}
           for item in instances):
        return SeriesVolumeCompatibility(False, "non-scalar-volume",
            "Volume reconstruction requires scalar monochrome slices. Use Stack or Montage for color images.")

    dimensions = {(instance.rows, instance.columns) for instance in instances}
    if any(
        not isinstance(instance.rows, int)
        or isinstance(instance.rows, bool)
        or instance.rows <= 0
        or not isinstance(instance.columns, int)
        or isinstance(instance.columns, bool)
        or instance.columns <= 0
        for instance in instances
    ):
        return SeriesVolumeCompatibility(
            supported=False,
            blocked_code="missing-image-size",
            blocked_reason="MPR, 3D, and 4D require valid Rows and Columns on every slice.",
        )
    if len(dimensions) > 1:
        return SeriesVolumeCompatibility(
            supported=False,
            blocked_code="mixed-image-size",
            blocked_reason="The series contains slices with different Rows or Columns values.",
        )

    pixel_spacings = [_normalized_pixel_spacing(instance.pixel_spacing) for instance in instances]
    if any(spacing is None for spacing in pixel_spacings):
        return SeriesVolumeCompatibility(
            supported=False,
            blocked_code="missing-pixel-spacing",
            blocked_reason="MPR, 3D, and 4D require valid PixelSpacing on every slice.",
        )
    reference_spacing = pixel_spacings[0]
    assert reference_spacing is not None
    if any(
        spacing is not None
        and not bool(np.allclose(spacing, reference_spacing, rtol=1e-3, atol=1e-4))
        for spacing in pixel_spacings[1:]
    ):
        return SeriesVolumeCompatibility(
            supported=False,
            blocked_code="mixed-pixel-spacing",
            blocked_reason="The series contains inconsistent PixelSpacing values and requires resampling before volume display.",
        )

    if any(instance.image_orientation_patient is None or instance.image_position_patient is None for instance in instances):
        return SeriesVolumeCompatibility(
            supported=False,
            blocked_code="missing-spatial-geometry",
            blocked_reason="MPR, 3D, and fusion require ImageOrientationPatient and ImagePositionPatient on every slice.",
        )

    reference_axes = _normalized_orientation(instances[0].image_orientation_patient)
    if reference_axes is None:
        return SeriesVolumeCompatibility(
            supported=False,
            blocked_code="invalid-slice-orientation",
            blocked_reason="The series contains an invalid slice orientation.",
        )
    reference_row, reference_column, reference_normal = reference_axes

    reference = instances[0]
    # Even a small angular or spacing change can displace a distant pixel by
    # millimetres. Compare all in-plane corners in physical coordinates.
    ref_col_extent = reference_row * reference_spacing[1] * (reference.columns - 1)
    ref_row_extent = reference_column * reference_spacing[0] * (reference.rows - 1)
    # Geometry-only callers omit modality. A registered series with an
    # explicitly unknown modality must remain readable without assuming CT/PT.
    if modality is None:
        return SeriesVolumeCompatibility(False, "missing-modality",
            "Modality is missing. Use the native 2D stack instead of a volume view.")
    pet = modality.upper() in {"PET", "PT"}
    positions = []
    for instance, pixel_spacing in zip(instances, pixel_spacings):
        axes = _normalized_orientation(instance.image_orientation_patient)
        position = _finite_vector(instance.image_position_patient, 3)
        if axes is None or position is None:
            return SeriesVolumeCompatibility(
                supported=False,
                blocked_code="invalid-spatial-geometry",
                blocked_reason="The series contains invalid orientation or position coordinates.",
            )
        row, column, normal = axes
        if pet and (not np.allclose(instance.image_orientation_patient, reference.image_orientation_patient,
                                    rtol=1e-4, atol=1e-5) or not np.allclose(pixel_spacing, reference_spacing,
                                                                           rtol=1e-4, atol=1e-5)):
            return SeriesVolumeCompatibility(False, "mixed-pet-plane-geometry",
                "PET reconstruction requires parallel source planes with consistent in-plane sampling.")
        col_error = row * pixel_spacing[1] * (instance.columns - 1) - ref_col_extent
        row_error = column * pixel_spacing[0] * (instance.rows - 1) - ref_row_extent
        if (
            max(np.linalg.norm(delta) for delta in (col_error, row_error, col_error + row_error)) > 0.1
            or float(np.dot(row, reference_row)) < 0.999
            or float(np.dot(column, reference_column)) < 0.999
            or float(np.dot(normal, reference_normal)) < 0.999
        ):
            return SeriesVolumeCompatibility(
                supported=False,
                blocked_code="mixed-slice-orientations",
                blocked_reason="The series contains mixed in-plane or slice orientations and requires resampling before volume display.",
            )
        positions.append(position)

    if pet:
        units = {instance.pet_quantification.source_units for instance in instances
                 if instance.pet_quantification is not None}
        if len(units) > 1:
            return SeriesVolumeCompatibility(False, "mixed-pet-source-units",
                "PET reconstruction requires the same source units on all frames.")
        try:
            plan = plan_pet_grid(reference.image_orientation_patient, positions)
        except ValueError:
            return SeriesVolumeCompatibility(False, "irregular-pet-grid",
                "PET source positions exceed the supported parallel-plane spacing or alignment tolerance.")
        frames = {item.frame_of_reference_uid for item in instances}
        if len(frames) != 1 or (plan.requires_resampling and not reference.frame_of_reference_uid):
            return SeriesVolumeCompatibility(False, "mixed-pet-reference",
                "PET resampling requires a common frame of reference.")
        return SeriesVolumeCompatibility(supported=True)

    if len({item.frame_of_reference_uid for item in instances}) > 1:
        return SeriesVolumeCompatibility(False, "mixed-frame-of-reference",
            "Volume reconstruction requires slices in a common frame of reference.")

    ordered = np.asarray(positions)
    ordered = ordered[np.argsort(ordered @ reference_normal)]
    projections = ordered @ reference_normal
    spacing = np.diff(projections)
    if spacing.size and bool(np.any(spacing <= 1e-3)):
        return SeriesVolumeCompatibility(
            supported=False,
            blocked_code="duplicate-slice-positions",
            blocked_reason="The series contains duplicate slice positions.",
        )
    if spacing.size > 1:
        median_spacing = float(np.median(spacing))
        tolerance = max(0.1, median_spacing * 0.05)
        if bool(np.any(np.abs(spacing - median_spacing) > tolerance)):
            return SeriesVolumeCompatibility(
                supported=False,
                blocked_code="irregular-slice-spacing",
                blocked_reason="The series contains irregular slice spacing and requires resampling before volume display.",
            )
    # Keep capabilities, volume transfer and numeric MPR on the same affine.
    # A constant lateral step is a representable gantry shear. Intermediate
    # IPPs must lie on the line between the first and last slice origins.
    mapping = get_standardized_axis_mapping(np.concatenate((reference_row, reference_column)))
    native_shape = (len(ordered), reference.rows, reference.columns)
    if mapping is None or standardized_stack_affine(mapping, ordered, tuple(reference_spacing), native_shape, 0.) is None:
        step = (projections[-1] - projections[0]) / (len(ordered) - 1)
        expected = projections[0] + np.arange(len(ordered)) * step
        if np.max(np.abs(projections - expected)) > max(0.1, 0.05 * step):
            return SeriesVolumeCompatibility(False, "irregular-slice-spacing",
                "The series contains irregular slice spacing and requires resampling before volume display.")
        return SeriesVolumeCompatibility(False, "non-affine-slice-positions",
            "The slice positions do not form one affine grid. Use the native stack or resample before volume display.")
    return SeriesVolumeCompatibility(supported=True)


def get_series_volume_compatibility(series: SeriesRecord) -> SeriesVolumeCompatibility:
    # The desktop registry can retain a mixture of old and newly selected slices.
    # A placeholder number cannot reconcile conflicting names on those slices.
    if len(series.registered_names) > 1 and not is_linkable_patient_id(series.patient_id):
        return SeriesVolumeCompatibility(
            False, "conflicting-patient-names",
            "Patient names differ without a usable patient ID. Inspect the individual source images in 2D.",
        )
    return get_instances_volume_compatibility(series.instances, modality=series.modality or None)


def get_series_volume_block_reason(series: SeriesRecord) -> str | None:
    return get_series_volume_compatibility(series).blocked_reason


def build_series_view_capabilities(series: SeriesRecord) -> dict[str, SeriesViewCapability]:
    multiframe_reason = (
        "Enhanced or multi-frame DICOM is not supported yet."
        if any(instance.requires_frame_decoding for instance in series.instances)
        else None
    )
    volume_capability = get_series_volume_compatibility(series).to_view_capability()
    mr_error = next((item.mr_image_error for item in series.instances if item.mr_image_error), None)
    stack_reason = multiframe_reason or mr_error
    stack_code = "multiframe-unsupported" if multiframe_reason else "unsupported-mr-pixels" if mr_error else None
    return {
        "stack": SeriesViewCapability(
            supported=stack_reason is None,
            blockedCode=stack_code,
            blockedReason=stack_reason,
        ),
        "montage": SeriesViewCapability(
            supported=stack_reason is None,
            blockedCode=stack_code,
            blockedReason=stack_reason,
        ),
        "mpr": volume_capability.model_copy(),
        "3d": volume_capability.model_copy(),
        "fusion": volume_capability.model_copy(),
        "4d": SeriesViewCapability(
            supported=False,
            blockedCode="not-four-d-series",
            blockedReason="The series does not contain at least two detectable 4D phases.",
        ),
    }


def build_dicom_compatibility_issues(series: SeriesRecord) -> list[DicomCompatibilityIssue]:
    instances = series.instances
    if not instances:
        return []

    total_count = len(instances)
    issues: list[DicomCompatibilityIssue] = []

    def add_issue(
        code: str,
        severity: DicomCompatibilitySeverity,
        title: str,
        detail: str,
        affected_instances: int,
    ) -> None:
        if affected_instances <= 0:
            return
        issues.append(
            DicomCompatibilityIssue(
                code=code,
                severity=severity,
                title=title,
                detail=detail,
                affectedInstances=affected_instances,
            )
        )

    invalid_size_count = sum(
        1
        for instance in instances
        if _safe_positive_int(instance.rows) is None or _safe_positive_int(instance.columns) is None
    )
    add_issue(
        "missing-image-size",
        "error",
        "Missing image dimensions",
        "Rows or Columns are absent or invalid; this series may fail to display.",
        invalid_size_count,
    )

    dimensions = {
        (
            _safe_positive_int(instance.rows),
            _safe_positive_int(instance.columns),
        )
        for instance in instances
        if _safe_positive_int(instance.rows) is not None and _safe_positive_int(instance.columns) is not None
    }
    if len(dimensions) > 1:
        add_issue(
            "mixed-image-size",
            "warning",
            "Mixed image dimensions",
            "Instances in this series use different Rows/Columns values; stack and MPR geometry may be inconsistent.",
            total_count,
        )

    # A PACS can decompress an instance before sending it. The history flag
    # survives that change of transfer syntax (DICOM PS3.3 C.7.6.1.1.5).
    add_issue(
        "lossy-compression-history",
        "warning",
        "Lossy compression recorded",
        "DICOM (0028,2110) is 01. This history remains even after decompression or lossless recompression.",
        sum(instance.has_lossy_compression_history for instance in instances),
    )
    add_issue(
        "htj2k-lossy-possible",
        "warning",
        "HTJ2K may use lossy compression",
        "This transfer syntax allows lossless or lossy compression. Check the source compression history.",
        sum(
            instance.transfer_syntax_uid == HTJ2K and not instance.has_lossy_compression_history
            for instance in instances
        ),
    )
    compressed_instances = [
        instance for instance in instances
        if instance.transfer_syntax_is_compressed and instance.transfer_syntax_uid != HTJ2K
    ]
    if compressed_instances:
        transfer_names = sorted(
            {
                instance.transfer_syntax_name or instance.transfer_syntax_uid or "compressed transfer syntax"
                for instance in compressed_instances
            }
        )
        add_issue(
            "compressed-transfer-syntax",
            "warning",
            "Compressed transfer syntax",
            f"Pixel decoding depends on installed DICOM codecs: {', '.join(transfer_names[:3])}.",
            len(compressed_instances),
        )

    missing_transfer_syntax_count = sum(1 for instance in instances if not instance.transfer_syntax_uid)
    add_issue(
        "missing-transfer-syntax",
        "warning",
        "Missing transfer syntax",
        "File meta TransferSyntaxUID is missing; decoding behavior may vary by reader.",
        missing_transfer_syntax_count,
    )

    unsupported_photometric_instances = [
        instance
        for instance in instances
        if (
            instance.photometric_interpretation
            and instance.photometric_interpretation.upper() not in {"MONOCHROME1", "MONOCHROME2"}
        )
        or (instance.samples_per_pixel is not None and instance.samples_per_pixel > 1)
    ]
    if unsupported_photometric_instances:
        photometric_values = sorted(
            {
                instance.photometric_interpretation or f"{instance.samples_per_pixel} samples per pixel"
                for instance in unsupported_photometric_instances
            }
        )
        add_issue(
            "unsupported-photometric",
            "warning",
            "Non-monochrome pixel data",
            f"The viewer is optimized for MONOCHROME images; found {', '.join(photometric_values[:3])}.",
            len(unsupported_photometric_instances),
        )

    multi_frame_instances = [
        instance for instance in instances if instance.requires_frame_decoding
    ]
    add_issue(
        "multiframe-unsupported",
        "error",
        "Unsupported multi-frame instances",
        "Enhanced and multi-frame instances are blocked until per-frame functional groups are supported.",
        len(multi_frame_instances),
    )

    missing_spacing_count = sum(
        1 for instance in instances if instance.pixel_spacing is None and instance.imager_pixel_spacing is None
    )
    add_issue(
        "missing-pixel-spacing",
        "warning",
        "Missing pixel spacing",
        "Distance measurements may fall back to pixel units because PixelSpacing/ImagerPixelSpacing is unavailable.",
        missing_spacing_count,
    )

    if total_count > 1:
        missing_geometry_count = sum(
            1
            for instance in instances
            if not instance.has_image_orientation_patient or not instance.has_image_position_patient
        )
        add_issue(
            "missing-spatial-geometry",
            "warning",
            "Missing spatial geometry",
            "ImageOrientationPatient or ImagePositionPatient is missing; stack order, MPR, and 3D geometry may be approximate.",
            missing_geometry_count,
        )

        volume_block_reason = get_series_volume_block_reason(series)
        if volume_block_reason and not missing_geometry_count and not multi_frame_instances:
            add_issue(
                "unsupported-volume-geometry",
                "error",
                "Unsupported volume geometry",
                volume_block_reason,
                total_count,
            )

    modality = (series.modality or "").upper()
    if modality in {"CT", "PT", "PET"}:
        missing_rescale_count = sum(
            1 for instance in instances if not instance.has_rescale_slope or not instance.has_rescale_intercept
        )
        add_issue(
            "missing-rescale",
            "warning",
            "Missing rescale metadata",
            "RescaleSlope or RescaleIntercept is missing; quantitative pixel values may remain in stored units.",
            missing_rescale_count,
        )

    return issues


def _safe_positive_int(value) -> int | None:
    try:
        resolved = int(float(str(value).strip()))
    except (OverflowError, TypeError, ValueError):
        return None
    return resolved if resolved > 0 else None
