"""Patient-space evidence for PET resampled onto the standardized CT grid."""

from dataclasses import dataclass

import numpy as np
from fastapi import HTTPException
from isotome_core.dicom_grid import get_standardized_axis_mapping, standardized_stack_affine
from isotome_core.pet_grid import plan_pet_grid
from pydicom.dataset import Dataset
from pydicom.uid import PositronEmissionTomographyImageStorage

from app.core.patient_identity import is_linkable_uid
from app.models.viewer import InstanceRecord, SeriesRecord
from app.services.mpr.geometry import VolumeGeometry
from app.services.series_references import has_volume_reference


def invalid_grid() -> HTTPException:
    return HTTPException(422, detail={
        "code": "fusion-registration-geometry",
        "message": "Cannot verify the registration grid and source frames. Check the originals or save a .br file.",
    })


@dataclass(frozen=True)
class SourceGrid:
    frame_uid: str
    normal: np.ndarray
    offsets: np.ndarray
    instances: tuple[InstanceRecord, ...]
    references: tuple[Dataset, ...]

    def support(self, plane) -> slice:
        """Bound the source planes needed by a linear reslice, including nonuniform PET."""
        height, width = plane.output_shape
        middle = float(self.normal @ plane.center_world)
        radius = (
            abs(float(self.normal @ plane.row_world)) * (height - 1) * plane.pixel_spacing_row_mm
            + abs(float(self.normal @ plane.col_world)) * (width - 1) * plane.pixel_spacing_col_mm
        ) / 2
        # The sampled PET stack may itself be interpolated from nonuniform source
        # positions. Bound its two bracketing planes before mapping to the originals.
        spacing = (self.offsets[-1] - self.offsets[0]) / (len(self.offsets) - 1)
        lo = np.floor((middle - radius - self.offsets[0]) / spacing + 1e-7)
        hi = np.ceil((middle + radius - self.offsets[0]) / spacing - 1e-7)
        if hi < 0 or lo >= len(self.offsets):
            return slice(0, 0)
        start = self.offsets[0] + max(0, lo) * spacing
        end = self.offsets[0] + min(len(self.offsets) - 1, hi) * spacing
        left = np.searchsorted(self.offsets, start + 1e-7, side="right") - 1
        right = np.searchsorted(self.offsets, end - 1e-7, side="left") + 1
        return slice(max(0, left), min(right, len(self.offsets)))


@dataclass(frozen=True)
class RegistrationGrid:
    ct: SourceGrid
    pet: SourceGrid
    step: float
    depth: int


def require_export_frame(series: SeriesRecord) -> str:
    frame = series.instances[0].frame_of_reference_uid if series.instances else None
    if not (has_volume_reference(series, frame) and is_linkable_uid(series.study_instance_uid)
            and is_linkable_uid(series.series_instance_uid)):
        raise invalid_grid()
    return str(frame)


def _source_grid(series: SeriesRecord, geometry: VolumeGeometry, *, pet: bool) -> SourceGrid:
    items = series.instances
    if len(items) < 2 or not geometry.patient_referenced:
        raise invalid_grid()
    first = items[0]
    frame = require_export_frame(series)
    if (len({item.sop_instance_uid for item in items}) != len(items)
            or any(not is_linkable_uid(item.sop_instance_uid) or not is_linkable_uid(item.sop_class_uid)
                   or item.requires_frame_decoding
                   or (item.media_storage_sop_instance_uid and item.media_storage_sop_instance_uid != item.sop_instance_uid)
                   or (pet and item.sop_class_uid != PositronEmissionTomographyImageStorage)
                   or item.rows != first.rows or item.columns != first.columns
                   or not item.image_position_patient or not item.image_orientation_patient or not item.pixel_spacing
                   for item in items)):
        raise invalid_grid()
    iop = np.array([item.image_orientation_patient for item in items], dtype=np.float64)
    positions = np.array([item.image_position_patient for item in items], dtype=np.float64)
    spacing = np.array([item.pixel_spacing for item in items], dtype=np.float64)
    mapping = get_standardized_axis_mapping(iop[0])
    if (mapping is None or not np.isfinite(positions).all() or not np.isfinite(spacing).all()
            or not first.rows or not first.columns or np.min(spacing) <= 0
            or not np.allclose(iop, iop[0], atol=1e-5, rtol=0)
            or not np.allclose(spacing, spacing[0], atol=1e-5, rtol=0)
            or not np.allclose(np.linalg.norm(iop.reshape(-1, 3), axis=1), 1., atol=1e-4, rtol=0)):
        raise invalid_grid()
    normal = mapping.slice_direction
    order = np.argsort(positions @ normal)
    ordered = positions[order]
    if pet:
        try:
            plan = plan_pet_grid(iop[0], positions)
        except ValueError:
            raise invalid_grid() from None
        regular = np.asarray(plan.origin_patient) + plan.target_distances_mm[:, None] * normal
    else:
        regular = ordered
    native_shape = (len(items), first.rows, first.columns)
    affine = standardized_stack_affine(mapping, regular, tuple(spacing[0]), native_shape, 0.)
    if (affine is None or not np.allclose(affine, geometry.ijk_to_world, atol=1e-5, rtol=0)
            or geometry.shape_ijk != tuple(native_shape[i] for i in mapping.transpose_order)):
        raise invalid_grid()
    if not pet:
        # The registration renderer uses orthonormal planes. Never silently
        # substitute those axes for a sheared or irregular target.
        axes = affine[:3, :3]
        unit = axes / np.linalg.norm(axes, axis=0)
        expected = np.linspace(ordered[0], ordered[-1], len(ordered))
        if (not np.allclose(unit.T @ unit, np.eye(3), atol=1e-5, rtol=0)
                or not np.allclose(ordered, expected, atol=1e-3, rtol=0)):
            raise invalid_grid()
    instances = tuple(items[i] for i in order)
    references = []
    for item in instances:
        ref = Dataset()
        ref.ReferencedSOPClassUID = item.sop_class_uid
        ref.ReferencedSOPInstanceUID = item.sop_instance_uid
        references.append(ref)
    return SourceGrid(str(frame), normal, ordered @ normal, instances, tuple(references))


def registration_grid(context, *, confirmed: bool) -> RegistrationGrid:
    ct = _source_grid(context.ct_series, context.ct_geometry, pet=False)
    pet = _source_grid(context.pet_series, context.pet_geometry, pet=True)
    if (context.ct_geometry.shape_ijk != tuple(context.ct_volume.shape)
            or context.pet_geometry.shape_ijk != tuple(context.pet_display.volume.shape)
            or {i.sop_instance_uid for i in ct.instances}.intersection(i.sop_instance_uid for i in pet.instances)):
        raise invalid_grid()
    if ct.frame_uid != pet.frame_uid and not confirmed:
        raise HTTPException(422, detail={
            "code": "fusion-registration-confirmation-required",
            "message": "CT and PET use different frames. Confirm the displayed registration before exporting.",
        })
    return RegistrationGrid(ct, pet, float(np.linalg.norm(context.ct_geometry.ijk_to_world[:3, 0])),
                            int(context.ct_volume.shape[0]))
