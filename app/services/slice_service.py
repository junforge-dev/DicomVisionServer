"""Unwindowed planes and source-patient geometry for local display clients."""

from __future__ import annotations

import hashlib
import json
import struct
from copy import deepcopy
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from fastapi import HTTPException

from app.schemas.slice import SliceFrameHeader, SliceGeometry, SliceLayer, SliceRequest, frame_geometry
from app.services.dicom_geometry import stack_patient_axes
from app.services.mpr import reslice_plane
from app.services.mr_display import active_voi_function, scalar_unit, without_padding as _without_padding
from app.services.mpr.planes import plane_image_point_to_world
from app.services.pet_sampling import sampling_bounds
from app.services.series_registry import series_registry
from app.services.series_references import current_presentation_states, has_image_reference, has_volume_reference
from app.services.view_reanchor import require_current_snapshot
from app.services.viewer_fusion import (
    FUSION_PANE_CT_AXIAL, FUSION_PANE_PET_AXIAL, FUSION_PANE_OVERLAY_AXIAL,
    FUSION_PANE_PET_CORONAL_MIP, build_fusion_axial_display_plane,
    transform_pet_sampling_plane, _mip_source_projection,
    _map_plane_center_to_volume_axis_index, pet_reference_label,
)

if TYPE_CHECKING:
    from app.models.viewer import PresentationMeasurementRecord, ViewRecord
    from app.services.viewer_service import ViewerService


@dataclass(frozen=True)
class NumericSlice:
    header: SliceFrameHeader
    pixels: bytes
    # HTTP encoding may outlive the sampled source. Not part of the serialized header.
    source_revision: int | None = field(default=None, repr=False, compare=False, kw_only=True)

    def http_bytes(self) -> bytes:
        metadata = self.header.model_dump_json(by_alias=True).encode("utf-8")
        return struct.pack("<I", len(metadata)) + metadata + self.pixels


def _matrix_payload(matrix: np.ndarray):
    return tuple(tuple(float(value) for value in row) for row in matrix)


def plane_matrix(plane) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 0] = plane.col_world * plane.pixel_spacing_col_mm
    matrix[:3, 1] = plane.row_world * plane.pixel_spacing_row_mm
    matrix[:3, 2] = plane.normal_world
    matrix[:3, 3] = plane_image_point_to_world(plane, (0, 0))
    return matrix


def source_patient_transform(service: ViewerService, view: ViewRecord, plane) -> np.ndarray:
    rotation, pivot = service._resolve_mpr_measurement_model_transform(
        view, fallback_pivot_world=plane.cursor_center_world,
    )
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = pivot - rotation.T @ pivot
    return inverse


def stack_geometry(dataset, shape: tuple[int, ...]) -> SliceGeometry:
    height, width = shape[:2]
    spacing = None
    matrix = None
    try:
        row_spacing, col_spacing = (float(value) for value in dataset.PixelSpacing)
        if not np.all(np.isfinite([row_spacing, col_spacing])) or min(row_spacing, col_spacing) <= 0:
            raise ValueError("Invalid spacing")
        spacing = (col_spacing, row_spacing)
        axes = stack_patient_axes(dataset)
        origin = np.asarray(dataset.ImagePositionPatient, dtype=np.float64)
        if axes is None or origin.shape != (3,) or not np.all(np.isfinite(origin)):
            raise ValueError("Invalid patient geometry")
        col, row = axes
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, 0] = col * col_spacing
        matrix[:3, 1] = row * row_spacing
        matrix[:3, 2] = np.cross(col, row)
        matrix[:3, 3] = origin
    except (AttributeError, TypeError, ValueError):
        pass
    return SliceGeometry(
        width=width, height=height, spacing=spacing,
        pixelToPatient=_matrix_payload(matrix) if matrix is not None else None,
        patientToPixel=_matrix_payload(np.linalg.inv(matrix)) if matrix is not None else None,
        frameOfReferenceUid=str(getattr(dataset, "FrameOfReferenceUID", "")) or None,
    )


def _geometry_from_plane(plane, dataset, source_transform=None) -> SliceGeometry:
    matrix = plane_matrix(plane)
    if source_transform is not None:
        matrix = source_transform @ matrix
    height, width = plane.output_shape
    return SliceGeometry(
        width=width, height=height,
        spacing=(plane.pixel_spacing_col_mm, plane.pixel_spacing_row_mm),
        pixelToPatient=_matrix_payload(matrix),
        patientToPixel=_matrix_payload(np.linalg.inv(matrix)),
        frameOfReferenceUid=str(getattr(dataset, "FrameOfReferenceUID", "")) or None,
    )


def _base_metadata(
    service, view, series, dataset, current, total, *,
    geometry=None, viewport_label=None, projection=False, reference=None, image_index_label=None,
):
    reference = dataset if reference is None else reference
    matrix = np.asarray(geometry.pixel_to_patient, dtype=np.float64) if geometry is not None and geometry.pixel_to_patient is not None else None
    corner = service._build_slice_corner_info_overlay(
        view, series, reference, current_index=current, total_slices=total,
        viewport_label=viewport_label or str(view.view_type),
        physical_position=(matrix @ [(geometry.width - 1) / 2, (geometry.height - 1) / 2, 0, 1])[:3] if matrix is not None else None,
        physical_normal=np.cross(matrix[:3, 0], matrix[:3, 1]) if matrix is not None else None,
        show_physical_location=not projection and (geometry is None or matrix is not None),
        show_image_index=not projection,
        image_index_label=image_index_label,
        resampled=geometry is not None,
    )
    metadata = {
        "viewId": view.view_id,
        "seriesId": view.series_id,
        "studyInstanceUid": str(getattr(dataset, "StudyInstanceUID", "")) or None,
        "seriesInstanceUid": str(getattr(dataset, "SeriesInstanceUID", "")) or None,
        "viewGroupId": view.view_group.group_id if view.view_group else None,
        "viewType": view.view_type,
        "slice_info": {"current": current, "total": total},
        "numericNavigationGeneration": view.numeric_navigation_generation,
        "window_info": {"ww": view.window_width, "wl": view.window_center},
        "color": {"pseudocolorPreset": view.pseudocolor_preset},
        "cornerInfo": service._serialize_corner_info_overlay(corner).model_dump(by_alias=True),
        "sourceSopInstanceUid": (str(getattr(dataset, "SOPInstanceUID", "")) or None) if geometry is None else None,
        "sourceFrameNumber": 1 if geometry is None else None,
        "referenceSopInstanceUid": (str(getattr(reference, "SOPInstanceUID", "")) or None) if geometry is not None else None,
        "modality": str(getattr(series, "modality", "") or ""),
        "windowFunction": active_voi_function(dataset, view.window_width, view.window_center),
    }
    if (view.view_type == "Stack" or service._is_mpr_view_type(view.view_type)) and not service._is_pet_series(series):
        from app.services.mr_display import source_window_metadata
        metadata.update(source_window_metadata(dataset, view.scalar_window.source_window))
    return metadata


def _pet_metadata(service, series, volume, view, *, native=False):
    # Metadata mappings are relative to these source modality values, not to
    # the currently selected display unit. Never ship windowed PET samples.
    display = service._build_fusion_pet_display_volume(
        series, volume, "source", source_kind="native" if native else "standardized",
    )
    mpr = service._is_mpr_view_type(view.view_type)
    standalone = mpr or service._is_pet_view_type(view.view_type)
    control = view.view_group.pet_control_window_max if mpr and view.view_group else view.pet_control_window_max
    info = service._build_pet_info(
        series, display, window_width=view.window_width, window_center=view.window_center,
        pseudocolor_preset=view.pseudocolor_preset, control_window_max=control,
        standalone_view_type=view.view_type if standalone else None,
    ).model_dump(by_alias=True)
    info["petUnit"] = view.pet_unit
    option = next((item for item in info["unitOptions"] if item["unit"] == view.pet_unit), None)
    if option:
        info["petUnitLabel"] = option["label"]
        info["autoWindowMin"] = option["autoWindowMin"]
        info["autoWindowMax"] = option["autoWindowMax"]
        info["mappingProvenance"] = option["provenance"]
        if control is None:
            info["controlWindowMax"] = max(
                float(option["controlWindowMax"] or 1e-6),
                float(info["petWindowMax"] or 1e-6),
            )
        info["rangeIsAutoSuggestion"] = service._pet_matches_auto_range(
            info["petWindowMin"], info["petWindowMax"], option["autoWindowMin"], option["autoWindowMax"],
            standardized=not native,
        )
    info["baseUnit"] = "source"
    return info


def _canonicalize_overlay(overlay, inverse):
    if overlay is None:
        return None
    payload = overlay.model_dump(by_alias=True)
    for region in payload.get("regions", []):
        for points in [region.get("guideWorldPoints", []), *region.get("contourWorldPoints", [])]:
            for point in points:
                transformed = inverse @ [point["x"], point["y"], point["z"], 1]
                point.update(x=float(transformed[0]), y=float(transformed[1]), z=float(transformed[2]))
        box = region.get("displayBox")
        if box:
            box["centerWorld"] = (inverse @ [*box["centerWorld"], 1])[:3].tolist()
            for key in ("rowWorld", "colWorld", "normalWorld"):
                box[key] = (inverse[:3, :3] @ box[key]).tolist()
    return payload


def _sample_mpr(service, view, series):
    volume = service._get_series_volume(series)
    viewport = service._resolve_mpr_viewport(view)
    context = service._build_mpr_pose_context(view, volume.shape, series=series)
    plane = context.poses[viewport]
    inverse = source_patient_transform(service, view, plane)
    sampling_geometry = service._build_mpr_model_sampling_geometry(view, context.geometry, pivot_world=context.cursor.center_world)
    mip = service._build_reslice_mip_config(view.mpr_mip, viewport)
    pixels = reslice_plane(volume, sampling_geometry, plane, mip, boundary_mode="constant", boundary_cval=np.nan, ignore_invalid=True)
    _, cached = service._get_reference_instance_and_cache(series)
    dataset = cached.dataset if cached is not None else None
    geometry = _geometry_from_plane(plane, dataset, inverse)
    if service._get_series_patient_transform(series) is None:
        geometry.pixel_to_patient = None
        geometry.patient_to_pixel = None
        geometry.spacing = None
        geometry.frame_of_reference_uid = None
    current, total = service._get_mpr_viewport_index_info(view, volume.shape, viewport, cursor=context.cursor, geometry=context.geometry)
    metadata = _base_metadata(service, view, series, dataset, current, total, geometry=geometry)
    state = service._build_mpr_state_update_payload_from_context(view, volume_shape=volume.shape, pose_context=context)
    metadata.update(state or {})
    metadata["mprSamplingRevision"] = view.view_group.mpr_sampling_revision
    pixel_view = deepcopy(view)
    pixel_view.width, pixel_view.height = plane.output_shape[1], plane.output_shape[0]
    crosshair = service._build_mpr_crosshair_overlay(
        pixel_view, volume.shape, plane.output_shape, SimpleNamespace(matrix=np.eye(3)), pose_context=context,
    )
    pixel_to_patient = inverse @ plane_matrix(plane)
    # The legacy overlay uses image-edge coordinates; a numeric slice affine
    # addresses pixel centers. Publish the shared physical cursor directly.
    center = (inverse @ [*context.cursor.center_world, 1])[:3]
    crosshair_world = {"center": center.tolist()}
    for name in ("horizontal", "vertical"):
        angle = getattr(crosshair, f"{name}_angle_rad")
        angle = float(angle if angle is not None else (0 if name == "horizontal" else np.pi / 2))
        direction = plane.col_world * np.cos(angle) + plane.row_world * np.sin(angle)
        crosshair_world[name] = (inverse[:3, :3] @ direction).tolist()
        dx, dy = getattr(crosshair, f"{name}_slab_offset_x"), getattr(crosshair, f"{name}_slab_offset_y")
        crosshair_world[name + "Slab"] = None if dx is None or dy is None else (pixel_to_patient[:3, :3] @ [dx, dy, 0]).tolist()
    metadata["crosshairPatient"] = crosshair_world if geometry.pixel_to_patient is not None else None
    metadata.pop("mpr_crosshair", None)
    # Presentation matrices belong to the client. All published world points
    # use the same unrotated patient frame as persisted segmentation boxes.
    canonical_plane = metadata.get("mprPlane")
    if canonical_plane:
        for key in ("centerWorld", "cursorCenterWorld"):
            canonical_plane[key] = (inverse @ [*canonical_plane[key], 1])[:3].tolist()
        for key in ("rowWorld", "colWorld", "normalWorld"):
            canonical_plane[key] = (inverse[:3, :3] @ canonical_plane[key]).tolist()
        canonical_plane["imageToCanvasMatrix"] = None
    metadata["mprMipConfig"] = service._serialize_mpr_mip_config(view.mpr_mip).model_dump(by_alias=True)
    metadata["projection"] = {"algorithm": mip.algorithm if mip.enabled else "slice", "thickness": mip.thickness if mip.enabled else 0}
    metadata["supportsSourceGeometryExport"] = (
        not mip.enabled and geometry.pixel_to_patient is not None
        and has_volume_reference(series, geometry.frame_of_reference_uid)
    )
    if service._is_pet_series(series):
        metadata["petInfo"] = _pet_metadata(service, series, volume, view)
        mapping, _, _, _ = service._resolve_pet_display_mapping(series, view.pet_unit)
        segmentation_pixels = pixels * np.float32(mapping.scale) + np.float32(mapping.offset)
    else:
        segmentation_pixels = pixels
    rotation, pivot = service._resolve_mpr_measurement_model_transform(view, fallback_pivot_world=plane.cursor_center_world)
    overlay = service._build_mpr_segmentation_overlay_payload(
        segmentation_pixels, view.mpr_segmentation, viewport, plane,
        include_samples=False, model_rotation_world=rotation,
        model_rotation_pivot_world=pivot, guide_authoritative=True,
    )
    metadata["mprSegmentationOverlay"] = _canonicalize_overlay(overlay, inverse)
    return geometry, [("image", pixels, dataset)], metadata


def _sample_fusion(service, view):
    group, ct_series, pet_series = service._resolve_fusion_group_series(view)
    role = service._resolve_fusion_pane_role(view)
    ct_volume = service._get_series_volume(ct_series)
    pet_volume = service._get_series_volume(pet_series)
    ct_geometry = service._get_series_volume_geometry(ct_series, ct_volume.shape)
    pet_geometry = service._get_series_volume_geometry(pet_series, pet_volume.shape)
    _, ct_cached = service._get_reference_instance_and_cache(ct_series)
    _, pet_cached = service._get_reference_instance_and_cache(pet_series)
    dataset = pet_cached.dataset if role in {FUSION_PANE_PET_AXIAL, FUSION_PANE_PET_CORONAL_MIP} else ct_cached.dataset
    index = min(max(0, group.fusion_axial_index), ct_volume.shape[0] - 1)
    plane = build_fusion_axial_display_plane(
        ct_geometry=ct_geometry, ct_shape=ct_volume.shape, pet_geometry=pet_geometry,
        pet_shape=pet_volume.shape, axial_index=index, registration=group.fusion_registration,
    )
    pet_plane = transform_pet_sampling_plane(plane, group.fusion_registration)
    if role == FUSION_PANE_PET_CORONAL_MIP:
        pixels = np.flipud(np.fmax.reduce(pet_volume, axis=1)).astype(np.float32)
        projection = _mip_source_projection(pet_geometry, pet_volume.shape, has_patient_geometry=True, reference_world=plane.cursor_center_world)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, 0], matrix[:3, 1] = projection.source_to_world_x, projection.source_to_world_y
        normal = np.cross(matrix[:3, 0], matrix[:3, 1])
        matrix[:3, 2] = normal / np.linalg.norm(normal)
        matrix[:3, 3] = projection.source_to_world_origin
        geometry = SliceGeometry(width=pixels.shape[1], height=pixels.shape[0],
            spacing=(float(np.linalg.norm(matrix[:3, 0])), float(np.linalg.norm(matrix[:3, 1]))),
            pixelToPatient=_matrix_payload(matrix), patientToPixel=_matrix_payload(np.linalg.inv(matrix)),
            frameOfReferenceUid=str(getattr(dataset, "FrameOfReferenceUID", "")) or None)
        layers = [("pet", pixels, pet_cached.dataset)]
        current, total = 0, 1
    else:
        geometry = _geometry_from_plane(pet_plane if role == FUSION_PANE_PET_AXIAL else plane, dataset)
        layers = []
        if role in {FUSION_PANE_CT_AXIAL, FUSION_PANE_OVERLAY_AXIAL}:
            layers.append(("ct", reslice_plane(ct_volume, ct_geometry, plane, None, boundary_mode="constant", boundary_cval=np.nan), ct_cached.dataset))
        if role in {FUSION_PANE_PET_AXIAL, FUSION_PANE_OVERLAY_AXIAL}:
            layers.append(("pet", reslice_plane(pet_volume, pet_geometry, pet_plane, None, boundary_mode="constant", boundary_cval=np.nan), pet_cached.dataset))
        current, total = index, ct_volume.shape[0]
    corner_series = pet_series if role in {FUSION_PANE_PET_AXIAL, FUSION_PANE_PET_CORONAL_MIP} else ct_series
    # The dataset used for volume-level display settings is not necessarily
    # the reference instance for this reconstructed plane.
    reference = None
    label = None
    if role != FUSION_PANE_PET_CORONAL_MIP:
        ref_index = index
        if role == FUSION_PANE_PET_AXIAL:
            ref_index = _map_plane_center_to_volume_axis_index(pet_plane, pet_geometry, pet_volume.shape)
            label = pet_reference_label(ref_index, pet_volume.shape[0])
        _, cached = service._get_indexed_instance_and_cache(corner_series, ref_index)
        reference = cached.dataset
    if service._get_series_patient_transform(corner_series) is None:
        geometry.pixel_to_patient = geometry.patient_to_pixel = None
        geometry.spacing = geometry.frame_of_reference_uid = None
    metadata = _base_metadata(
        service, view, corner_series, dataset, current, total, geometry=geometry,
        viewport_label=service._build_fusion_corner_viewport_label(role),
        projection=role == FUSION_PANE_PET_CORONAL_MIP, reference=reference, image_index_label=label,
    )
    if role in {FUSION_PANE_PET_AXIAL, FUSION_PANE_OVERLAY_AXIAL} and ct_geometry.patient_referenced:
        bounds = sampling_bounds(pet_plane, pet_geometry, pet_volume.shape)
        if bounds is not None:
            metadata["petSamplingBounds"] = bounds.model_dump(mode="json", by_alias=True)
    pet_view = deepcopy(view)
    pet_view.pet_unit = group.fusion_pet_unit
    pet_view.pet_control_window_max = group.fusion_pet_control_window_max
    pet_view.window_width = group.fusion_pet_window.window_width
    pet_view.window_center = group.fusion_pet_window.window_center
    pet_view.pseudocolor_preset = (
        group.fusion_pet_pane_pseudocolor_preset if role == FUSION_PANE_PET_AXIAL else
        group.fusion_mip_pseudocolor_preset if role == FUSION_PANE_PET_CORONAL_MIP else group.fusion_pet_pseudocolor_preset
    )
    metadata["petInfo"] = _pet_metadata(service, pet_series, pet_volume, pet_view)
    metadata["supportsSourceGeometryExport"] = (
        role in {FUSION_PANE_CT_AXIAL, FUSION_PANE_PET_AXIAL}
        and geometry.pixel_to_patient is not None
        and has_volume_reference(corner_series, geometry.frame_of_reference_uid)
    )
    metadata["fusionSourceUids"] = {"ct": ct_series.series_instance_uid, "pet": pet_series.series_instance_uid}
    metadata["fusionInfo"] = {
        "supportsRegistrationGeometryCheck": True,
        "supportsRegistrationDisplayCheck": True,
        "supportsLocalRegistrationDisplay": True,
        "supportsRegistrationCheck": True,
        "supportsRegistrationSaveCheck": True,
        "paneRole": role, "ctSeriesId": ct_series.series_id, "petSeriesId": pet_series.series_id,
        "alpha": group.fusion_alpha, "petUnit": group.fusion_pet_unit,
        "petWindowMin": group.fusion_pet_window.window_center - group.fusion_pet_window.window_width / 2,
        "petWindowMax": group.fusion_pet_window.window_center + group.fusion_pet_window.window_width / 2,
        "ctWindow": {"ww": group.window.window_width, "wl": group.window.window_center},
        "petWindow": {"ww": group.fusion_pet_window.window_width, "wl": group.fusion_pet_window.window_center},
        "ctPseudocolorPreset": group.fusion_ct_pseudocolor_preset,
        "petPseudocolorPreset": group.fusion_pet_pseudocolor_preset,
        "petPanePseudocolorPreset": group.fusion_pet_pane_pseudocolor_preset,
        "mipPseudocolorPreset": group.fusion_mip_pseudocolor_preset,
        "petUnitLabel": metadata["petInfo"].get("petUnitLabel"),
        "fusionWindowTarget": group.fusion_window_target,
        "frameOfReferenceMatched": group.fusion_frame_of_reference_matched,
        "revision": int(group.fusion_revision),
        "registration": {
            "translateRowMm": group.fusion_registration.translate_row_mm,
            "translateColMm": group.fusion_registration.translate_col_mm,
            "rotationDegrees": group.fusion_registration.rotation_degrees,
            "saved": group.fusion_registration.saved,
        },
    }
    metadata["projection"] = {"algorithm": "maximum" if role == FUSION_PANE_PET_CORONAL_MIP else "slice"}
    return geometry, layers, metadata


def _presentation_path(measurement: PresentationMeasurementRecord) -> list[tuple[float, float]]:
    points = [(point.x, point.y) for point in measurement.points]
    if measurement.tool_type == "rect":
        (x0, y0), (x1, y1) = points
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    if measurement.tool_type == "ellipse":
        lo, hi = np.asarray(points)
        angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        outline = (lo + hi) / 2 + (hi - lo) / 2 * np.column_stack((np.cos(angles), np.sin(angles)))
        points = [tuple(vertex) for vertex in outline]
        points.append(points[0])
    return points


def sample_view(service: ViewerService, view: ViewRecord, request: SliceRequest | None = None) -> NumericSlice:
    from app.services.segmentation.sampling import mask_sampling
    require_current_snapshot(view)
    if service._is_3d_view_type(view.view_type):
        raise HTTPException(422, "3D views use the existing image/video transport")
    if request and request.expected_mpr_revision is not None:
        # A numeric fusion frame carries its registration revision in mprRevision.
        revision = (
            service._get_fusion_revision(view.view_group)
            if service._is_fusion_view_type(view.view_type)
            else service._get_mpr_revision(view.view_group)
        )
        if request.expected_mpr_revision != revision:
            raise HTTPException(409, "Sampling geometry has changed")
    if request and request.slice_index is not None:
        if service._is_mpr_view_type(view.view_type):
            raise HTTPException(422, "MPR navigation requires physical plane geometry")
        view.current_index = request.slice_index
        if service._is_fusion_view_type(view.view_type):
            view.view_group.fusion_axial_index = request.slice_index
    mask_start, mask_reason = mask_sampling.begin_frame(view)
    series = series_registry.get(view.series_id)
    version = service._build_series_volume_cache_key(series)
    if service._is_mpr_view_type(view.view_type):
        geometry, layers, metadata = _sample_mpr(service, view, series)
    elif service._is_fusion_view_type(view.view_type):
        geometry, layers, metadata = _sample_fusion(service, view)
        _, ct_series, pet_series = service._resolve_fusion_group_series(view)
        ct_version = service._build_series_volume_cache_key(ct_series)
        pet_version = service._build_series_volume_cache_key(pet_series)
        metadata["sourceDataVersions"] = {ct_series.series_id: ct_version, pet_series.series_id: pet_version}
        version += ":" + ct_version + ":" + pet_version
    else:
        if not 0 <= view.current_index < len(series.instances):
            raise HTTPException(422, "Slice index is outside this series")
        instance, cached = service._get_indexed_instance_and_cache(series, view.current_index)
        service._ensure_stack_window_domain(view, instance, cached)
        dataset = cached.dataset
        pixels = cached.source_pixels
        if pixels.ndim == 2:
            pixels = cached.numeric_pixels()
        geometry = stack_geometry(dataset, pixels.shape)
        layers = [("image", pixels, dataset)]
        metadata = _base_metadata(service, view, series, dataset, view.current_index, len(series.instances))
        if view.view_type == "Stack":
            metadata["windowDomain"] = series.window_domain_id(instance)
            # A caller can open a PT series as a generic Stack. Its window
            # still follows PET range semantics, not the Stack domain guard.
            if not service._is_pet_series(series):
                metadata["supportsWindowCheck"] = True
                if instance.window_unit is not None:
                    metadata["windowUnit"] = instance.window_unit
        metadata["supportsSourceGeometryExport"] = has_image_reference(series, instance)
        lut = getattr(cached, "voi_lut", None)
        if lut is not None and view.prefer_voi_lut:
            metadata["windowFunction"] = "LUT"
            metadata["voiLut"] = {"first": lut.first, "values": list(lut.values)}
        if getattr(cached, "source_instance_content_key", None):
            metadata["sourceInstanceContentKey"] = cached.source_instance_content_key
        # Deliver native-pixel GSPS paths and annotations only on the referenced image.
        if series.presentation_states_by_sop_uid and int(getattr(dataset, "NumberOfFrames", 1) or 1) == 1:
            source_sop_uid = metadata.get("sourceSopInstanceUid")
            if source_sop_uid and source_sop_uid not in series.ambiguous_sop_instance_uids:
                states = current_presentation_states(series, source_sop_uid)
                paths = [
                    {"measurementId": item.measurement_id, "pixelPoints": _presentation_path(item),
                     "labelLines": list(item.label_lines)}
                    for state in states for item in state.measurements
                ]
                annotations = [
                    {"annotationId": item.annotation_id, "toolType": item.tool_type,
                     "pixelPoints": [(p.x, p.y) for p in item.points],
                     "text": item.text, "color": item.color, "size": item.size}
                    for state in states for item in state.annotations
                ]
                if paths:
                    metadata["presentationPolylines"] = paths
                if annotations:
                    metadata["presentationAnnotations"] = annotations
        if service._is_pet_series(series):
            metadata["petInfo"] = _pet_metadata(service, series, service._get_series_native_slice_volume(series), view, native=True)
    binary = bytearray()
    descriptors = []
    for key, pixels, dataset in layers:
        rgb = pixels.ndim == 3 and pixels.shape[-1] == 3
        array = np.ascontiguousarray(pixels, dtype=np.uint8 if rgb else "<f4")
        data = array.tobytes()
        unit = "source" if key == "pet" or (key == "image" and service._is_pet_series(series)) else "HU" if key == "ct" else scalar_unit(dataset)
        descriptors.append(SliceLayer(key=key, dtype="uint8" if rgb else "float32", channels=3 if rgb else 1,
            byteOffset=len(binary), byteLength=len(data), unit=unit,
            monochrome1=str(getattr(dataset, "PhotometricInterpretation", "")).upper() == "MONOCHROME1"))
        binary.extend(data)
    identity = json.dumps({"version": version, "geometry": geometry.model_dump(),
        "source": metadata.get("sourceSopInstanceUid"), "slice": metadata.get("slice_info"),
        "projection": metadata.get("projection"), "layers": [item.model_dump() for item in descriptors]}, sort_keys=True).encode()
    # Include numeric content for registration changes where the output CT
    # plane stays fixed but the sampled PET layer changes.
    frame_id = hashlib.sha256(identity + binary).hexdigest()
    if mask_start is not None and geometry.pixel_to_patient is not None:
        mask_ref, mask_reason = mask_sampling.finish_frame(mask_start, geometry.pixel_to_patient,
            geometry.width, geometry.height, frame_id=frame_id)
        metadata['maskPlane'] = (mask_ref.model_dump(by_alias=True) | {'dataVersion': version}) if mask_ref else None
    else:
        metadata['maskPlane'] = None
    metadata['maskPlaneUnavailable'] = mask_reason or ('patient-geometry-unavailable' if metadata['maskPlane'] is None else None)
    header = SliceFrameHeader(viewId=view.view_id, requestId=request.request_id if request else "",
        generation=request.generation if request else 0, frameId=frame_id, dataVersion=version,
        geometry=frame_geometry(geometry, frame_id), layers=descriptors, metadata=metadata)
    require_current_snapshot(view)
    return NumericSlice(header=header, pixels=bytes(binary), source_revision=getattr(view, "source_revision", None))


def request_slice(service: ViewerService, request: SliceRequest, workspace_id: str) -> NumericSlice:
    view = service.snapshot_view_by_id_for_render(request.view_id, workspace_id=workspace_id)
    return sample_view(service, view, request)


def apply_numeric_slice_context(service, view, context):
    """Bind a business operation to the confirmed slice, without replaying scrolls."""
    if view.view_type not in {"Stack", "PET"}:
        raise HTTPException(422, "Numeric stack context is only valid for Stack/PET views")
    if context.navigation_generation < view.numeric_navigation_generation:
        raise HTTPException(409, "Navigation has advanced; retry on the current slice")
    snapshot = deepcopy(view)
    frame = sample_view(service, snapshot, SliceRequest(viewId=view.view_id, sliceIndex=context.slice_index))
    if frame.header.frame_id != context.frame_id or frame.header.data_version != context.data_version:
        raise HTTPException(409, "Operation source has changed; wait for the current slice")
    if view.stack_window_domain != snapshot.stack_window_domain:
        # sample_view operated on a snapshot. Adopt the window only for the
        # accepted source, never for a prefetch or rejected navigation.
        view.stack_window_domain = snapshot.stack_window_domain
        view.window_width, view.window_center = snapshot.window_width, snapshot.window_center
        view.prefer_voi_lut = snapshot.prefer_voi_lut
        view.scalar_window.explicit_width = None
        view.drag_origin_window_width = view.drag_origin_window_center = None
    view.scalar_window.source_window = snapshot.scalar_window.source_window
    view.current_index = context.slice_index
    view.numeric_navigation_generation = context.navigation_generation
