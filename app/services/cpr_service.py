"""Sample a source-patient CPR without changing the active MPR planes."""
import hashlib
import json
from dataclasses import replace
from itertools import product

import numpy as np
from fastapi import HTTPException

from app.schemas.slice import CprExportCheck, CprHistoricalReferenceRequest, CprPatientPlane, CprReferenceRequest, CprRequest, CprSourceRequest, SliceFrameHeader, CurvedSliceGeometry, SliceLayer, frame_geometry
from app.services.mpr.planes import PlanePose
from app.services.mpr.cpr import cpr_grid, reslice_cpr, sample_cpr_plane
from app.services.mpr.geometry import build_geometry_from_patient_transform, spacing_along_world_direction
from app.services.mr_display import scalar_unit
from app.services.pixel_header_risk import HeaderSourceChanged, HeaderUnavailable, classify_pixel_headers
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.slice_service import NumericSlice, _geometry_from_plane, _pet_metadata, source_patient_transform


def _cpr_source(service, request: CprSourceRequest, workspace_id: str):
    view = service.snapshot_view_by_id_for_render(request.view_id, workspace_id=workspace_id)
    if not service._is_mpr_view_type(view.view_type):
        raise HTTPException(422, "CPR needs an MPR source view")
    series = series_registry.get(view.series_id)
    version = service._build_series_volume_cache_key(series)
    if request.data_version != version:
        raise HTTPException(409, "CPR source series has changed")
    transform = service._get_series_patient_transform(series)
    if transform is None:
        raise HTTPException(422, "CPR needs source patient geometry")
    _, cached = service._get_reference_instance_and_cache(series)
    dataset = cached.dataset
    reference = str(getattr(dataset, "FrameOfReferenceUID", "")) or None
    geometry = build_geometry_from_patient_transform(transform)
    volume = service._get_series_volume(series)
    return view, series, version, dataset, reference, geometry, volume


def check_export_source(service, request: CprSourceRequest, workspace_id: str) -> CprExportCheck:
    view = view_registry.get(request.view_id, workspace_id=workspace_id)
    if not service._is_mpr_view_type(view.view_type):
        raise HTTPException(422, "CPR needs an MPR source view")
    series = series_registry.get(view.series_id)
    if request.data_version != service._build_series_volume_cache_key(series):
        raise HTTPException(409, "CPR source series has changed")
    if not series.instances:
        raise HTTPException(422, "CPR source headers unavailable")
    try:
        risk = classify_pixel_headers((i.path, i.sop_instance_uid) for i in series.instances)
    except HeaderSourceChanged:
        raise HTTPException(409, "CPR source instance has changed") from None
    except HeaderUnavailable:
        raise HTTPException(422, "Could not verify CPR source headers") from None
    # Check current files, not just the version cached when the volume was first displayed.
    if request.data_version != service._build_series_volume_cache_key(replace(series, volume_cache_key=None)):
        raise HTTPException(409, "CPR source series has changed")
    return CprExportCheck(dataVersion=request.data_version, pixelRisk=risk)


def document_source(service, request: CprSourceRequest, workspace_id: str) -> dict:
    view, series, _, dataset, reference, geometry, volume = _cpr_source(service, request, workspace_id)
    identity = {"seriesUid": series.series_instance_uid, "frameOfReferenceUid": reference}
    units = scalar_unit(dataset)
    if service._is_pet_series(series):
        units = [{key: option.get(key) for key in ("unit", "available", "scale", "offset")}
                 for option in _pet_metadata(service, series, volume, view)["unitOptions"]]
    header = ["dicomvision-cpr-source-v1", identity, volume.shape, series.modality, units]
    digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
    digest.update(np.asarray(geometry.ijk_to_world, dtype="<f8").tobytes())
    for plane in volume:
        digest.update(memoryview(np.ascontiguousarray(plane, dtype="<f4")).cast("B"))
    return {**identity, "fingerprint": digest.hexdigest()}


def request_reference(service, request: CprReferenceRequest, workspace_id: str) -> NumericSlice:
    view, series, version, dataset, _, geometry, volume = _cpr_source(service, request, workspace_id)
    if service._get_mpr_revision(view.view_group) != request.mpr_revision:
        raise HTTPException(409, "MPR reference orientation changed; reopen CPR")
    context = service._build_mpr_pose_context(view, volume.shape, series=series)
    base = context.poses[service._resolve_mpr_viewport(view)]
    inverse = source_patient_transform(service, view, base)
    basis = inverse[:3, :3]
    n = basis @ base.normal_world
    anchor = basis @ base.center_world + inverse[:3, 3]
    step = spacing_along_world_direction(geometry, n)
    corners = np.asarray(list(product(*[(0, size-1) for size in volume.shape])))
    deltas = (corners @ geometry.ijk_to_world[:3, :3].T + geometry.ijk_to_world[:3, 3] - anchor) @ n
    low, high = float(deltas.min()), float(deltas.max())
    if request.anchor_patient is not None:
        anchor_depth = np.dot(np.asarray(request.anchor_patient) - anchor, n)
        if not np.isfinite(anchor_depth):
            raise HTTPException(422, "Reference position is not finite")
        depth = float(np.clip(anchor_depth, low, high))
        anchor = anchor + n * depth
        low, high = low-depth, high-depth
    lo, hi = int(np.floor(low / step + 1e-8)), int(np.ceil(high / step - 1e-8))
    offset = int(np.clip(request.offset, lo, hi))
    center = anchor + n * np.clip(offset * step, low, high)
    pose = replace(base, center_world=center, cursor_center_world=center, normal_world=n,
                   row_world=basis @ base.row_world, col_world=basis @ base.col_world)
    try:
        pixels = sample_cpr_plane(volume, geometry, pose)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    plane = _geometry_from_plane(pose, dataset)
    meta = {"cprReference": {"offset": offset, "minOffset": lo, "maxOffset": hi, "spacingMm": step,
                             "centerPatient": center.tolist(),
                             "pose": CprPatientPlane(center=center,row=pose.row_world,col=pose.col_world,
                                 normal=pose.normal_world,height=pose.output_shape[0],width=pose.output_shape[1],
                                 spacingCol=pose.pixel_spacing_col_mm,spacingRow=pose.pixel_spacing_row_mm).model_dump()}}
    return _frame(service, request, view, series, version, dataset, volume, plane, pixels, meta)


def historical_reference(service, request: CprHistoricalReferenceRequest, workspace_id: str) -> NumericSlice:
    p = request.pose
    axes = np.asarray([p.row, p.col, p.normal])
    if (p.height*p.width > 4194304 or np.max(np.abs(axes)) > 1.00001 or
            not np.allclose(axes @ axes.T, np.eye(3), atol=1e-5) or np.max(np.abs(p.center)) > 1e8):
        raise HTTPException(422, "Invalid historical patient plane")
    view, series, version, dataset, uid, geometry, volume = _cpr_source(service, request, workspace_id)
    if uid != request.frameOfReferenceUid:
        raise HTTPException(409, "Historical frame of reference changed")
    center = np.asarray(p.center)
    pose = PlanePose(viewport="cpr-history", center_world=center, cursor_center_world=center,
                     row_world=axes[0], col_world=axes[1], normal_world=axes[2], is_oblique=True,
                     pixel_spacing_row_mm=p.spacingRow, pixel_spacing_col_mm=p.spacingCol, output_shape=(p.height,p.width))
    pixels = sample_cpr_plane(volume, geometry, pose)
    frame = _frame(service, request, view, series, version, dataset, volume, _geometry_from_plane(pose,dataset),
                   pixels, {})
    if frame.header.metadata["cprPixelFingerprint"] != request.pixelFingerprint:
        raise HTTPException(409, "Historical reference pixels changed")
    return frame


def request_cpr(service, request: CprRequest, workspace_id: str) -> NumericSlice:
    view, series, version, dataset, reference, geometry, volume = _cpr_source(service, request, workspace_id)
    column = request.section_column
    info = {"pathId": request.path_id, "pathRevision": request.path_revision, "sectionColumn": column}
    try:
        if column is None:
            result = reslice_cpr(volume, geometry, request.points, step_mm=request.step_mm, width_mm=request.width_mm,
                                 angle_radians=request.angle_radians, projection=request.projection,
                                 thickness_mm=request.thickness_mm)
            pixels = result.pixels
            info.update(centers=result.centers.tolist(), laterals=result.laterals.tolist(),
                        offsetsMm=result.offsets_mm.tolist(), distancesMm=result.distances_mm.tolist())
            plane = CurvedSliceGeometry(width=pixels.shape[1], height=pixels.shape[0], frameOfReferenceUid=reference,
                                        pathId=request.path_id, pathRevision=request.path_revision,
                                        centers=info["centers"], laterals=info["laterals"],
                                        distancesMm=info["distancesMm"], offsetsMm=info["offsetsMm"])
        else:
            grid = cpr_grid(request.points, request.step_mm, request.width_mm, request.angle_radians)
            plane = _geometry_from_plane(grid.cross_section_pose(column), dataset)
            pixels = grid.sample_cross_section(volume, geometry, column)
            info["distanceMm"] = float(grid.distances_mm[column])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    return _frame(service, request, view, series, version, dataset, volume, plane, pixels, {"cpr": info})


def _frame(service, request, view, series, version, dataset, volume, plane, pixels, metadata):
    data = np.ascontiguousarray(pixels, dtype="<f4").tobytes()
    # Include geometry even for a homogeneous image. Transport retries are not new frames.
    digest = hashlib.sha256(request.model_dump_json(exclude={"request_id", "generation"}).encode())
    pixel_digest = hashlib.sha256(data).digest()
    digest.update(pixel_digest)
    pet = service._is_pet_series(series)
    meta = {**metadata, "seriesInstanceUid": series.series_instance_uid, "seriesId": series.series_id,
            "modality": series.modality, "window_info": {"ww": view.window_width, "wl": view.window_center}}
    if plane.pixel_to_patient is not None:
        meta.update(studyInstanceUid=str(getattr(dataset, "StudyInstanceUID", "")) or None,
                    cprPixelFingerprint=pixel_digest.hex())
    if pet:
        meta["petInfo"] = _pet_metadata(service, series, volume, view)
    layer = SliceLayer(key="image", channels=1, dtype="float32", byteOffset=0, byteLength=len(data),
                       unit="source" if pet else scalar_unit(dataset),
                       monochrome1=str(getattr(dataset, "PhotometricInterpretation", "")) == "MONOCHROME1")
    return NumericSlice(SliceFrameHeader(viewId=view.view_id, requestId=request.request_id, generation=request.generation,
                        frameId=digest.hexdigest(), dataVersion=version, geometry=frame_geometry(plane, digest.hexdigest()), layers=[layer], metadata=meta), data)
