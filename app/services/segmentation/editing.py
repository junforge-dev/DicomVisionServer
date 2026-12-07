"""Physical brush math and commands bound to Task8's confirmed frame authority."""
from dataclasses import dataclass, replace
import hashlib

import numpy as np

from app.api.local_ai_access import local_ai_access_guard
from app.models.segmentation import MaskChange, SegmentationValidationError, SourceKey
from app.services.segmentation.history import values_at, CHUNK_VOXELS
from app.services.segmentation.sampling import mask_sampling, native_slice_index, _conflict
from app.services.segmentation.source import assert_source_current
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry

MAX_STROKE_POINTS = 2048
MAX_DIAMETER_MM = 200.
MAX_PATH_MM = 10000.
MAX_EDIT_VOXELS = 16_777_216
MAX_BRUSH_WORK = 134_217_728
PLANE_POINT_TOLERANCE_MM = 1e-6


def brush_mask(source, mask, plane, points_lps, diameter_mm, operation, *, brush_shape='slice'):
    from app.models.segmentation import MAX_MASK_BYTES
    from app.services.segmentation.store import _validate_mask
    _validate_mask(source, mask)
    if source.key != plane.source_key:
        raise SegmentationValidationError('mask-source-mismatch', 'Brush plane belongs to another source.')
    if (operation not in ('paint', 'erase') or brush_shape not in ('slice', 'sphere') or not np.isfinite(diameter_mm)
            or not 0 < diameter_mm <= MAX_DIAMETER_MM or len(points_lps) > MAX_STROKE_POINTS):
        raise SegmentationValidationError('invalid-stroke', 'Brush diameter, operation or point count is invalid.')
    if not len(points_lps):
        return mask
    points = np.asarray(points_lps, dtype=np.float64)
    if points.shape != (len(points_lps), 3) or not np.isfinite(points).all() or np.any(np.abs(points) > 1e6):
        raise SegmentationValidationError('invalid-stroke', 'Brush needs bounded finite LPS points.')
    matrix = np.asarray(plane.pixel_to_lps)
    normal, origin = matrix[:3, 2], matrix[:3, 3]
    depths = (points - origin) @ normal
    if np.any(np.abs(depths) > PLANE_POINT_TOLERANCE_MM):
        raise SegmentationValidationError('invalid-stroke-plane', 'Brush points must lie on the confirmed plane.')
    points = points - depths[:, None] * normal
    if np.linalg.norm(np.diff(points, axis=0), axis=1).sum() > MAX_PATH_MM:
        raise SegmentationValidationError('stroke-path-limit', 'Brush path exceeds its physical length limit.')
    inverse = np.linalg.inv(source.ijk_to_lps)
    native = native_slice_index(np.linalg.solve(source.ijk_to_lps, matrix))
    normal_kji = (inverse[:3,:3] @ normal)[::-1]
    if normal_kji[np.argmax(np.abs(normal_kji))] < 0:
        normal = -normal
    centers = (points @ inverse[:3, :3].T + inverse[:3, 3])[:, ::-1]
    radius = diameter_mm / 2
    support = radius + plane.thickness_mm / 2 if brush_shape == 'slice' else radius
    reach = support * np.linalg.norm(inverse[:3, :3], axis=1)[::-1]
    low = np.maximum(0, np.floor(centers.min(axis=0) - reach)).astype(int)
    high = np.minimum(source.hu_zyx.shape, np.ceil(centers.max(axis=0) + reach) + 1).astype(int)
    if operation == 'erase':
        low = np.maximum(low, mask.offset_zyx)
        high = np.minimum(high, np.array(mask.offset_zyx) + mask.voxels_zyx.shape)
    if np.any(high <= low):
        return mask
    extent = tuple(high - low)
    count = int(np.prod(extent))
    if count > MAX_EDIT_VOXELS or count * max(1, len(points) - 1) > MAX_BRUSH_WORK:
        raise SegmentationValidationError('stroke-voxel-limit', 'Brush candidate allocation or work exceeds its limit.')
    crop_low = low if mask.manual_empty else np.minimum(low, mask.offset_zyx)
    crop_high = high if mask.manual_empty else np.maximum(high, np.array(mask.offset_zyx) + mask.voxels_zyx.shape)
    result = None
    pairs = list(zip(points[:-1], points[1:])) if len(points) > 1 else [(points[0], points[0])]
    for first in range(0, count, CHUNK_VOXELS):
        kji = np.column_stack(np.unravel_index(np.arange(first, min(first + CHUNK_VOXELS, count)), extent)) + low
        lps = kji[:, ::-1] @ source.ijk_to_lps[:3, :3].T + source.ijk_to_lps[:3, 3]
        metric_points = lps
        if brush_shape == 'slice':
            depth = (lps - origin) @ normal
            in_depth = (kji[:, 2-native[0]] == native[1] if native is not None else
                        (depth >= -plane.thickness_mm / 2) & (depth < plane.thickness_mm / 2))
            metric_points = lps - depth[:, None] * normal
        selected = np.zeros(len(kji), bool)
        for start, end in pairs:
            vector = end - start
            length2 = float(vector @ vector)
            t = np.clip((metric_points - start) @ vector / length2, 0, 1) if length2 else np.zeros(len(kji))
            delta = metric_points - start - t[:, None] * vector
            selected |= np.einsum('ij,ij->i', delta, delta) <= radius * radius + 1e-10
        if brush_shape == 'slice':
            selected &= in_depth
        selected &= values_at(mask, kji) != (operation == 'paint')
        if not selected.any():
            continue
        if result is None:
            # Candidate work is stroke-bounded; immutable output follows mask admission.
            if int(np.prod(crop_high - crop_low)) > MAX_MASK_BYTES:
                raise SegmentationValidationError('mask-byte-limit', 'Edited crop exceeds its mask allocation limit.')
            result = np.zeros(tuple(crop_high - crop_low), bool)
            if not mask.manual_empty:
                slices = tuple(slice(int(a), int(a + b)) for a, b in zip(np.array(mask.offset_zyx) - crop_low, mask.voxels_zyx.shape))
                result[slices] = mask.voxels_zyx
        result[tuple((kji[selected] - crop_low).T)] = operation == 'paint'
    if result is None:
        return mask
    return replace(mask, offset_zyx=tuple(int(v) for v in crop_low), voxels_zyx=result,
                   manual_empty=True, provenance=replace(mask.provenance, manually_edited=True))


def _target(app, access, request):
    with local_ai_access_guard(app, access):
        pass
    frame = mask_sampling._lookup(access, request.view_id, request.expected_geometry_revision, request.confirmation_id)
    if frame.reference.frame_id != request.frame_id:
        _conflict()
    source = mask_sampling._source(frame)
    if (source.key != SourceKey(**request.source_key.model_dump())
            or source.key.data_revision != request.expected_source_revision):
        _conflict('source-not-current')
    return frame, source


def _digest(request, action):
    return hashlib.sha256((action + ':' + request.model_dump_json()).encode()).hexdigest()


def _guarded(app, access, frame, source, function):
    series = series_registry.get(source.key.series_id, workspace_id=access.workspace_id)
    assert_source_current(source, series)
    with mask_sampling._lock, mask_sampling.store.publication_guard(access.workspace_id), \
            series_registry.publication_guard(), view_registry.publication_guard():
        mask_sampling._check(frame.start)
        with local_ai_access_guard(app, access):
            return function()


def execute(app, access, request, action):
    frame, source = _target(app, access, request)
    store = mask_sampling.store
    digest = _digest(request, action)
    prior = _guarded(app, access, frame, source, lambda: store.replay(source, request.idempotency_key, digest))
    if prior is not None:
        return prior
    current = store.list(source.key)
    if current.revision != request.expected_collection_revision:
        _conflict('collection-revision-conflict')
    if action in ('undo', 'redo'):
        publish = lambda: store.history_move(source, action, expected_collection_revision=request.expected_collection_revision,
                            idempotency_key=request.idempotency_key, command_digest=digest)
    else:
        mask = next((m for m in current.masks if m.id == request.mask_id), None)
        if mask is None or mask.revision != request.expected_mask_revision:
            _conflict('mask-revision-conflict')
        if action == 'stroke':
            after = brush_mask(source, mask, mask_sampling._plane(frame, source), request.points_lps,
                               request.diameter_mm, request.operation, brush_shape=request.brush_shape)
        elif action == 'style':
            changes = {name: getattr(request, name) for name in ('label', 'color', 'visible') if name in request.model_fields_set}
            after = replace(mask, **changes)
        elif action == 'delete':
            after = None
        else:
            raise SegmentationValidationError('invalid-mask-command', 'Unknown mask operation.')
        publish = lambda: store.transact(source, (MaskChange(mask.id, mask, after),),
            expected_collection_revision=request.expected_collection_revision,
            idempotency_key=request.idempotency_key, command_digest=digest)
    return _guarded(app, access, frame, source, publish)


def apply_stroke(access, request, *, app=None):
    if app is None:
        from app.main import fastapi_app
        app = fastapi_app
    return execute(app, access, request, 'stroke')


@dataclass(frozen=True)
class _SourceIdentity:
    """Currentness checks need the key, not ownership of the source HU volume."""
    key: SourceKey


def _requested_mask(source, request):
    collection = mask_sampling.store.list(source.key)
    if collection.revision != request.expected_collection_revision:
        _conflict('collection-revision-conflict')
    mask = next((m for m in collection.masks if m.id == request.mask_id), None)
    if mask is None or mask.revision != request.expected_mask_revision:
        _conflict('mask-revision-conflict')
    return mask


def request_radiomics(app, access, request):
    from app.api.local_ai_access import local_ai_operation
    from app.services.local_ai.process import reserve_worker
    from app.services.segmentation.radiomics import calculate_reserved

    def admission():
        return local_ai_access_guard(app, access)

    with local_ai_operation(app, access) as cancel, reserve_worker(admission=admission) as slot:
        frame, source = _target(app, access, request)
        def current_mask():
            return _guarded(app, access, frame, source, lambda: _requested_mask(source, request))
        mask = current_mask()
        result = calculate_reserved(source, mask, cancel=cancel, admission=admission, slot=slot)
        if current_mask() is not mask:
            _conflict('mask-revision-conflict')
        return result


def request_nodules(app, access, request, cancel):
    from app.api.local_ai_access import local_ai_operation
    from app.services.local_ai.process import WorkerCancelled, reserve_worker
    from app.services.local_ai.nodules import detect
    from app.services.segmentation.nodule_masks import candidate_ref

    def admission():
        return local_ai_access_guard(app, access)

    with local_ai_operation(app, access, cancel=cancel), reserve_worker(admission=admission) as slot:
        if cancel.is_set():
            raise WorkerCancelled('cancelled')
        frame, source = _target(app, access, request)
        if cancel.is_set():
            raise WorkerCancelled('cancelled')
        report = detect(source,cancel=cancel,admission=admission,slot=slot,device=request.device)
        def bind_report():
            if cancel.is_set():
                raise WorkerCancelled('cancelled')
            for candidate in report['candidates']:
                candidate['edit_ref'] = candidate_ref(source, candidate['box_lps_mm'])
            return report
        return _guarded(app, access, frame, source, bind_report)


def request_statistics(app, access, request):
    from app.services.segmentation.statistics import mask_statistics
    frame, source = _target(app, access, request)
    identity = _SourceIdentity(source.key)
    def schedule():
        mask = _requested_mask(source, request)
        return mask_statistics.request(source, mask, publish=lambda commit: _guarded(app, access, frame, identity, commit))
    return _guarded(app, access, frame, source, schedule)
