"""Original-LPS mask sampling and bounded, server-issued base-frame authority.

sampleId identifies physical sampling, confirmationId pairs it with one emitted
bitmap. Neither authorizes access. Every protected use checks the original grant
and live ownership again. Locks never span source capture or pixel sampling.
"""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from threading import RLock
from uuid import uuid4
import weakref

from fastapi import HTTPException
import numpy as np

from app.api.local_ai_access import local_ai_access_guard
from app.models.segmentation import SourceKey, SourceSnapshot, MaskRecord, SegmentationValidationError
from app.schemas.segmentation import MaskPlaneReference
from app.services.segmentation.source import capture_source, assert_source_current, read_source_key, _generation, _file_stamp
from app.services.segmentation.store import segmentation_store, _validate_mask
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry

MAX_PLANE_PIXELS = 4_194_304
MAX_SLICE_BYTES = 64 * 1024 * 1024
MAX_CACHE_BYTES = 64 * 1024 * 1024
MAX_SOURCE_CACHE_BYTES = 128 * 1024 * 1024
MAX_FRAMES = 256
MAX_SOURCES = 4
MAX_LAYERS = 512


def _conflict(reason='mask-plane-stale'):
    raise HTTPException(409, reason)


def _matrix(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-10)
            or abs(np.linalg.det(matrix[:3, :3])) < 1e-12
            or not np.isclose(np.linalg.norm(matrix[:3, 2]), 1, atol=1e-8)):
        raise SegmentationValidationError('invalid-mask-plane', 'Expected a finite plane with a unit LPS normal.')
    return matrix


@dataclass(frozen=True)
class ConfirmedMaskPlane:
    view_id: str
    source_key: SourceKey
    frame_id: str
    geometry_revision: int
    width: int
    height: int
    pixel_to_lps: tuple[tuple[float, ...], ...]
    thickness_mm: float
    sample_id: str = ''
    confirmation_id: str = ''

    def __post_init__(self):
        matrix = _matrix(self.pixel_to_lps)
        if (type(self.width) is not int or type(self.height) is not int
                or min(self.width, self.height) < 1 or self.width * self.height > MAX_PLANE_PIXELS
                or not np.isfinite(self.thickness_mm) or self.thickness_mm <= 0):
            raise SegmentationValidationError('invalid-mask-plane', 'Mask plane dimensions or thickness are invalid.')
        object.__setattr__(self, 'pixel_to_lps', tuple(tuple(float(x) for x in row) for row in matrix))


@dataclass(frozen=True)
class MaskLayer:
    mask_id: str
    mask_revision: int
    data: bytes


@dataclass(frozen=True)
class MaskSlice:
    source_key: SourceKey
    source_fingerprint: str
    frame_id: str
    sample_id: str
    confirmation_id: str
    geometry_revision: int
    collection_revision: int
    width: int
    height: int
    pixel_to_lps: tuple[tuple[float, ...], ...]
    thickness_mm: float
    layers: tuple[MaskLayer, ...]
    mask_epoch: int = 0
    stable_phase_key: str | None = None


def sampling_thickness(source: SourceSnapshot, pixel_to_lps) -> float:
    normal = _matrix(pixel_to_lps)[:3, 2]
    try:
        rate = np.linalg.norm(np.linalg.solve(source.ijk_to_lps[:3, :3], normal))
    except np.linalg.LinAlgError as exc:
        raise SegmentationValidationError('invalid-mask-grid', 'Source grid is singular.') from exc
    if not np.isfinite(rate) or rate <= 0:
        raise SegmentationValidationError('invalid-mask-grid', 'Source directional spacing is invalid.')
    return float(1 / rate)


def native_slice_index(pixel_to_ijk):
    """Return the fixed source index for a native-axis plane, independent of display orientation."""
    xy = pixel_to_ijk[:3, :2]
    scale = np.linalg.norm(xy, axis=0)
    fixed = np.flatnonzero(np.all(np.abs(xy) <= scale * 1e-10, axis=1))
    if len(fixed) != 1:
        return None
    axis = int(fixed[0])
    return axis, int(np.floor(pixel_to_ijk[axis, 3] + .5 + 1e-10))


def _slice(source, plane, layers, revision=0, mask_epoch=0, stable_phase_key=None):
    return MaskSlice(source.key, source.fingerprint, plane.frame_id, plane.sample_id, plane.confirmation_id,
                     plane.geometry_revision, revision, plane.width, plane.height,
                     plane.pixel_to_lps, plane.thickness_mm, tuple(layers), mask_epoch, stable_phase_key)


def sample_masks(source: SourceSnapshot, masks: tuple[MaskRecord, ...], plane: ConfirmedMaskPlane) -> MaskSlice:
    if source.key != plane.source_key:
        raise SegmentationValidationError('mask-source-mismatch', 'Plane belongs to another source.')
    if plane.width * plane.height * len(masks) > MAX_SLICE_BYTES or len(masks) > 128:
        raise SegmentationValidationError('mask-slice-limit', 'Mask slice exceeds the bounded response size.')
    for mask in masks:
        _validate_mask(source, mask)
    transform = np.linalg.solve(source.ijk_to_lps, np.asarray(plane.pixel_to_lps))
    native = native_slice_index(transform)
    output = [np.zeros((plane.height, plane.width), np.uint8) for _ in masks]
    # Bound coordinate temporaries independently of plane height and organ count.
    for start in range(0, plane.height, 64):
        stop = min(start + 64, plane.height)
        yy, xx = np.mgrid[start:stop, :plane.width]
        ijk = transform[:3, 0, None, None] * xx + transform[:3, 1, None, None] * yy + transform[:3, 3, None, None]
        indices = np.floor(ijk + .5).astype(np.int64)[::-1]
        if native is not None:
            indices[2 - native[0]].fill(native[1])
        inside = np.all((indices >= 0) & (indices < np.asarray(source.hu_zyx.shape)[:, None, None]), axis=0)
        for mask, layer in zip(masks, output):
            local = indices - np.asarray(mask.offset_zyx)[:, None, None]
            valid = inside & np.all((local >= 0) & (local < np.asarray(mask.voxels_zyx.shape)[:, None, None]), axis=0)
            layer[start:stop][valid] = mask.voxels_zyx[tuple(local[:, valid])]
    return _slice(source, plane, [MaskLayer(m.id, m.revision, data.tobytes()) for m, data in zip(masks, output)])


def _ticket(series):
    owner = series_registry.get(series.source_series_id, workspace_id=series.workspace_id) if series.is_virtual else series
    return (_generation(owner), series.workspace_id, series.series_id, series.source_series_id, series.modality,
            series.is_image_series, series.four_d_phase_sort_value,
            tuple(sorted((str(i.path), i.sop_instance_uid, _file_stamp(i.path)) for i in series.instances)))


def _state(view):
    group = view.view_group
    if group is None:
        _conflict('mask-plane-unconfirmed')
    # Deliberately exclude all window, canvas, pan/zoom and threshold state.
    return repr((view.series_id, view.view_type, group.group_id, group.mpr_sampling_revision,
                 group.active_viewport if view.view_type == 'MPR' else None,
                 group.axial_index, group.coronal_index, group.sagittal_index,
                 group.mpr_cursor, group.mpr_crosshair_angles, group.mpr_crosshair_mode,
                 group.mpr_independent_plane_normals, group.mpr_reference_center,
                 group.mpr_use_display_basis_for_cursor_offsets,
                 group.mpr_model_rotation_world, group.mpr_model_rotation_pivot_world, group.mpr_mip))


@dataclass(frozen=True)
class _FrameStart:
    workspace: str
    view_id: str
    view_ref: object
    ticket: tuple
    state: str
    lifetime: str
    revision: int


@dataclass(frozen=True)
class _Frame:
    start: _FrameStart
    reference: MaskPlaneReference
    width: int
    height: int
    matrix: tuple


class MaskSamplingService:
    def __init__(self, store=segmentation_store):
        self.store = store
        self._lock = RLock()
        self._capture_lock = RLock()
        self._frames = OrderedDict()
        self._sources = OrderedDict()
        self._layers = OrderedDict()
        self._lifetimes = {}
        self._releasing = set()
        self._mutating = {}

    def clear(self):
        with self._lock:
            self._frames.clear()
            self._sources.clear()
            self._layers.clear()
            self._lifetimes.clear()

    def cache_info(self):
        with self._lock:
            return dict(frames=len(self._frames), sources=len(self._sources), layers=len(self._layers),
                        source_bytes=sum(s.hu_zyx.nbytes for s in self._sources.values()),
                        layer_bytes=sum(len(v.data) for v in self._layers.values()))

    def prune_sources(self):
        """Called after registry removal, never from inside a registry lock."""
        with self._lock:
            stale = set()
            for ticket, source in tuple(self._sources.items()):
                try:
                    current = series_registry.get(source.key.series_id, workspace_id=source.key.workspace_id)
                    valid = _ticket(current) == ticket
                except (HTTPException, SegmentationValidationError, OSError):
                    valid = False
                if not valid:
                    self._sources.pop(ticket)
                    stale.add(source.key)
            for key, frame in tuple(self._frames.items()):
                try:
                    self._check(frame.start)
                except (HTTPException, SegmentationValidationError, OSError):
                    self._frames.pop(key)
            live_samples = {frame.reference.sample_id for frame in self._frames.values()}
            self._layers = OrderedDict((k, v) for k, v in self._layers.items()
                                       if k[0] not in stale and k[1] in live_samples)

    @contextmanager
    def release(self, workspace):
        with self._lock:
            self._releasing.add(workspace)
            self._lifetimes[workspace] = uuid4().hex
            self._frames = OrderedDict((k, v) for k, v in self._frames.items() if v.start.workspace != workspace)
            self._sources = OrderedDict((k, v) for k, v in self._sources.items() if v.key.workspace_id != workspace)
            self._layers = OrderedDict((k, v) for k, v in self._layers.items() if k[0].workspace_id != workspace)
        try:
            yield
        except BaseException:
            raise
        else:
            with self._lock:
                self._releasing.discard(workspace)

    @contextmanager
    def mutation(self, view, *, presented_frame=None):
        key = view.view_group.group_id if view.view_group else view.view_id
        with self._lock:
            if presented_frame is not None:
                confirmation, revision = presented_frame
                if not confirmation:
                    _conflict('mask-plane-unconfirmed')
                self._lookup(view, view.view_id, revision, confirmation)
            self._mutating[key] = self._mutating.get(key, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                self._mutating[key] -= 1
                if not self._mutating[key]:
                    self._mutating.pop(key)

    def _target(self, workspace, view_id):
        view = view_registry.get(view_id, workspace_id=workspace)
        series = series_registry.get(view.series_id, workspace_id=workspace)
        if view.view_type not in ('MPR', 'AX', 'COR', 'SAG') or str(series.modality).upper() != 'CT':
            _conflict('unsupported-target')
        if view.mpr_mip.enabled:
            _conflict('projection-unsupported')
        key = view.view_group.group_id if view.view_group else view.view_id
        if workspace in self._releasing or key in self._mutating:
            _conflict('mask-plane-unconfirmed')
        return view, series

    def begin_frame(self, view):
        try:
            with self._lock:
                current, series = self._target(view.workspace_id, view.view_id)
                if _state(current) != _state(view):
                    _conflict()
                lifetime = self._lifetimes.setdefault(view.workspace_id, uuid4().hex)
                return _FrameStart(view.workspace_id, view.view_id, weakref.ref(current), _ticket(series),
                                   _state(view), lifetime, view.view_group.mpr_sampling_revision), None
        except (HTTPException, SegmentationValidationError, OSError) as exc:
            return None, exc.detail if isinstance(exc, HTTPException) else 'source-not-current'

    def _check(self, start):
        view, series = self._target(start.workspace, start.view_id)
        if (self._lifetimes.get(start.workspace) != start.lifetime or view is not start.view_ref()
                or _state(view) != start.state or _ticket(series) != start.ticket):
            _conflict()
        return series

    def finish_frame(self, start, matrix, width, height, *, frame_id=None, image_bytes=None):
        if start is None:
            return None, 'mask-plane-unconfirmed'
        try:
            matrix = tuple(tuple(float(v) for v in row) for row in _matrix(matrix))
            if width * height > MAX_PLANE_PIXELS:
                _conflict('mask-plane-limit')
            # Stable across both transports and every display-only operation.
            identity = json.dumps((start.lifetime, start.view_id, start.ticket, start.state, matrix, width, height),
                                  sort_keys=True, default=str).encode()
            sample_id = hashlib.sha256(identity).hexdigest()
            frame_id = frame_id or hashlib.sha256(sample_id.encode() + image_bytes).hexdigest()
            with self._lock, self.store.publication_guard(start.workspace), \
                    series_registry.publication_guard(), view_registry.publication_guard():
                self._check(start)
                epoch = self.store.workspace_revision(start.workspace)
                confirmation = hashlib.sha256(f'{sample_id}:{frame_id}:{epoch}'.encode()).hexdigest()
                ref = MaskPlaneReference(confirmationId=confirmation, sampleId=sample_id, frameId=frame_id,
                                         geometryRevision=start.revision, maskEpoch=epoch)
                self._frames[confirmation] = _Frame(start, ref, width, height, matrix)
                self._frames.move_to_end(confirmation)
                while len(self._frames) > MAX_FRAMES:
                    self._frames.popitem(last=False)
            return ref, None
        except (HTTPException, SegmentationValidationError, OSError) as exc:
            return None, exc.detail if isinstance(exc, HTTPException) else 'source-not-current'

    def _lookup(self, access, view_id, expected_geometry_revision, confirmation_id=None):
        with self._lock:
            frame = self._frames.get(confirmation_id) if confirmation_id else next(
                (f for f in reversed(self._frames.values()) if f.start.view_id == view_id), None)
            if (frame is None or frame.start.workspace != access.workspace_id or frame.start.view_id != view_id
                    or frame.reference.geometry_revision != expected_geometry_revision):
                _conflict('mask-plane-unconfirmed')
            self._check(frame.start)
            return frame

    def _source(self, frame):
        with self._capture_lock:
            with self._lock:
                series = self._check(frame.start)
                source = self._sources.get(frame.start.ticket)
            if source is None:
                source = capture_source(series, phase_id=series.series_id if series.is_virtual else None)
            assert_source_current(source, series)
            return source

    def _plane(self, frame, source):
        ref = frame.reference
        return ConfirmedMaskPlane(frame.start.view_id, source.key, ref.frame_id, ref.geometry_revision,
            frame.width, frame.height, frame.matrix, sampling_thickness(source, frame.matrix),
            sample_id=ref.sample_id, confirmation_id=ref.confirmation_id)

    def resolve_mask_plane(self, access, view_id, expected_geometry_revision, *, confirmation_id=None, app=None):
        if app is None:
            from app.main import fastapi_app
            app = fastapi_app
        with local_ai_access_guard(app, access):
            pass
        frame = self._lookup(access, view_id, expected_geometry_revision, confirmation_id)
        source = self._source(frame)
        with self._lock, series_registry.publication_guard(), view_registry.publication_guard():
            self._check(frame.start)
            with local_ai_access_guard(app, access):
                return self._plane(frame, source)

    def sample(self, app, access, request):
        with local_ai_access_guard(app, access):
            pass
        frame = self._lookup(access, request.view_id, request.expected_geometry_revision, request.confirmation_id)
        if frame.reference.frame_id != request.frame_id:
            _conflict()
        source = self._source(frame)
        if source.key.data_revision != request.expected_source_revision:
            _conflict('source-not-current')
        with self.store.publication_guard(access.workspace_id):
            collection = self.store.list(source.key)
            mask_epoch = self.store.workspace_revision(access.workspace_id)
        if collection.revision != request.expected_collection_revision:
            _conflict('collection-revision-conflict')
        masks = collection.masks
        if request.mask_ids is not None:
            ids = set(request.mask_ids)
            if len(ids) != len(request.mask_ids) or not ids <= {m.id for m in masks}:
                _conflict('mask-not-current')
            masks = tuple(m for m in masks if m.id in ids)
        plane = self._plane(frame, source)
        if len(masks) > 128 or plane.width * plane.height * len(masks) > MAX_SLICE_BYTES:
            _conflict('mask-slice-limit')
        keys = [(source.key, plane.sample_id, m.id, m.revision) for m in masks]
        with self._lock:
            cached = {key: self._layers[key] for key in keys if key in self._layers}
        missing = tuple(m for m, key in zip(masks, keys) if key not in cached)
        sampled = sample_masks(source, missing, plane) if missing else _slice(source, plane, ())
        by_id = {layer.mask_id: layer for layer in sampled.layers}
        layers = tuple(cached[key] if key in cached else by_id[m.id] for m, key in zip(masks, keys))
        # Recheck content after expensive work, then pin ownership through cache publication.
        series = series_registry.get(source.key.series_id, workspace_id=access.workspace_id)
        assert_source_current(source, series)
        view = view_registry.get(request.view_id, workspace_id=access.workspace_id)
        version, phase_key = view_registry.phase_key_for_sample(view, series)
        with self._lock, self.store.publication_guard(access.workspace_id), \
                series_registry.publication_guard(), view_registry.publication_guard():
            self._check(frame.start)
            if phase_key and version is not series_registry.registration_version(access.workspace_id):
                phase_key = None
            if (self.store.list(source.key).revision != collection.revision
                    or self.store.workspace_revision(access.workspace_id) != mask_epoch):
                _conflict('collection-revision-conflict')
            with local_ai_access_guard(app, access):
                for key, layer in zip(keys, layers):
                    if len(layer.data) <= MAX_CACHE_BYTES:
                        self._layers[key] = layer
                        self._layers.move_to_end(key)
                while len(self._layers) > MAX_LAYERS or sum(len(v.data) for v in self._layers.values()) > MAX_CACHE_BYTES:
                    self._layers.popitem(last=False)
                if source.hu_zyx.nbytes <= MAX_SOURCE_CACHE_BYTES:
                    self._sources[frame.start.ticket] = source
                    self._sources.move_to_end(frame.start.ticket)
                while len(self._sources) > MAX_SOURCES or sum(s.hu_zyx.nbytes for s in self._sources.values()) > MAX_SOURCE_CACHE_BYTES:
                    self._sources.popitem(last=False)
                return _slice(source, plane, layers, collection.revision, mask_epoch, phase_key)

    def descriptor(self, app, access, view_id, confirmation_id, frame_id, expected_geometry_revision):
        with local_ai_access_guard(app, access):
            pass
        frame = self._lookup(access, view_id, expected_geometry_revision, confirmation_id)
        if frame.reference.frame_id != frame_id:
            _conflict('mask-plane-unconfirmed')
        with self._lock:
            series = self._check(frame.start)
        phase = series.series_id if series.is_virtual else None
        key = read_source_key(series, phase_id=phase)
        if read_source_key(series, phase_id=phase) != key:
            _conflict('source-not-current')
        with self._lock, self.store.publication_guard(access.workspace_id), \
                series_registry.publication_guard(), view_registry.publication_guard():
            self._check(frame.start)
            with local_ai_access_guard(app, access):
                return (key, self.store.list(key), self.store.workspace_revision(access.workspace_id),
                        frame.reference, self.store.history_availability(key))

    def list(self, app, access, view_id, expected_source_revision):
        with local_ai_access_guard(app, access):
            pass
        with self._lock:
            view, _ = self._target(access.workspace_id, view_id)
            start, _ = self.begin_frame(view)
            if start is None:
                _conflict()
        # Listing is source metadata, not a statement that an image was presented.
        frame = _Frame(start, None, 0, 0, ())
        source = self._source(frame)
        if source.key.data_revision != expected_source_revision:
            _conflict('source-not-current')
        with self._lock, self.store.publication_guard(access.workspace_id), \
                series_registry.publication_guard(), view_registry.publication_guard():
            self._check(start)
            with local_ai_access_guard(app, access):
                return source.key, self.store.list(source.key)


mask_sampling = MaskSamplingService()


def resolve_mask_plane(access, view_id: str, expected_geometry_revision: int, **kwargs) -> ConfirmedMaskPlane:
    return mask_sampling.resolve_mask_plane(access, view_id, expected_geometry_revision, **kwargs)
