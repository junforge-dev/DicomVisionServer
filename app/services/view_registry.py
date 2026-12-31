from dataclasses import dataclass, replace
from threading import RLock
from uuid import uuid4
from weakref import ReferenceType, ref

from fastapi import HTTPException

from app.core import (
    FUSION_PANE_CT_AXIAL,
    FUSION_PANE_OVERLAY_AXIAL,
    FUSION_PANE_PET_AXIAL,
    FUSION_PANE_PET_CORONAL_MIP,
    MPR_VIEWPORT_AXIAL,
    MPR_VIEWPORT_CORONAL,
    MPR_VIEWPORT_SAGITTAL,
)
from app.core.logging import get_logger
from app.core.workspace import DEFAULT_WORKSPACE_ID, normalize_workspace_id
from app.models.viewer import SeriesRecord, ViewRecord
from app.schemas.view import ViewCreateRequest, ViewCreateResponse
from app.services.dicom_compatibility import get_series_volume_compatibility
from app.services.registration_recovery import UploadViewGroup
from app.services.four_d_service import four_d_service, require_phase_source
from app.services.legacy_export_frames import ExportFrame, ExportFrameCache
from app.services.series_references import require_compatible_fusion_sources
from app.services.series_registry import series_registry
from app.services.view_group_registry import view_group_registry

logger = get_logger(__name__)


def _resolve_mpr_active_viewport(view_type: str) -> str:
    if view_type == "COR":
        return MPR_VIEWPORT_CORONAL
    if view_type == "SAG":
        return MPR_VIEWPORT_SAGITTAL
    return MPR_VIEWPORT_AXIAL


FUSION_VIEW_TYPE_TO_PANE_ROLE = {
    "FusionCTAxial": FUSION_PANE_CT_AXIAL,
    "FusionPETAxial": FUSION_PANE_PET_AXIAL,
    "FusionOverlayAxial": FUSION_PANE_OVERLAY_AXIAL,
    "FusionPETCoronalMip": FUSION_PANE_PET_CORONAL_MIP,
}
VOLUME_VIEW_TYPES = {"MPR", "AX", "COR", "SAG", "3D"}


@dataclass(frozen=True)
class _PhaseBinding:
    view: ReferenceType[ViewRecord]
    root_id: str
    member_id: str
    root_owner: ReferenceType[SeriesRecord]
    member_owner: ReferenceType[SeriesRecord]
    key: str
    version: object
    verified: bool


def _registration_owner(record: SeriesRecord, records: list[SeriesRecord]) -> SeriesRecord | None:
    # Manifest/preview requests rematerialize virtual members of the same registration.
    if not record.is_virtual:
        return record
    return next((r for r in records if r.series_id == record.source_series_id and not r.is_virtual), None)


def _is_ct_series(series) -> bool:
    return str(series.modality or "").strip().upper() == "CT"


def _is_pet_series(series) -> bool:
    return str(series.modality or "").strip().upper() in {"PT", "PET"}


def _resolve_fusion_pair(primary_series_id: str, secondary_series_id: str, workspace_id: str):
    primary = series_registry.get(primary_series_id, workspace_id=workspace_id)
    secondary = series_registry.get(secondary_series_id, workspace_id=workspace_id)
    if _is_pet_series(primary) and _is_ct_series(secondary):
        primary, secondary = secondary, primary
    if not _is_ct_series(primary) or not _is_pet_series(secondary):
        raise HTTPException(status_code=400, detail="PET/CT fusion requires one CT series and one PT/PET series")
    require_compatible_fusion_sources(primary, secondary)
    return primary, secondary


def _check_selected_source(series: SeriesRecord, expected: str | None) -> None:
    if expected is not None and series.registered_version != expected:
        raise HTTPException(409, {"code": "source-changed"})


def _require_volume_compatible(series: SeriesRecord) -> None:
    compatibility = get_series_volume_compatibility(series)
    if not compatibility.supported:
        raise HTTPException(422, compatibility.blocked_reason or "The series cannot be used for volume display.")


def _source_changed(view: ViewRecord) -> bool:
    # Registration bumps this counter for changed pixels on either source,
    # including removal and withdrawal of a member of a 4D acquisition.
    return view.pin_source and bool(view.source_revision)


class ViewRegistry:
    def publication_guard(self):
        """Pin target ownership after the series guard, never during rendering."""
        return self._publication_lock

    def __init__(self) -> None:
        self._publication_lock = RLock()
        self._view_by_id: dict[str, ViewRecord] = {}
        self._phase_bindings: dict[str, _PhaseBinding] = {}
        self._export_frames = ExportFrameCache()
        self._lock = RLock()

    def create(self, payload: ViewCreateRequest, workspace_id: str = DEFAULT_WORKSPACE_ID) -> ViewCreateResponse:
        normalized_workspace_id = normalize_workspace_id(workspace_id)
        is_fusion_view = payload.view_type in FUSION_VIEW_TYPE_TO_PANE_ROLE
        if is_fusion_view:
            if not payload.secondary_series_id:
                raise HTTPException(status_code=400, detail="PET/CT fusion requires secondarySeriesId")
            ct_series, pet_series = _resolve_fusion_pair(
                payload.series_id,
                payload.secondary_series_id,
                normalized_workspace_id,
            )
            records_to_open = (ct_series, pet_series)
            first, second = records_to_open if ct_series.series_id == payload.series_id else (pet_series, ct_series)
            _check_selected_source(first, payload.expected_data_version)
            _check_selected_source(second, payload.expected_secondary_data_version)
            _require_volume_compatible(ct_series)
            _require_volume_compatible(pet_series)
            create_series_id = ct_series.series_id
            create_secondary_series_id = pet_series.series_id
        else:
            series = series_registry.get(payload.series_id, workspace_id=normalized_workspace_id)
            if payload.expected_secondary_data_version is not None:
                raise HTTPException(422, "A secondary version requires a paired view.")
            records_to_open = (series,)
            _check_selected_source(series, payload.expected_data_version)
            if payload.view_type == "PET" and not _is_pet_series(series):
                raise HTTPException(status_code=400, detail="PET view requires a PT/PET series")
            if payload.view_type in VOLUME_VIEW_TYPES:
                _require_volume_compatible(series)
            elif any(instance.requires_frame_decoding for instance in series.instances):
                raise HTTPException(422, "Enhanced or multi-frame DICOM is not supported yet.")
            create_series_id = payload.series_id
            create_secondary_series_id = payload.secondary_series_id

        root_owner = member_owner = None
        key = None
        phase_view = payload.view_type in {"MPR", "AX", "COR", "SAG"} and bool(
            payload.four_d_source_series_id or payload.expected_stable_phase_key)
        if phase_view:
            require_phase_source(series)
        if phase_view and payload.four_d_source_series_id:
            version, records = series_registry.registration_snapshot(normalized_workspace_id)
            root = next((r for r in records if r.series_id == payload.four_d_source_series_id), None)
            if root is not None:
                require_phase_source(root)
            if root is not None and payload.expected_stable_phase_key and any(r is series for r in records):
                key = four_d_service.resolve_stable_phase_key(root.series_id, series.series_id, records)
                root_owner = _registration_owner(root, records)
                member_owner = _registration_owner(series, records)

        # Registration and publication use the same lock order. Keep the
        # potentially expensive compatibility checks outside these locks.
        with series_registry.publication_guard(), self._publication_lock, self._lock:
            if any(
                series_registry.get(record.series_id, workspace_id=normalized_workspace_id) is not record
                for record in records_to_open
            ):
                raise HTTPException(409, {"code": "source-changed"})
            view = ViewRecord(
                view_id=str(uuid4()),
                series_id=create_series_id,
                view_type=payload.view_type,
                workspace_id=normalized_workspace_id,
                secondary_series_id=create_secondary_series_id,
                source_revision=0,
                pin_source=payload.expected_data_version is not None or payload.expected_secondary_data_version is not None,
                uses_four_d_source=phase_view,
                fusion_pane_role=payload.fusion_pane_role
                or FUSION_VIEW_TYPE_TO_PANE_ROLE.get(payload.view_type),
            )
            if payload.view_type in {"MPR", "AX", "COR", "SAG"}:
                view.view_group = view_group_registry.get_or_create_mpr_group_for_series(
                    payload.series_id,
                    active_viewport=_resolve_mpr_active_viewport(payload.view_type),
                    source_version=payload.expected_data_version,
                    view_group_key=payload.view_group_key,
                    workspace_id=normalized_workspace_id,
                )
            elif is_fusion_view and create_secondary_series_id is not None:
                view.view_group = view_group_registry.get_or_create_fusion_group_for_pair(
                    create_series_id,
                    create_secondary_series_id,
                    view_group_key=payload.view_group_key,
                    workspace_id=normalized_workspace_id,
                )
            self._view_by_id[view.view_id] = view
            if root_owner and member_owner and version is not None and key and key == payload.expected_stable_phase_key:
                self._phase_bindings[view.view_id] = _PhaseBinding(
                    ref(view), root.series_id, series.series_id, ref(root_owner), ref(member_owner), key, version, True)
        logger.info(
            "create view view_id=%s series_id=%s view_type=%s workspace_id=%s view_group_key=%s group_id=%s",
            view.view_id,
            view.series_id,
            view.view_type,
            view.workspace_id,
            payload.view_group_key,
            view.view_group.group_id if view.view_group is not None else None,
        )
        return ViewCreateResponse(viewId=view.view_id)

    def phase_key_for_sample(self, view: ViewRecord, member: SeriesRecord) -> tuple[object | None, str | None]:
        """Resolve outside publication locks. Caller must pin and recheck the version."""
        with self._lock:
            binding = self._phase_bindings.get(view.view_id)
        if (binding is None or binding.view() is not view or binding.member_id != member.series_id
                or view.series_id != member.series_id or view.workspace_id != member.workspace_id):
            return None, None
        version = series_registry.registration_version(view.workspace_id)
        if version is binding.version:
            return version, binding.key if binding.verified else None
        version, records = series_registry.registration_snapshot(view.workspace_id)
        root = next((r for r in records if r.series_id == binding.root_id), None)
        root_owner, member_owner = binding.root_owner(), binding.member_owner()
        if version is None:
            return None, None
        verified = (root is not None and root_owner is not None and member_owner is not None
                    and any(r is member for r in records)
                    and _registration_owner(root, records) is root_owner
                    and _registration_owner(member, records) is member_owner
                    and four_d_service.resolve_stable_phase_key(root.series_id, member.series_id, records) == binding.key)
        with self._lock:
            if self._phase_bindings.get(view.view_id) is binding:
                self._phase_bindings[view.view_id] = replace(binding, version=version, verified=verified)
        return version, binding.key if verified else None

    def get(self, view_id: str, workspace_id: str | None = None) -> ViewRecord:
        with self._lock:
            view = self.get_for_close(view_id, workspace_id)
            if _source_changed(view):
                raise HTTPException(409, {"code": "source-changed"})
            return view

    def get_for_close(self, view_id: str, workspace_id: str | None = None) -> ViewRecord:
        """An obsolete view still belongs to its workspace until explicitly closed."""
        with self._lock:
            view = self._view_by_id.get(view_id)
            normalized_workspace_id = normalize_workspace_id(workspace_id) if workspace_id is not None else None
            if view is None or (
                normalized_workspace_id is not None and view.workspace_id != normalized_workspace_id
            ):
                raise HTTPException(status_code=404, detail="viewId not found")
            return view

    def publish_export_frame(self, frame: ExportFrame) -> str | None:
        # create() allocates a fresh UUID per view. A late render cannot
        # repopulate a closed view or attach to a replacement view.
        with self._lock:
            view = self._view_by_id.get(frame.view_id)
            if view is None or _source_changed(view):
                return None
            return self._export_frames.put(frame)

    def get_export_frame(self, view_id: str, workspace_id: str | None, token: str) -> tuple[ExportFrame, str]:
        workspace = normalize_workspace_id(workspace_id)
        with self._lock:
            frame = self._export_frames.frames.get(token)
            view = self._view_by_id.get(view_id)
            if frame is None or frame.view_id != view_id or view is None or view.workspace_id != workspace or _source_changed(view):
                raise HTTPException(409, "Export frame unavailable; present a new settled frame")
            return frame, view.view_type

    def delete(self, view_id: str, workspace_id: str | None = None) -> ViewRecord:
        with self._publication_lock, self._lock:
            view = self.get_for_close(view_id, workspace_id=workspace_id)
            self._view_by_id.pop(view_id, None)
            self._phase_bindings.pop(view_id, None)
            self._export_frames.discard_view(view_id)
            return view

    def list_all(self, workspace_id: str | None = None) -> list[ViewRecord]:
        with self._lock:
            normalized_workspace_id = normalize_workspace_id(workspace_id) if workspace_id is not None else None
            return [
                view
                for view in self._view_by_id.values()
                if normalized_workspace_id is None or view.workspace_id == normalized_workspace_id
            ]

    def edited_series_ids(self, workspace_id: str, groups: tuple[UploadViewGroup, ...] = ()) -> set[str]:
        """A changed companion pane can close a whole compare or layout tab."""
        edited = [view for view in self.list_all(workspace_id)
                  if not _source_changed(view) and (view.measurements or view.annotations)]
        ids = {sid for view in edited for sid in (view.series_id, view.secondary_series_id) if sid}
        edited_views = {view.view_id for view in edited}
        for group in groups:
            if group.has_local_edits or not group.view_ids.isdisjoint(edited_views):
                ids.update(group.series_ids)
        return ids

    def list_view_group(self, group_id: str, workspace_id: str | None = None) -> list[ViewRecord]:
        with self._lock:
            normalized_workspace_id = normalize_workspace_id(workspace_id) if workspace_id is not None else None
            return [
                view
                for view in self._view_by_id.values()
                if view.view_group is not None
                and not _source_changed(view)
                and view.view_group.group_id == group_id
                and (normalized_workspace_id is None or view.workspace_id == normalized_workspace_id)
            ]

    def delete_workspace(self, workspace_id: str) -> list[ViewRecord]:
        normalized_workspace_id = normalize_workspace_id(workspace_id)
        with self._publication_lock, self._lock:
            views = [view for view in self._view_by_id.values() if view.workspace_id == normalized_workspace_id]
            for view in views:
                self._view_by_id.pop(view.view_id, None)
                self._phase_bindings.pop(view.view_id, None)
                self._export_frames.discard_view(view.view_id)
            return views


view_registry = ViewRegistry()
