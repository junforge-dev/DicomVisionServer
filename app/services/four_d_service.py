from __future__ import annotations

import hashlib
import io
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pydicom
from fastapi import HTTPException
from PIL import Image
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from app.core.logging import get_logger
from app.core.patient_identity import is_linkable_uid
from app.core.source_file import FileStamp
from app.core.workspace import DEFAULT_WORKSPACE_ID, WORKSPACE_QUERY_PARAM, normalize_workspace_id
from app.models.viewer import InstanceRecord, SeriesRecord
from app.schemas.dicom import FourDPhaseItem, FourDPhasesResponse, SeriesSummary, SeriesViewCapability
from app.services.dicom_compatibility import get_instances_volume_compatibility
from app.services.dicom_cache import CachedDicom, dicom_cache
from app.services.mr_display import apply_scalar_window
from app.services.gated_ct import GATED_DESCRIPTION, source_signature
from app.services.dicom_geometry import (
    build_standardized_volume, get_dataset_orientation, get_dataset_position, get_standardized_axis_mapping,
)


logger = get_logger(__name__)

MPR_AXIAL = "mpr-ax"
MPR_CORONAL = "mpr-cor"
MPR_SAGITTAL = "mpr-sag"
MAX_PREVIEW_SLICES = 96
PREVIEW_SIZE = (320, 320)

_PERCENT_PHASE_RE = re.compile(
    r"(?<!\d)(100(?:\.0+)?|[0-9]{1,2}(?:\.\d+)?)[\s_-]*(?:[%\uFF05\uFE6A]|pct\b|percent\b)",
    re.IGNORECASE,
)
_NAMED_PHASE_RE = re.compile(
    r"(?<![a-zA-Z0-9])(?:phase|ph)[\s_:#-]*(\d{1,3}(?:\.\d+)?)(?![a-zA-Z0-9])",
    re.IGNORECASE,
)
_SHORT_PHASE_RE = re.compile(r"(?<![a-zA-Z0-9])p[\s_-]*(\d{1,3})(?![a-zA-Z0-9])", re.IGNORECASE)
_FIRST_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_DICOM_UID_RE = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))*")


@dataclass(frozen=True)
class PhaseValue:
    sort_value: float
    label_value: str
    source: str


@dataclass(frozen=True)
class PhaseCandidate:
    series: SeriesRecord
    phase: PhaseValue


@dataclass(frozen=True)
class PhaseEntry:
    phase: PhaseValue
    series_id: str | None
    instances: list[InstanceRecord]
    ambiguous: bool = False


def _unique_series(records: list[SeriesRecord]) -> dict[str, SeriesRecord | None]:
    by_id: dict[str, SeriesRecord | None] = {}
    for record in records:
        # A mixed snapshot cannot attest that the retained phases are the entire cycle.
        if record.workspace_id != records[0].workspace_id:
            return {}
        by_id[record.series_id] = None if record.series_id in by_id else record
    return by_id


def _digest(parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode("ascii")).hexdigest()


def _valid_uid(uid: str | None) -> bool:
    # The stable-key path checks every SOP. Skip constructing a UID object per slice.
    return (isinstance(uid, str) and len(uid) <= 64 and "." in uid
            and bool(uid.strip("0.")) and _DICOM_UID_RE.fullmatch(uid) is not None)


PHASE_GEOMETRY_REQUIRED = (
    "4D MPR requires compatible volume orientations in the same patient frame. "
    "When all FrameOfReferenceUIDs are absent, only identical source grids can be synchronized."
)


PHASE_SOURCE_CONFLICT = (
    "Conflicting copies of a DICOM instance prevent 4D playback. Verify the original files "
    "and load a single complete source in a new workspace."
)


def require_phase_source(*records: SeriesRecord) -> None:
    if any(record.phase_source_conflict for record in records):
        raise HTTPException(422, PHASE_SOURCE_CONFLICT)


def _conflict_capability() -> SeriesViewCapability:
    return SeriesViewCapability(supported=False, blockedCode="phase-source-conflict",
                                blockedReason=PHASE_SOURCE_CONFLICT)


def same_phase_owner(records: Iterable[SeriesRecord]) -> bool:
    """A shared folder, date or phase label is not evidence of a shared study."""
    owner = None
    for series in records:
        if (series.phase_source_conflict or series.invalid_phase_identity or series.patient_id_scope is None
                or not is_linkable_uid(series.study_instance_uid)):
            return False
        current = (series.workspace_id, series.study_instance_uid, series.patient_id,
                   series.patient_id_issuer, series.patient_id_scope, series.patient_name)
        if owner is not None and owner != current:
            return False
        owner = current
    return owner is not None


def compatible_phase_geometry(phases: Iterable[list[InstanceRecord]]) -> bool:
    """Check the relationship between individually reconstructible MPR volumes."""
    phases = list(phases)
    if not phases or not all(phases):
        return False
    frames = set()
    for phase in phases:
        for item in phase:
            pos, iop, spacing = item.image_position_patient, item.image_orientation_patient, item.pixel_spacing
            if (not item.rows or not item.columns or not pos or len(pos) != 3 or not iop or len(iop) != 6
                    or not spacing or len(spacing) != 2 or min(spacing) <= 0
                    or not all(map(math.isfinite, (*pos, *iop, *spacing)))):
                return False
            frames.add(item.frame_of_reference_uid)
    if frames == {None}:
        # Legacy exports without a named patient frame: retain index-aligned playback only.
        def grid(phase):
            return sorted((i.rows, i.columns, i.image_position_patient, i.image_orientation_patient,
                           i.pixel_spacing) for i in phase)
        first = grid(phases[0])
        if not all(grid(phase) == first for phase in phases[1:]):
            return False
    elif len(frames) != 1 or not is_linkable_uid(next(iter(frames))):
        return False

    reference_axes = None
    for phase in phases:
        iop = phase[0].image_orientation_patient
        if iop is None or len(iop) != 6:
            return False
        mapping = get_standardized_axis_mapping(np.asarray(iop))
        if mapping is None:
            return False
        # Plane roll is derived from canonical volume axes, not from the voxel spacing or origin.
        raw = (mapping.slice_direction, mapping.column_direction, mapping.row_direction)
        axes = np.array([raw[index] * sign for index, sign in zip(mapping.transpose_order, mapping.canonical_signs)])
        if reference_axes is not None and not np.allclose(reference_axes, axes, rtol=0, atol=1e-6):
            return False
        reference_axes = axes
    return True


def _instance_frames(instances: list[InstanceRecord]) -> dict[str, int] | None:
    # A registry instance denotes the entire SOP (frames 1..N), never a slice ordinal.
    frames = {}
    for instance in instances:
        sop = instance.sop_instance_uid
        count = 1 if instance.number_of_frames is None else instance.number_of_frames
        if not sop or not _valid_uid(sop) or sop in frames or type(count) is not int or count < 1:
            return None
        frames[sop] = count
    return frames or None


class FourDService:
    @staticmethod
    def _gated_ct_description(series: SeriesRecord) -> re.Match[str] | None:
        if series.modality != "CT" or not series.is_image_series:
            return None
        return GATED_DESCRIPTION.fullmatch((series.series_description or "").strip())

    def refresh_source_conflicts(self, records: list[SeriesRecord]) -> set[str]:
        """Mark conflicts before choosing a preferred copy or binding virtual phases."""
        keys: set[tuple[Any, ...]] = set()
        blocked: set[str] = set()
        for record in records:
            if not record.is_image_series or not record.ambiguous_sop_instance_uids:
                continue
            if self._detect_series_phase(record) is not None:
                blocked.add(record.series_id)
                keys.update(self._build_multi_series_group_keys(record))
            elif len(self._group_instances_by_dataset_phase(record)) >= 2:
                blocked.add(record.series_id)
        if keys:
            for record in records:
                if (record.is_image_series and record.series_id not in blocked
                        and self._detect_series_phase(record) is not None
                        and keys.intersection(self._build_multi_series_group_keys(record))):
                    blocked.add(record.series_id)
        for record in records:
            record.phase_source_conflict = record.series_id in blocked
        return blocked

    def get_four_d_phases(
        self,
        series_id: str,
        series_records: list[SeriesRecord],
        *,
        include_preview_images: bool = False,
        preview_phase_index: int | None = None,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> FourDPhasesResponse:
        target_series = next((series for series in series_records if series.series_id == series_id), None)
        if target_series is None:
            return FourDPhasesResponse(seriesId=series_id, isFourDSeries=False, fourDPhaseCount=0, fourDPhases=[])

        phase_entries = self._resolve_phase_entries(target_series, series_records)
        view_capability = (_conflict_capability() if target_series.phase_source_conflict
                           else self._build_four_d_view_capability(phase_entries))

        if len(phase_entries) < 2:
            return FourDPhasesResponse(
                seriesId=series_id,
                isFourDSeries=False,
                fourDPhaseCount=0,
                fourDPhases=[],
                viewCapability=view_capability,
            )

        phase_items = self._build_phase_items(
            phase_entries,
            stable_keys=self._stable_phase_keys(target_series, phase_entries, _unique_series(series_records)),
            include_preview_images=include_preview_images,
            preview_phase_index=preview_phase_index,
            workspace_id=workspace_id,
        )
        logger.info(
            "4D phase manifest series_id=%s phase_count=%s phase_series_ids=%s",
            series_id,
            len(phase_items),
            [phase.series_id for phase in phase_items],
        )
        return FourDPhasesResponse(
            seriesId=series_id,
            isFourDSeries=True,
            fourDPhaseCount=len(phase_items),
            fourDPhases=phase_items,
            viewCapability=view_capability,
        )

    def resolve_stable_phase_key(
        self, root_series_id: str, member_series_id: str, series_records: list[SeriesRecord]
    ) -> str | None:
        """Resolve a registered member within the same root-relative group used for browsing."""
        by_id = _unique_series(series_records)
        root = by_id.get(root_series_id)
        if root is None or by_id.get(member_series_id) is None:
            return None
        entries = self._resolve_phase_entries(root, series_records)
        return self._stable_phase_keys(root, entries, by_id).get(member_series_id)

    @staticmethod
    def _stable_phase_keys(
        root: SeriesRecord, entries: list[PhaseEntry], by_id: dict[str, SeriesRecord | None]
    ) -> dict[str, str]:
        if len(entries) < 2 or not root.series_id or by_id.get(root.series_id) is not root:
            return {}
        source = by_id.get(root.source_series_id or "") if root.is_virtual else root
        if source is None or source.is_virtual or source.workspace_id != root.workspace_id:
            return {}
        first = by_id.get(entries[0].series_id or "")
        if first is None or not _valid_uid(source.study_instance_uid):
            return {}
        virtual_group = first.is_virtual
        seen_frames: dict[str, int] = {}
        phases: set[float] = set()
        members: dict[str, str] = {}
        for entry in entries:
            record = by_id.get(entry.series_id or "")
            if (
                record is None or not record.series_id or entry.ambiguous
                or record.series_id in members or entry.phase.sort_value in phases
                or record.is_virtual != virtual_group or record.workspace_id != source.workspace_id
                or record.study_instance_uid != source.study_instance_uid
                or not source.matches_patient(record)
                or not _valid_uid(record.series_instance_uid)
            ):
                return {}
            if virtual_group and (
                record.source_series_id != source.series_id or record.series_instance_uid != source.series_instance_uid
            ):
                return {}
            frames = _instance_frames(entry.instances)
            if frames is None or not seen_frames.keys().isdisjoint(frames):
                return {}
            phases.add(entry.phase.sort_value)
            seen_frames.update(frames)
            identity = [record.study_instance_uid, record.series_instance_uid, sorted(frames.items())]
            if record.patient_id_scope:
                identity.append(record.qualified_patient_key)
            members[record.series_id] = _digest(identity)
        if virtual_group and seen_frames != _instance_frames(source.instances):
            return {}
        if (root.is_virtual or not virtual_group) and root.series_id not in members:
            return {}
        group = _digest(["4d-phase-group-v1", sorted(members.values())])
        return {series_id: _digest([group, member]) for series_id, member in members.items()}

    def get_four_d_preview_png(
        self,
        series_id: str,
        series_records: list[SeriesRecord],
        *,
        phase_index: int,
        viewport_key: str,
    ) -> bytes:
        target_series = next((series for series in series_records if series.series_id == series_id), None)
        if target_series is None:
            raise HTTPException(status_code=404, detail="seriesId not found")

        phase_entries = self._resolve_phase_entries(target_series, series_records)
        if len(phase_entries) < 2:
            raise HTTPException(status_code=404, detail="4D phase preview is not available")

        if phase_index < 0 or phase_index >= len(phase_entries):
            raise HTTPException(status_code=404, detail="phaseIndex not found")

        return self._build_phase_viewport_image_png(phase_entries[phase_index].instances, viewport_key)

    def apply_four_d_metadata(
        self,
        summaries: list[SeriesSummary],
        series_records: list[SeriesRecord],
    ) -> None:
        if not summaries or not series_records:
            return

        summaries_by_id = {summary.series_id: summary for summary in summaries}
        for record in series_records:
            if record.phase_source_conflict and (summary := summaries_by_id.get(record.series_id)) is not None:
                summary.is_four_d_series = False
                summary.four_d_phase_count = 0
                summary.four_d_phases = []
                summary.view_capabilities["4d"] = _conflict_capability()
        by_id = _unique_series(series_records)
        self._apply_multi_series_groups(summaries_by_id, series_records, by_id)
        self._apply_single_series_groups(summaries_by_id, series_records, by_id)

    def extract_phase_from_text(self, value: str | None, *aliases: str | None) -> PhaseValue | None:
        return self._extract_phase_from_text(value, *aliases)

    def _apply_multi_series_groups(
        self,
        summaries_by_id: dict[str, SeriesSummary],
        series_records: list[SeriesRecord],
        by_id: dict[str, SeriesRecord | None],
    ) -> None:
        candidates_by_key: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        all_candidates: list[PhaseCandidate] = []
        targets_by_keys: dict[frozenset[tuple[Any, ...]], list[SeriesRecord]] = defaultdict(list)
        for series in series_records:
            if series.is_virtual:
                continue
            phase = self._detect_series_phase(series)
            if phase is None:
                continue
            index = len(all_candidates)
            all_candidates.append(PhaseCandidate(series=series, phase=phase))
            keys = frozenset(self._build_multi_series_group_keys(series))
            if series.series_id in summaries_by_id:
                targets_by_keys[keys].append(series)
            for group_key in keys:
                candidates_by_key[group_key].append(index)

        targets_by_candidates: dict[frozenset[int], list[SeriesRecord]] = defaultdict(list)
        for keys, targets in targets_by_keys.items():
            # As in manifest resolution, take the union of candidates sharing ANY root key.
            candidate_ids = frozenset(i for key in keys for i in candidates_by_key[key])
            targets_by_candidates[candidate_ids].extend(targets)
        for candidate_ids, targets in targets_by_candidates.items():
            candidates = [all_candidates[i] for i in candidate_ids]
            ambiguous = len({c.phase.sort_value for c in candidates}) != len(candidates)
            # Only the browsing fallback for duplicate phase values depends on the selected root.
            target_groups = ([target] for target in targets) if ambiguous else [targets]
            for group_targets in target_groups:
                root = group_targets[0]
                entries = self._entries_for_multi_group(root, candidates)
                if len(entries) < 2:
                    continue
                phase_items = self._build_phase_items(entries, stable_keys=self._stable_phase_keys(root, entries, by_id))
                view_capability = self._build_four_d_view_capability(entries)
                for target in group_targets:
                    summary = summaries_by_id[target.series_id]
                    summary.is_four_d_series = True
                    summary.four_d_phase_count = len(phase_items)
                    summary.four_d_phases = phase_items
                    summary.view_capabilities["4d"] = view_capability.model_copy()

    def _apply_single_series_groups(
        self,
        summaries_by_id: dict[str, SeriesSummary],
        series_records: list[SeriesRecord],
        by_id: dict[str, SeriesRecord | None],
    ) -> None:
        for series in series_records:
            if series.is_virtual:
                continue
            summary = summaries_by_id.get(series.series_id)
            if summary is None or summary.is_four_d_series:
                continue

            phase_entries = self._resolve_single_series_phase_entries(series, series_records)
            phase_items = self._build_phase_items(
                phase_entries, stable_keys=self._stable_phase_keys(series, phase_entries, by_id)
            )
            if len(phase_items) < 2:
                continue

            summary.is_four_d_series = True
            summary.four_d_phase_count = len(phase_items)
            summary.four_d_phases = phase_items
            summary.view_capabilities["4d"] = self._build_four_d_view_capability(phase_entries)

    def _build_four_d_view_capability(self, phase_entries: list[PhaseEntry]) -> SeriesViewCapability:
        if len(phase_entries) < 2:
            return SeriesViewCapability(
                supported=False,
                blockedCode="not-four-d-series",
                blockedReason="The series does not contain at least two detectable 4D phases.",
            )

        blocked_phases_by_reason: dict[tuple[str, str], list[str]] = defaultdict(list)
        for entry in phase_entries:
            compatibility = get_instances_volume_compatibility(entry.instances)
            if compatibility.supported:
                continue
            blocked_code = compatibility.blocked_code or "phase-mpr-unavailable"
            blocked_reason = compatibility.blocked_reason or "The phase cannot be used for MPR."
            blocked_phases_by_reason[(blocked_code, blocked_reason)].append(self._format_phase_label(entry.phase))

        if not blocked_phases_by_reason:
            if not compatible_phase_geometry(entry.instances for entry in phase_entries):
                return SeriesViewCapability(supported=False, blockedCode="phase-geometry-mismatch",
                                            blockedReason=PHASE_GEOMETRY_REQUIRED)
            return SeriesViewCapability(supported=True)

        details = []
        for (_, blocked_reason), phase_labels in blocked_phases_by_reason.items():
            details.append(f"{', '.join(phase_labels)}: {blocked_reason}")
        return SeriesViewCapability(
            supported=False,
            blockedCode="phase-mpr-unavailable",
            blockedReason="4D requires every phase to support MPR. " + "; ".join(details),
        )

    def _resolve_multi_series_phase_entries(
        self,
        target_series: SeriesRecord,
        series_records: list[SeriesRecord],
    ) -> list[PhaseEntry]:
        target_phase = self._detect_series_phase(target_series)
        if target_phase is None:
            return []

        target_group_keys = self._build_multi_series_group_keys(target_series)
        candidates: list[PhaseCandidate] = []
        for series in series_records:
            if series.is_virtual:
                continue
            if target_group_keys.isdisjoint(self._build_multi_series_group_keys(series)):
                continue
            phase = self._detect_series_phase(series)
            if phase is None:
                continue
            candidates.append(PhaseCandidate(series=series, phase=phase))

        return self._entries_for_multi_group(target_series, candidates)

    def _entries_for_multi_group(
        self, target_series: SeriesRecord, candidates: list[PhaseCandidate]
    ) -> list[PhaseEntry]:
        # Validate before dropping duplicate phase numbers or selecting a
        # subset. Otherwise a conflicting phase can silently disappear.
        if not same_phase_owner(candidate.series for candidate in candidates):
            return []
        candidate_count = len(candidates)
        if self._gated_ct_description(target_series):
            # Do not let the legacy browsing tiebreak pick a phase from competing cycles.
            if (len({c.phase.sort_value for c in candidates}) != candidate_count
                    or len({c.series.series_instance_uid for c in candidates}) != candidate_count):
                return []
            if (candidates and candidates[0].series.instances[0].frame_of_reference_uid is None
                    and not compatible_phase_geometry(c.series.instances for c in candidates)):
                return []
        candidates = self._dedupe_phase_candidates(
            candidates,
            preferred_series_ids={target_series.series_id},
            preferred_folder_path=target_series.folder_path,
        )
        if len(candidates) < 2 or len({candidate.phase.sort_value for candidate in candidates}) < 2:
            return []

        ordered_candidates = sorted(candidates, key=lambda item: (item.phase.sort_value, item.series.series_id))
        return self._phase_entries_from_candidates(ordered_candidates, ambiguous=len(candidates) < candidate_count)

    def _resolve_single_series_phase_entries(
        self,
        series: SeriesRecord,
        series_records: list[SeriesRecord] | None = None,
    ) -> list[PhaseEntry]:
        if not same_phase_owner((series,)):
            return []
        if series_records is not None:
            registered_entries = self._resolve_registered_single_series_phase_entries(series, series_records)
            if registered_entries:
                return registered_entries

        grouped_instances = self._group_instances_by_dataset_phase(series)
        if len(grouped_instances) < 2:
            return []
        return self._phase_entries_from_grouped_instances(series, grouped_instances)

    def _resolve_phase_entries(
        self,
        target_series: SeriesRecord,
        series_records: list[SeriesRecord],
    ) -> list[PhaseEntry]:
        real_series_records = [series for series in series_records if not series.is_virtual]
        if target_series.is_virtual and target_series.source_series_id:
            source_series = next((series for series in real_series_records if series.series_id == target_series.source_series_id), None)
            if source_series is not None:
                target_series = source_series

        phase_entries = self._resolve_multi_series_phase_entries(target_series, real_series_records)
        if phase_entries:
            return phase_entries
        return self._resolve_single_series_phase_entries(target_series, series_records)

    def get_single_series_phase_groups(
        self,
        series: SeriesRecord,
    ) -> list[tuple[PhaseValue, list[InstanceRecord]]]:
        if not same_phase_owner((series,)):
            return []
        grouped_instances = self._group_instances_by_dataset_phase(series)
        if len(grouped_instances) < 2:
            return []
        return [
            (phase, instances)
            for phase, instances in sorted(grouped_instances.values(), key=lambda item: item[0].sort_value)
        ]

    @staticmethod
    def _phase_entries_from_candidates(
        candidates: list[PhaseCandidate], *, ambiguous: bool = False,
    ) -> list[PhaseEntry]:
        return [
            PhaseEntry(
                phase=candidate.phase,
                series_id=candidate.series.series_id,
                instances=candidate.series.instances,
                ambiguous=ambiguous,
            )
            for candidate in candidates
        ]

    @staticmethod
    def _phase_entries_from_grouped_instances(
        series: SeriesRecord,
        grouped_instances: dict[float, tuple[PhaseValue, list[InstanceRecord]]],
    ) -> list[PhaseEntry]:
        return [
            PhaseEntry(phase=phase, series_id=series.series_id, instances=instances)
            for phase, instances in sorted(grouped_instances.values(), key=lambda item: item[0].sort_value)
        ]

    @staticmethod
    def _resolve_registered_single_series_phase_entries(
        series: SeriesRecord,
        series_records: list[SeriesRecord],
    ) -> list[PhaseEntry]:
        phase_entries: list[PhaseEntry] = []
        for candidate in series_records:
            if not candidate.is_virtual or candidate.source_series_id != series.series_id:
                continue
            if not same_phase_owner((series, candidate)):
                return []
            if candidate.four_d_phase_sort_value is None or candidate.four_d_phase_label_value is None:
                continue

            phase_entries.append(
                PhaseEntry(
                    phase=PhaseValue(
                        sort_value=candidate.four_d_phase_sort_value,
                        label_value=candidate.four_d_phase_label_value,
                        source=candidate.four_d_phase_source or "virtual-series",
                    ),
                    series_id=candidate.series_id,
                    instances=candidate.instances,
                )
            )

        return sorted(phase_entries, key=lambda item: (item.phase.sort_value, item.series_id or ""))

    def _build_phase_items(
        self,
        phase_entries: list[PhaseEntry],
        *,
        stable_keys: dict[str, str],
        include_preview_images: bool = False,
        preview_phase_index: int | None = None,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> list[FourDPhaseItem]:
        phase_items: list[FourDPhaseItem] = []
        preview_phase_indexes: set[int] = set()
        if include_preview_images:
            if preview_phase_index is None:
                preview_phase_indexes = set(range(len(phase_entries)))
            else:
                preview_phase_indexes = {max(0, min(int(preview_phase_index), len(phase_entries) - 1))}

        for phase_index, entry in enumerate(phase_entries):
            if phase_index in preview_phase_indexes:
                viewport_images = self._build_phase_preview_image_urls(entry, phase_index, workspace_id)
                status = "ready" if viewport_images else "error"
            else:
                viewport_images, status = {}, "pending"
            phase_items.append(
                FourDPhaseItem(
                    phaseIndex=phase_index,
                    label=self._format_phase_label(entry.phase),
                    seriesId=entry.series_id,
                    stablePhaseKey=stable_keys.get(entry.series_id or ""),
                    imageSrc=viewport_images.get(MPR_AXIAL, ""),
                    viewportImages=viewport_images,
                    status=status,
                )
            )
        return phase_items

    def _build_phase_preview_image_urls(
        self,
        entry: PhaseEntry,
        phase_index: int,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> dict[str, str]:
        if not entry.instances:
            return {}
        series_id = entry.series_id or ""
        if not series_id:
            return {}
        return {
            viewport_key: self._build_phase_preview_url(series_id, phase_index, viewport_key, workspace_id)
            for viewport_key in (MPR_AXIAL, MPR_CORONAL, MPR_SAGITTAL)
        }

    @staticmethod
    def _build_phase_preview_url(
        series_id: str,
        phase_index: int,
        viewport_key: str,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> str:
        url = (
            "/api/v1/dicom/fourD/preview"
            f"?seriesId={quote(series_id, safe='')}"
            f"&phaseIndex={int(phase_index)}"
            f"&viewportKey={quote(viewport_key, safe='')}"
        )
        if normalize_workspace_id(workspace_id) != DEFAULT_WORKSPACE_ID:
            url = f"{url}&{WORKSPACE_QUERY_PARAM}={quote(workspace_id, safe='')}"
        return url

    def _group_instances_by_dataset_phase(
        self,
        series: SeriesRecord,
    ) -> dict[float, tuple[PhaseValue, list[InstanceRecord]]]:
        grouped: dict[float, tuple[PhaseValue, list[InstanceRecord]]] = {}
        if self._gated_ct_description(series) and source_signature(series.instances) is None:
            return grouped
        for instance in series.instances:
            phase = self._instance_phase(instance)
            if phase is None:
                continue

            existing = grouped.get(phase.sort_value)
            if existing is None:
                grouped[phase.sort_value] = (phase, [instance])
            else:
                existing[1].append(instance)
        return grouped

    def _detect_series_phase(self, series: SeriesRecord) -> PhaseValue | None:
        phase = self._extract_phase_from_text(*self._series_phase_texts(series))
        if phase is not None or self._gated_ct_description(series):
            return phase

        first_instance = series.instances[0] if series.instances else None
        if first_instance is None:
            return None
        return self._instance_phase(first_instance)

    def _instance_phase(self, instance: InstanceRecord) -> PhaseValue | None:
        if instance.phase_checked and instance.registered_stamp is not None:
            # Never borrow a phase from a replacement at the same path.
            try:
                if FileStamp.from_path(instance.path) == instance.registered_stamp:
                    return instance.dataset_phase
            except OSError:
                pass
            return None
        header = self._read_header(instance.path)
        return self._extract_phase_from_dataset(header) if header is not None else None

    @staticmethod
    def _dedupe_phase_candidates(
        candidates: list[PhaseCandidate],
        *,
        preferred_series_ids: set[str] | None = None,
        preferred_folder_path: str | None = None,
    ) -> list[PhaseCandidate]:
        preferred_series_ids = preferred_series_ids or set()
        candidates_by_phase: dict[float, PhaseCandidate] = {}
        best_scores_by_phase: dict[float, tuple[int, int, str]] = {}
        for candidate in candidates:
            score = (
                0 if candidate.series.series_id in preferred_series_ids else 1,
                0 if preferred_folder_path and candidate.series.folder_path == preferred_folder_path else 1,
                candidate.series.series_id,
            )
            current_score = best_scores_by_phase.get(candidate.phase.sort_value)
            if current_score is not None and current_score <= score:
                continue
            candidates_by_phase[candidate.phase.sort_value] = candidate
            best_scores_by_phase[candidate.phase.sort_value] = score
        return sorted(candidates_by_phase.values(), key=lambda item: (item.phase.sort_value, item.series.series_id))

    def _build_multi_series_group_keys(self, series: SeriesRecord) -> set[tuple[Any, ...]]:
        first = series.instances[0] if series.instances else None
        base_key = (
            series.workspace_id,
            series.study_instance_uid,
            series.modality or "",
            first.rows if first is not None else None,
            first.columns if first is not None else None,
        )
        marker = self._gated_ct_description(series)
        if marker:
            # The trailing ^I number varies per reconstruction. Only the anchored gated
            # description may drop it; folder/filename aliases must not join other scans.
            if not _valid_uid(series.study_instance_uid) or not _valid_uid(series.series_instance_uid):
                return set()
            frames = {i.frame_of_reference_uid for i in series.instances}
            if len(frames) != 1:
                return set()
            frame = frames.pop()
            if frame is not None and not _valid_uid(frame):
                return set()
            signature = source_signature(series.instances)
            if signature is None or (signature[0] and not _valid_uid(signature[0])):
                return set()
            return {(*base_key, "gated", marker["index"] is not None, frame, signature,
                     marker["acquisition"].strip().casefold(), marker["suffix"].upper())}
        return {(*base_key, group_label_key) for group_label_key in self._build_multi_series_group_label_keys(series)}

    def _build_multi_series_group_label_keys(self, series: SeriesRecord) -> set[str]:
        texts = self._series_phase_texts(series)
        phase_group_label_keys: set[str] = set()
        has_phase_text = False
        for text in texts:
            if self._extract_phase_from_text(text) is None:
                continue
            has_phase_text = True
            normalized_text = self._normalize_phase_group_text(text)
            if normalized_text:
                phase_group_label_keys.add(normalized_text)

        if phase_group_label_keys:
            return phase_group_label_keys
        if has_phase_text:
            return {""}

        description_key = self._normalize_phase_group_text(series.series_description)
        folder_key = self._normalize_phase_group_text(self._relative_parent_text(series))
        return {key for key in (description_key, folder_key) if key} or {""}

    def _series_phase_texts(self, series: SeriesRecord) -> tuple[str | None, ...]:
        first_instance = series.instances[0] if series.instances else None
        return (
            series.series_description,
            self._relative_parent_text(series),
            first_instance.path.stem if first_instance is not None else None,
        )

    @staticmethod
    def _extract_phase_from_text(value: str | None, *aliases: str | None) -> PhaseValue | None:
        for candidate in (value, *aliases):
            text = str(candidate or "").strip()
            gated = GATED_DESCRIPTION.fullmatch(text)
            if gated:
                percent = float(gated["percent"])
                # A complete Gated description is authoritative, even when out of range.
                if not 0 <= percent < 100:
                    return None
                label = str(int(percent)) if percent.is_integer() else str(percent)
                return PhaseValue(percent, f"{label}%", "text-percent")
            for pattern, source, suffix in (
                (_PERCENT_PHASE_RE, "text-percent", "%"),
                (_NAMED_PHASE_RE, "text-phase", ""),
                (_SHORT_PHASE_RE, "text-short-phase", ""),
            ):
                match = pattern.search(text)
                if not match:
                    continue
                numeric_value = FourDService._coerce_number(match.group(1))
                if numeric_value is None:
                    continue
                label_value = FourDService._format_numeric_label_value(numeric_value, suffix=suffix)
                return PhaseValue(sort_value=numeric_value, label_value=label_value, source=source)
        return None

    @staticmethod
    def _extract_phase_from_dataset(dataset: Dataset) -> PhaseValue | None:
        for keyword, suffix in (
            ("NominalPercentageOfRespiratoryPhase", "%"),
            ("ActualRespiratoryPhase", "%"),
            ("RespiratoryPhase", "%"),
            ("TemporalPositionIdentifier", ""),
            ("TriggerTime", "ms"),
            ("NominalRespiratoryTriggerDelayTime", "ms"),
        ):
            value = getattr(dataset, keyword, None)
            numeric_value = FourDService._coerce_number(value)
            if numeric_value is None:
                continue
            return PhaseValue(
                sort_value=numeric_value,
                label_value=FourDService._format_numeric_label_value(numeric_value, suffix=suffix),
                source=keyword,
            )
        return None

    @staticmethod
    def _coerce_number(value: object) -> float | None:
        if value is None:
            return None
        if isinstance(value, MultiValue):
            if not value:
                return None
            value = value[0]
        elif isinstance(value, (list, tuple)):
            if not value:
                return None
            value = value[0]

        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            match = _FIRST_NUMBER_RE.search(str(value))
            if not match:
                return None
            try:
                numeric_value = float(match.group(0))
            except ValueError:
                return None

        if not np.isfinite(numeric_value):
            return None
        return numeric_value

    @staticmethod
    def _format_numeric_label_value(value: float, *, suffix: str) -> str:
        if suffix == "ms":
            # Distinct trigger times must remain distinguishable in the phase selector.
            return f"{int(value) if float(value).is_integer() else value}ms"
        if abs(value - round(value)) < 1e-6:
            text = str(int(round(value)))
        else:
            text = f"{value:.2f}".rstrip("0").rstrip(".")

        if suffix == "%":
            return f"{text}%"
        return text

    @staticmethod
    def _format_phase_label(phase: PhaseValue) -> str:
        label_value = phase.label_value
        if label_value.endswith("%") or label_value.endswith("ms"):
            return f"Phase {label_value}"

        numeric_value = FourDService._coerce_number(label_value)
        if numeric_value is not None and abs(numeric_value - round(numeric_value)) < 1e-6:
            return f"Phase {int(round(numeric_value)):02d}"
        return f"Phase {label_value}"

    @staticmethod
    def _normalize_phase_group_text(value: str | None) -> str:
        text = str(value or "").lower()
        if not text.strip():
            return ""
        text = _PERCENT_PHASE_RE.sub(" ", text)
        text = _NAMED_PHASE_RE.sub(" ", text)
        text = _SHORT_PHASE_RE.sub(" ", text)
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _relative_parent_text(series: SeriesRecord) -> str:
        first_instance = series.instances[0] if series.instances else None
        if first_instance is None:
            return ""

        parent = first_instance.path.parent
        try:
            relative = parent.relative_to(Path(series.folder_path))
            return " ".join(part for part in relative.parts if part not in ("", "."))
        except ValueError:
            return parent.name

    @staticmethod
    def _read_header(path: Path) -> Dataset | None:
        try:
            return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception as exc:
            logger.debug("failed to read DICOM header for 4D phase detection error_type=%s", type(exc).__name__)
            return None

    def _build_phase_viewport_image_png(self, instances: list[InstanceRecord], viewport_key: str) -> bytes:
        if viewport_key not in {MPR_AXIAL, MPR_CORONAL, MPR_SAGITTAL}:
            raise HTTPException(status_code=400, detail="Unsupported viewportKey")
        if not instances:
            raise HTTPException(status_code=404, detail="4D phase preview is not available")

        try:
            volume, reference = self._build_preview_volume(instances)
            depth, height, width = volume.shape
            if viewport_key == MPR_CORONAL:
                plane = volume[:, height // 2, :]
            elif viewport_key == MPR_SAGITTAL:
                plane = volume[:, :, width // 2]
            else:
                plane = volume[depth // 2, :, :]
            if reference.voi_lut is not None:
                inverted = reference.dataset.PhotometricInterpretation == "MONOCHROME1"
                gray = reference.voi_lut.apply(plane, inverted)
            else:
                ww, wl = reference.window_width, reference.window_center
                if ww is None or ww <= 0 or wl is None:
                    low, high = self._resolve_window_range(volume)
                    ww, wl = high - low, (low + high) / 2
                gray = apply_scalar_window(plane, reference.dataset, ww, wl)
            return self._encode_plane_png(gray)
        except Exception as exc:
            if isinstance(exc, HTTPException) and exc.status_code == 409:
                raise
            logger.warning("failed to build 4D phase preview image viewport_key=%s error_type=%s", viewport_key, type(exc).__name__)
            raise HTTPException(status_code=500, detail="Failed to build 4D phase preview") from exc

    def _build_preview_volume(self, instances: list[InstanceRecord]) -> tuple[np.ndarray, CachedDicom]:
        selected_instances = self._select_preview_instances(instances)
        slice_entries: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = []
        reference = None

        for instance in selected_instances:
            cache_key = instance.sop_instance_uid or instance.path.resolve().as_posix()
            cached = dicom_cache.get_registered(instance, cache_key)
            pixels = cached.numeric_pixels() if cached.padding_mask is not None else cached.source_pixels
            if pixels.ndim != 2:
                raise ValueError("4D preview expects 2D source slices")
            if reference is None:
                reference = cached
            elif pixels.shape != reference.source_pixels.shape:
                raise ValueError("4D preview requires consistent slice dimensions")

            dataset = cached.dataset
            slice_entries.append(
                (
                    pixels,
                    get_dataset_orientation(dataset),
                    get_dataset_position(dataset),
                )
            )

        if reference is None:
            raise ValueError("4D preview has no readable slices")
        return build_standardized_volume(slice_entries, logger=logger), reference

    @staticmethod
    def _select_preview_instances(instances: list[InstanceRecord]) -> list[InstanceRecord]:
        ordered_instances = sorted(instances, key=lambda item: item.instance_number)
        if len(ordered_instances) <= MAX_PREVIEW_SLICES:
            return ordered_instances

        indexes = np.linspace(0, len(ordered_instances) - 1, MAX_PREVIEW_SLICES)
        unique_indexes = sorted({int(round(index)) for index in indexes})
        return [ordered_instances[index] for index in unique_indexes]

    @staticmethod
    def _resolve_window_range(volume: np.ndarray) -> tuple[float, float]:
        finite_values = np.asarray(volume[np.isfinite(volume)], dtype=np.float32)
        if finite_values.size == 0:
            return 0.0, 1.0

        low = float(np.percentile(finite_values, 1.0))
        high = float(np.percentile(finite_values, 99.0))
        if high <= low:
            low = float(np.min(finite_values))
            high = float(np.max(finite_values))
        if high <= low:
            high = low + 1.0
        return low, high

    @staticmethod
    def _encode_plane_png(gray: np.ndarray) -> bytes:
        image = Image.fromarray(gray)
        image = image.resize(PREVIEW_SIZE, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()


four_d_service = FourDService()
