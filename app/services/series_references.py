"""Resolve DICOM instance identity and presentation references within one workspace."""
import hmac
import json
import os
import secrets
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace
from hashlib import file_digest, sha256

from fastapi import HTTPException

from app.core.patient_identity import can_link_patient_across_studies, is_linkable_patient_id, is_linkable_uid
from app.core.source_file import FileStamp
from app.models.viewer import InstanceRecord, PresentationStateRecord, SeriesRecord
from app.schemas.dicom import SeriesSummary


def ordered_data_version(content_keys: Iterable[str]) -> str:
    return "volume::" + sha256("\n".join(content_keys).encode("utf-8")).hexdigest()


def registered_data_version(series: SeriesRecord) -> str | None:
    """Use the display order and registration digests without opening files for a list response."""
    keys = []
    for instance in series.instances:
        if instance.content_digest is None or instance.registered_stamp is None:
            return None
        digest = instance.content_digest.hex()
        if instance.sop_instance_uid:
            keys.append(f"{instance.sop_instance_uid}::{instance.registered_stamp.size}:{digest}")
        else:
            keys.append(f"missing-sop::{digest}")
    return ordered_data_version(keys) if keys else None


def has_image_reference(series: SeriesRecord, instance: InstanceRecord) -> bool:
    """A 2D drawing refers only to the displayed instance."""
    return (
        instance.sop_instance_uid not in series.ambiguous_sop_instance_uids
        and all(is_linkable_uid(uid) for uid in (
            series.study_instance_uid, series.series_instance_uid, instance.sop_class_uid, instance.sop_instance_uid,
        ))
    )


def has_report_geometry(series: SeriesRecord, uid: str | None) -> bool:
    return bool(is_linkable_uid(uid) and series.instances
                and all(item.frame_of_reference_uid == uid for item in series.instances))


def has_volume_reference(series: SeriesRecord, uid: str | None) -> bool:
    return (not series.invalid_report_sources and not series.ambiguous_sop_instance_uids
            and has_report_geometry(series, uid))


def refresh_registered_identity(series: SeriesRecord) -> None:
    """Inspect current and retained slices once, away from playback and frame requests."""
    names = set()
    checked_frames = set()
    checked_classes = set()
    series.invalid_phase_identity = False
    series.invalid_report_sources = not (
        is_linkable_uid(series.study_instance_uid) and is_linkable_uid(series.series_instance_uid)
    )
    for item in series.instances:
        if not series.invalid_report_sources:
            if item.sop_class_uid not in checked_classes:
                series.invalid_report_sources = not is_linkable_uid(item.sop_class_uid)
                checked_classes.add(item.sop_class_uid)
            if not is_linkable_uid(item.sop_instance_uid):
                series.invalid_report_sources = True
        name = item.name_with_patient_id or item.name_without_patient_id
        # Registration already partitions ID and issuer. Unlike a display
        # group, an automatic 4D cycle needs the same name on every slice.
        if name != series.patient_name:
            series.invalid_phase_identity = True
        if (frame := item.frame_of_reference_uid) and frame not in checked_frames:
            if not is_linkable_uid(frame):
                series.invalid_phase_identity = True
            checked_frames.add(frame)
        if name and len(names) < 2:
            names.add(name)
    series.registered_names = frozenset(names)


# Group labels live only as long as the in-memory registry. Never persist a patient map.
_GROUP_KEY = secrets.token_bytes(32)


def patient_group_id(series: SeriesRecord) -> str | None:
    """An opaque sidebar hint, independent of the rules for explicitly selected image pairs."""
    scope = series.patient_id_scope
    if scope is None or len(series.registered_names) > 1:
        return None
    study = None
    if not can_link_patient_across_studies(series.patient_id, series.patient_id_issuer, scope):
        study = series.study_instance_uid
        if not is_linkable_uid(study):
            return None
    name = next(iter(series.registered_names), series.patient_name)
    fields = (series.workspace_id, study, series.patient_id, series.patient_id_issuer, scope, name)
    return hmac.digest(_GROUP_KEY, json.dumps(fields).encode(), "sha256").hex()[:32]


def require_compatible_fusion_sources(primary: SeriesRecord, secondary: SeriesRecord) -> None:
    if not primary.matches_patient(secondary):
        raise HTTPException(422, "PET/CT fusion requires matching patient identifiers and issuers.")
    # Only an actual matching patient number can link two separate studies.
    # A shared accession or name is insufficient, including after a rescan.
    if is_linkable_patient_id(primary.patient_id):
        return

    study = (primary.study_instance_uid or "").strip()
    if not is_linkable_uid(study) or study != (secondary.study_instance_uid or "").strip():
        raise HTTPException(422, "PET/CT fusion requires a common study when a patient identifier is unavailable.")
    names = {s.patient_name for s in (primary, secondary) if s.patient_name}
    names.update(primary.registered_names, secondary.registered_names)
    if len(names) > 1:
        raise HTTPException(422, "PET/CT fusion requires compatible patient information.")


def display_state(series: SeriesRecord, summary: SeriesSummary | None) -> tuple:
    overlays = frozenset(
        (uid, state.sop_instance_uid, state.measurements, state.annotations)
        for uid, states in series.presentation_states_by_sop_uid.items()
        for state in states
    )
    phases = summary.four_d_phases if summary is not None else None
    return (
        tuple(instance.content_digest for instance in series.instances),
        any(instance.has_unclassified_slice for instance in series.instances),
        frozenset(series.ambiguous_sop_instance_uids),
        series.phase_source_conflict,
        overlays,
        tuple((phase.series_id, phase.stable_phase_key, phase.label) for phase in phases or ()),
        series.four_d_phase_label_value,
        series.four_d_phase_source,
    )


def _content_identity(instance: InstanceRecord):
    stamp = instance.registered_stamp
    # An unreadable or changed file cannot establish equality with another instance.
    fallback = instance.instance_key or instance.path
    try:
        if stamp is None or FileStamp.from_path(instance.path) != stamp:
            return fallback
        if instance.content_digest is not None:
            return instance.content_digest
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(instance.path, flags), "rb") as stream:
            if FileStamp.from_stream(instance.path, stream) != stamp:
                return fallback
            digest = file_digest(stream, "sha256").digest()
            if FileStamp.from_stream(instance.path, stream) != stamp or FileStamp.from_path(instance.path) != stamp:
                return fallback
            instance.content_digest = digest
            return digest
    except OSError:
        return fallback


def capture_instance_digests(series: SeriesRecord, known: dict[FileStamp, bytes]) -> None:
    """Keep the original bytes' identity even after a mutable path is overwritten."""
    for instance in series.instances:
        instance.content_digest = known.get(instance.registered_stamp)
        if instance.content_digest is None and not isinstance(_content_identity(instance), bytes):
            raise OSError("DICOM file changed while being registered")


def fusion_source_fingerprint(series: SeriesRecord) -> str:
    """Bind a .br transform to ordered, registered DICOM bytes independently of path."""
    if not series.instances:
        raise HTTPException(409, "Missing registered fusion source.")
    digest = sha256(b"DicomVisionFusionRegistration/v2\0")
    for instance in series.instances:
        # Registration already hashed each file. Check its revision before using that evidence.
        if instance.content_digest is None or _content_identity(instance) != instance.content_digest:
            raise HTTPException(409, "Fusion source changed or is unavailable. Reload the series.")
        digest.update(instance.content_digest)
    return digest.hexdigest()


def _by_sop(instances):
    by_uid = defaultdict(list)
    for instance in instances:
        if instance.sop_instance_uid:
            by_uid[str(instance.sop_instance_uid)].append(instance)
    return by_uid


def deduplicate_instance_files(series: SeriesRecord) -> None:
    duplicates = set()
    for instances in _by_sop(series.instances).values():
        if len(instances) < 2:
            continue
        seen = set()
        for instance in instances:
            identity = _content_identity(instance)
            if identity in seen:
                duplicates.add(instance.path)
            seen.add(identity)
    if duplicates:
        series.instances[:] = [i for i in series.instances if i.path not in duplicates]
        for path in duplicates:
            series.gsps_records_by_path.pop(path, None)


def has_conflicting_sources(previous: SeriesRecord, incoming: SeriesRecord) -> bool:
    old = _by_sop(previous.instances)
    new = _by_sop(incoming.instances)
    return any(len({_content_identity(i) for i in old[uid] + new[uid]}) > 1 for uid in old.keys() & new.keys())


def _upload_entries(series: SeriesRecord) -> set[tuple]:
    return {
        (item.path.relative_to(series.folder_path), item.sop_instance_uid, item.content_digest)
        for item in series.instances
    }


def _upload_is_current(series: SeriesRecord) -> bool:
    lease = series.source_lease
    if not lease or not lease.can_reselect:
        return False
    try:
        return all(i.source_lease is lease and i.content_digest and FileStamp.from_path(i.path) == i.registered_stamp
                   for i in series.instances)
    except OSError:
        return False


def matching_conflicted_upload(previous: SeriesRecord, incoming: SeriesRecord, active: list[SeriesRecord]) -> str:
    """The logical slot points at the last upload, not necessarily the reselected one."""
    # Only the complete set of original paths, SOPs and registered file hashes
    # can identify an existing entry. Never replace a competing source here.
    entries = _upload_entries(incoming)
    candidates = [
        record for record in active
        if record.ambiguous_sop_instance_uids and record.source_lease and record.source_lease.upload_kind
        and record.is_image_series and record.workspace_id == incoming.workspace_id
        and record.study_instance_uid == incoming.study_instance_uid
        and record.series_instance_uid == incoming.series_instance_uid
        and record.matches_patient(incoming) and len(record.instances) == len(incoming.instances)
        and _upload_entries(record) == entries
    ]
    if len(candidates) == 1 and _upload_is_current(previous) and _upload_is_current(candidates[0]):
        return candidates[0].series_id
    raise HTTPException(409, {"code": "upload-source-conflict"})


def reselects_uploaded_subset(previous: SeriesRecord, incoming: SeriesRecord) -> bool:
    """Match within the already resolved upload slot. Never scan paths from a client hint."""
    lease = previous.source_lease
    if (not lease or not lease.direct_files or previous.is_virtual or not previous.is_image_series
            or previous.workspace_id != incoming.workspace_id
            or not 0 < len(incoming.instances) < len(previous.instances)):
        return False
    if previous.ambiguous_sop_instance_uids or previous.invalid_report_sources:
        raise HTTPException(409, "The registered upload cannot be partially reselected.")
    if not _upload_entries(incoming) < _upload_entries(previous):
        return False
    if not _upload_is_current(previous):
        raise HTTPException(409, "The registered upload changed. Upload the full selection.")
    return True


def current_presentation_states(series: SeriesRecord, uid: str) -> list[PresentationStateRecord]:
    """A cached graphic may reference a document outside the image directory."""
    states = series.presentation_states_by_sop_uid.get(uid, [])
    for state in states:
        try:
            if state.registered_stamp is None or FileStamp.from_path(state.path) == state.registered_stamp:
                continue
        except OSError:
            pass
        raise HTTPException(409, "A presentation state changed or is unavailable. Reload the presentation state folder.")
    return states


def matches_document_source(document: SeriesRecord, source: SeriesRecord) -> bool:
    """A placeholder ID cannot explain different names on later slices."""
    return (
        document.matches_patient(source, legacy_document=True)
        and (is_linkable_patient_id(document.patient_id)
             or len(document.registered_names | source.registered_names) <= 1)
    )


def resolve_presentation_states(records: Iterable[SeriesRecord]) -> dict[str, set[str]]:
    """Rebuild attachments from retained PR records, so conflicts can also disappear."""
    physical_series = [series for series in records if not series.is_virtual]
    owners = defaultdict(list)
    for series in physical_series:
        for uid, instances in _by_sop(series.instances).items():
            owners[uid].extend((series, instance) for instance in instances)

    ambiguous = {uid for uid, targets in owners.items() if len(targets) > 1
                 and len({_content_identity(instance) for _, instance in targets}) > 1}
    states = defaultdict(lambda: defaultdict(dict))
    document_targets = defaultdict(set)
    for document in physical_series:
        if document.standard_object_type != "DICOM_GSPS":
            continue
        identified = is_linkable_uid(document.study_instance_uid) and is_linkable_uid(document.series_instance_uid)
        fully_attached = bool(document.instances)
        for instance in document.instances:
            parsed = document.gsps_records_by_path.get(instance.path)
            if (not parsed or not identified or not is_linkable_uid(instance.sop_instance_uid)
                    or instance.sop_instance_uid in ambiguous):
                fully_attached = False
                continue
            for state in parsed:
                uid = state.referenced_sop_instance_uid
                targets = [
                    s for s, image in owners.get(uid, ())
                    if s.is_image_series
                    and s.study_instance_uid == document.study_instance_uid
                    and is_linkable_uid(uid)
                    and is_linkable_uid(s.series_instance_uid)
                    and is_linkable_uid(image.sop_class_uid)
                    and matches_document_source(document, s)
                    and state.referenced_series_uids == {s.series_instance_uid}
                    and state.referenced_sop_class_uids == {image.sop_class_uid}
                ]
                if uid in ambiguous or not targets:
                    fully_attached = False
                    continue
                for target in targets:
                    # Byte-identical copies in different series partitions carry the same overlay.
                    states[target.series_id][uid].setdefault(
                        instance.sop_instance_uid or instance.path, replace(state, registered_stamp=instance.registered_stamp)
                    )
                    document_targets[document.series_id].add(target.series_id)
        document.gsps_fully_attached = fully_attached

    for series in physical_series:
        series.ambiguous_sop_instance_uids = {
            instance.sop_instance_uid for instance in series.instances
            if instance.sop_instance_uid in ambiguous
        }
        if series.is_image_series:
            series.presentation_states_by_sop_uid = {
                uid: list(overlays.values()) for uid, overlays in states[series.series_id].items()
            }
    return document_targets
