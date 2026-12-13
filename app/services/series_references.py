"""Resolve DICOM instance identity and presentation references within one workspace."""
import os
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace
from hashlib import file_digest

from fastapi import HTTPException

from app.core.source_file import FileStamp
from app.models.viewer import InstanceRecord, PresentationStateRecord, SeriesRecord
from app.schemas.dicom import SeriesSummary


def display_state(series: SeriesRecord, summary: SeriesSummary | None) -> tuple:
    overlays = frozenset(
        (uid, state.sop_instance_uid, state.measurements, state.annotations)
        for uid, states in series.presentation_states_by_sop_uid.items()
        for state in states
    )
    phases = summary.four_d_phases if summary is not None else None
    return (
        tuple(instance.content_digest for instance in series.instances),
        frozenset(series.ambiguous_sop_instance_uids),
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
        fully_attached = bool(document.instances)
        for instance in document.instances:
            parsed = document.gsps_records_by_path.get(instance.path)
            if not parsed or instance.sop_instance_uid in ambiguous:
                fully_attached = False
                continue
            for state in parsed:
                uid = state.referenced_sop_instance_uid
                targets = [
                    s for s, image in owners.get(uid, ())
                    if s.is_image_series
                    and s.patient_id == document.patient_id
                    and s.study_instance_uid == document.study_instance_uid
                    and (not document.patient_id_issuer or document.patient_id_issuer == s.patient_id_issuer)
                    and (not state.referenced_series_uids or state.referenced_series_uids == {s.series_instance_uid})
                    and (not state.referenced_sop_class_uids or state.referenced_sop_class_uids == {image.sop_class_uid})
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
