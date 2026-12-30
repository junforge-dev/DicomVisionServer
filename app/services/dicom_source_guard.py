"""Bind a tag read or DICOM copy to a single ordered registration, not just its reusable ID."""
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypeVar

from fastapi import HTTPException

from app.core.source_file import FileStamp
from app.models.viewer import SeriesRecord
from app.schemas.dicom import (
    DicomDeidentifyRequest, DicomTagModifyRequest, DicomTagsRequest, SliceIdentityRequest, SliceIdentityResponse,
)
from app.services.series_references import has_image_reference, registered_data_version
from app.services.series_registry import series_registry


_JobPayload = TypeVar("_JobPayload", DicomTagModifyRequest, DicomDeidentifyRequest)


def _changed() -> HTTPException:
    return HTTPException(409, "Registered DICOM source changed or is unavailable; reload the series.")


def _require_registration(series: SeriesRecord) -> None:
    try:
        current = series_registry.get(series.series_id, workspace_id=series.workspace_id)
    except HTTPException:
        raise _changed() from None
    if current is not series:
        raise _changed()


def check_source(series: SeriesRecord, expected: str | None) -> str:
    version = registered_data_version(series)
    if not version or (expected is not None and expected != version):
        raise _changed()
    try:
        if any(FileStamp.from_path(i.path) != i.registered_stamp for i in series.instances):
            raise _changed()
    except OSError:
        raise _changed() from None
    with series_registry.publication_guard():
        _require_registration(series)
    return version


def resolve_source(
    payload: DicomTagsRequest | DicomDeidentifyRequest, workspace_id: str | None,
) -> tuple[SeriesRecord, str, int]:
    expected = payload.expected_data_version
    try:
        series = series_registry.get(payload.series_id, workspace_id=workspace_id)
    except HTTPException as exc:
        if expected is not None and exc.status_code == 404:
            raise _changed() from None
        raise
    if not series.instances:
        raise HTTPException(404, "No instances found for seriesId")
    version = check_source(series, expected)
    index = payload.index if isinstance(payload, DicomTagsRequest) else 0
    if not 0 <= index < len(series.instances):
        if expected is not None:
            raise HTTPException(422, "Instance index is outside the selected DICOM series.")
        index = min(max(0, index), len(series.instances) - 1)
    return series, version, index


def resolve_slice_identity(payload: SliceIdentityRequest, workspace_id: str) -> SliceIdentityResponse:
    """Confirm one jump against the live ordered stack, without fetching a DICOM tag table."""
    series, version, index = resolve_source(payload, workspace_id)
    instance = series.instances[index]
    uid = instance.sop_instance_uid
    if (series.is_virtual or not series.is_image_series or not uid
            or instance.number_of_frames not in (None, 1) or not has_image_reference(series, instance)
            or instance.media_storage_sop_instance_uid not in (None, uid)
            or any(other is not instance and uid in (other.sop_instance_uid, other.media_storage_sop_instance_uid)
                   for other in series.instances)):
        raise _changed()
    return SliceIdentityResponse(series_id=series.series_id, data_version=version, index=index,
                                 total=len(series.instances), sop_instance_uid=uid)


def bind_job_source(payload: _JobPayload, workspace_id: str) -> _JobPayload:
    """Capture before queueing, including for older clients without a version."""
    _, version, index = resolve_source(payload, workspace_id)
    fields: dict[str, object] = {"expected_data_version": version}
    if isinstance(payload, DicomTagModifyRequest):
        fields["index"] = index
    return payload.model_copy(update=fields, deep=True)


@contextmanager
def publish_copy(payload: _JobPayload, workspace_id: str, artifact_version: str | None) -> Iterator[None]:
    """Only the transition to downloadable status shares a lock with registration."""
    series, version, _ = resolve_source(payload, workspace_id)
    if version != artifact_version:
        raise _changed()
    with series_registry.publication_guard():
        _require_registration(series)
        yield
