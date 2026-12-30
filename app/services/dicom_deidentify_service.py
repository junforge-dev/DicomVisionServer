from collections.abc import Callable, Iterable
from dataclasses import dataclass
from io import BytesIO
import os
import re
from zipfile import ZIP_DEFLATED, ZipFile

import pydicom
from fastapi import HTTPException
from pydicom.dataset import Dataset
from pydicom.tag import Tag
from pydicom.uid import generate_uid
from isotome_core.deidentify import (
    DEIDENTIFY_CLEAR_TAGS_BY_FIELD,
    DEIDENTIFY_UID_TAGS,
    build_patient_token,
    deidentify_dataset,
)
from isotome_core.errors import IsotomeValueError
from isotome_core.retained_codes import RetainedCodeGuard

from app.schemas.dicom import DicomDeidentifyFieldKey, DicomDeidentifyRequest
from app.core.source_file import FileStamp
from app.models.viewer import InstanceRecord
from app.services.dicom_source_guard import check_source, resolve_source


DicomDeidentifyProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class DicomDeidentifyArtifact:
    content: bytes
    file_name: str
    media_type: str
    modified_count: int
    artifact_kind: str
    series_folder: str
    data_version: str | None = None


class DicomDeidentifyService:
    _SAFE_FILE_NAME_PATTERN = re.compile(r'[\\/:*?"<>|\s]+')
    _DEFAULT_REPLACEMENT_PREFIX = "ANON"
    _MAX_PREFIX_LENGTH = 24

    _CLEAR_TAGS_BY_FIELD: dict[DicomDeidentifyFieldKey, set[int]] = DEIDENTIFY_CLEAR_TAGS_BY_FIELD  # type: ignore[assignment]
    _UID_TAGS = DEIDENTIFY_UID_TAGS

    def deidentify_series(
        self,
        payload: DicomDeidentifyRequest,
        progress_callback: DicomDeidentifyProgressCallback | None = None,
        workspace_id: str | None = None,
    ) -> DicomDeidentifyArtifact:
        series, version, _ = resolve_source(payload, workspace_id)
        instances = tuple(series.instances)
        total_count = len(instances)
        if progress_callback is not None:
            progress_callback(0, total_count)

        field_keys = self._normalize_field_keys(payload.field_keys)
        replacement_prefix = self._normalize_replacement_prefix(payload.replacement_prefix)
        uid_map = self._build_uid_map(instances) if "uids" in field_keys else {}
        series_folder = "dicom-metadata-copy"
        patient_token = self._build_patient_token(replacement_prefix, series.series_id)
        # An identifier on a later slice can match a code retained on an earlier one.
        code_guard = RetainedCodeGuard()

        buffer = BytesIO()
        with ZipFile(buffer, mode="w", compression=ZIP_DEFLATED) as archive:
            for index, instance in enumerate(instances, start=1):
                dataset = self._read_registered_dataset(instance)
                self._apply_deidentification(
                    dataset,
                    field_keys=field_keys,
                    patient_token=patient_token,
                    uid_map=uid_map,
                    code_guard=code_guard,
                )
                archive.writestr(f"{series_folder}/instance-{index:05d}.dcm", self._serialize_dataset(dataset))
                if progress_callback is not None:
                    progress_callback(index, total_count)

        check_source(series, version)
        return DicomDeidentifyArtifact(
            data_version=version,
            content=buffer.getvalue(),
            file_name=f"{series_folder}.zip",
            media_type="application/zip",
            modified_count=len(instances),
            artifact_kind="zip",
            series_folder=series_folder,
        )

    def _normalize_field_keys(self, field_keys: list[DicomDeidentifyFieldKey]) -> set[DicomDeidentifyFieldKey]:
        normalized = {field_key for field_key in field_keys if field_key in self._CLEAR_TAGS_BY_FIELD}
        if not normalized:
            raise HTTPException(status_code=400, detail="At least one de-identification option is required")
        return normalized

    def _normalize_replacement_prefix(self, value: str) -> str:
        normalized = self._safe_file_name_part(value).upper()[: self._MAX_PREFIX_LENGTH]
        return normalized or self._DEFAULT_REPLACEMENT_PREFIX

    @staticmethod
    def _read_registered_dataset(instance: InstanceRecord, *, header_only: bool = False) -> Dataset:
        def changed() -> HTTPException:
            return HTTPException(409, "Registered DICOM source changed or is unavailable; reload the series")

        def opener(name, flags):
            return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

        try:
            with open(instance.path, "rb", opener=opener) as stream:
                stamp = FileStamp.from_stream(instance.path, stream)
                if instance.registered_stamp is not None and stamp != instance.registered_stamp:
                    raise changed()
                dataset = pydicom.dcmread(stream, force=True, stop_before_pixels=header_only,
                                          specific_tags=list(DicomDeidentifyService._UID_TAGS) if header_only else None)
                if stamp != FileStamp.from_stream(instance.path, stream) or stamp != FileStamp.from_path(instance.path):
                    raise changed()
                if instance.sop_instance_uid and str(getattr(dataset, "SOPInstanceUID", "")) != instance.sop_instance_uid:
                    raise changed()
                if instance.registered_stamp is None and not instance.sop_instance_uid:
                    raise changed()
                return dataset
        except OSError:
            raise changed() from None
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(400, "Could not read registered DICOM data") from None

    def _build_uid_map(self, instances: Iterable[InstanceRecord]) -> dict[str, str]:
        uid_map: dict[str, str] = {}
        for instance in instances:
            dataset = self._read_registered_dataset(instance, header_only=True)

            for tag in self._UID_TAGS:
                value = self._get_dataset_value(dataset, tag)
                if value:
                    uid_map.setdefault(value, generate_uid())

            file_meta_uid = self._get_dataset_value(getattr(dataset, "file_meta", None), Tag(0x00020003))
            if file_meta_uid:
                uid_map.setdefault(file_meta_uid, generate_uid())

        return uid_map

    @staticmethod
    def _get_dataset_value(dataset: Dataset | None, tag: Tag) -> str:
        if dataset is None or tag not in dataset:
            return ""
        value = dataset[tag].value
        return str(value).strip() if value is not None else ""

    def _apply_deidentification(
        self,
        dataset: Dataset,
        *,
        field_keys: set[DicomDeidentifyFieldKey],
        patient_token: str,
        uid_map: dict[str, str],
        code_guard: RetainedCodeGuard,
    ) -> None:
        try:
            deidentify_dataset(
                dataset,
                field_keys=field_keys,
                patient_token=patient_token,
                uid_map=uid_map,
                code_guard=code_guard,
            )
        except IsotomeValueError as exc:
            if exc.code != "export.identifyingCode":
                raise
            raise HTTPException(
                status_code=422,
                detail="A retained DICOM code may contain selected identifying information",
            ) from None

    @staticmethod
    def _serialize_dataset(dataset: Dataset) -> bytes:
        buffer = BytesIO()
        try:
            dataset.save_as(buffer, write_like_original=False)
        except Exception:
            raise HTTPException(status_code=400, detail="Could not encode the DICOM metadata copy") from None
        return buffer.getvalue()

    def _build_patient_token(self, prefix: str, series_id: str) -> str:
        return build_patient_token(prefix, series_id)

    def _safe_file_name_part(self, value: object) -> str:
        return self._SAFE_FILE_NAME_PATTERN.sub("-", str(value)).strip(".-_ ")


dicom_deidentify_service = DicomDeidentifyService()
