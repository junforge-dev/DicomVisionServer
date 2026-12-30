"""DIMSE query/retrieve adapter backed by isotome_pacs.dimse_client."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from pydicom.dataset import Dataset
from pydicom.multival import MultiValue
from isotome_pacs.client import PacsError
from isotome_pacs.dimse_client import (
    DIMSE_PENDING_STATUSES,
    DIMSE_SUCCESS_STATUS,
    DIMSE_WARNING_STATUSES,
    DimseEndpoint,
    dimse_c_echo,
    dimse_c_find,
    dimse_c_get_series,
    format_status,
    safe_sop_instance_uid,
    status_code,
    store_c_get_dataset,
    suboperation_total,
)

from app.core.logging import get_logger
from app.services.pacs_selection import checked_series, checked_studies, patient_fields
from app.schemas.pacs import (
    PacsDimseProfile,
    PacsDimseSeriesQueryRequest,
    PacsDimseStudyQueryRequest,
    PacsDicomwebTestResponse,
    PacsQidoSeriesQueryResponse,
    PacsQidoStudyQueryResponse,
    PacsSeriesItem,
    PacsStudyItem,
)


logger = get_logger(__name__)


class PacsDimseError(RuntimeError):
    pass


def _to_endpoint(profile: PacsDimseProfile) -> DimseEndpoint:
    return DimseEndpoint(
        host=profile.host,
        port=profile.port,
        called_ae=profile.called_ae_title,
        calling_ae=profile.client_ae_title,
        timeout_seconds=profile.timeout_seconds,
        query_model=profile.query_model,
    )


class PacsDimseService:
    def __init__(self, ae_factory: Callable[[str], Any] | None = None) -> None:
        self._ae_factory = ae_factory

    def test_connection(self, profile: PacsDimseProfile) -> PacsDicomwebTestResponse:
        ok, code, message = dimse_c_echo(_to_endpoint(profile), ae_factory=self._ae_factory)
        if not ok and code is None:
            message = "DIMSE connection failed."
        return PacsDicomwebTestResponse(ok=ok, statusCode=code, message=message)

    def query_studies(self, payload: PacsDimseStudyQueryRequest) -> PacsQidoStudyQueryResponse:
        dataset = self._study_query_dataset(payload)
        records = self._send_c_find(payload.profile, dataset, limit=payload.limit, offset=payload.offset)
        return PacsQidoStudyQueryResponse(items=checked_studies([self._parse_study(record) for record in records]))

    def query_series(self, payload: PacsDimseSeriesQueryRequest) -> PacsQidoSeriesQueryResponse:
        dataset = self._series_query_dataset(payload)
        records = self._send_c_find(payload.profile, dataset, limit=payload.limit, offset=payload.offset)
        items = [self._parse_series(record, payload.study_instance_uid) for record in records]
        return PacsQidoSeriesQueryResponse(items=checked_series(items, payload))

    def retrieve_series(
        self,
        profile: PacsDimseProfile,
        *,
        study_instance_uid: str,
        series_instance_uid: str,
        output_dir: Path,
        progress_callback: Callable[[int, int], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> int:
        try:
            count = dimse_c_get_series(
                _to_endpoint(profile),
                study_instance_uid=study_instance_uid,
                series_instance_uid=series_instance_uid,
                output_dir=output_dir,
                progress_callback=progress_callback,
                should_cancel=should_cancel,
                ae_factory=self._ae_factory,
            )
        except PacsError:
            raise PacsDimseError("DIMSE series retrieval failed.") from None
        logger.info("DIMSE operation=C-GET received=%d", count)
        return count

    def _send_c_find(
        self,
        profile: PacsDimseProfile,
        dataset: Dataset,
        *,
        limit: int,
        offset: int,
    ) -> list[Dataset]:
        try:
            records = dimse_c_find(
                _to_endpoint(profile),
                dataset,
                limit=limit,
                offset=offset,
                ae_factory=self._ae_factory,
            )
        except (PacsError, OSError, ValueError) as exc:
            logger.warning("DIMSE operation=C-FIND category=%s", type(exc).__name__)
            raise PacsDimseError("DIMSE query failed.") from None
        logger.info("DIMSE operation=C-FIND records=%d", len(records))
        return records

    @staticmethod
    def _store_c_get_dataset(event: Any, output_dir: Path, index: int) -> Path:
        return store_c_get_dataset(event, output_dir, index)

    @staticmethod
    def _safe_sop_instance_uid(value: Any) -> str:
        return safe_sop_instance_uid(value)

    @staticmethod
    def _study_query_dataset(payload: PacsDimseStudyQueryRequest) -> Dataset:
        dataset = Dataset()
        dataset.QueryRetrieveLevel = "STUDY"
        PacsDimseService._set_value(dataset, "StudyInstanceUID", payload.study_instance_uid)
        PacsDimseService._set_value(dataset, "PatientID", payload.patient_id)
        PacsDimseService._set_value(dataset, "PatientName", payload.patient_name)
        PacsDimseService._set_value(dataset, "AccessionNumber", payload.accession_number)
        PacsDimseService._set_value(dataset, "StudyDescription", payload.study_description)
        PacsDimseService._set_value(dataset, "ModalitiesInStudy", payload.modality)
        PacsDimseService._set_value(dataset, "StudyDate", PacsDimseService._dicom_date_range(payload.study_date_from, payload.study_date_to))
        PacsDimseService._ensure_return_keys(
            dataset,
            ["StudyTime", "NumberOfStudyRelatedSeries", "NumberOfStudyRelatedInstances", "IssuerOfPatientID"],
        )
        return dataset

    @staticmethod
    def _series_query_dataset(payload: PacsDimseSeriesQueryRequest) -> Dataset:
        dataset = Dataset()
        dataset.QueryRetrieveLevel = "SERIES"
        dataset.StudyInstanceUID = payload.study_instance_uid.strip()
        PacsDimseService._set_value(dataset, "SeriesInstanceUID", payload.series_instance_uid)
        PacsDimseService._set_value(dataset, "Modality", payload.modality)
        PacsDimseService._set_value(dataset, "SeriesDescription", payload.series_description)
        PacsDimseService._set_value(dataset, "BodyPartExamined", payload.body_part_examined)
        PacsDimseService._ensure_return_keys(
            dataset,
            ["SeriesNumber", "NumberOfSeriesRelatedInstances"],
        )
        return dataset

    @staticmethod
    def _set_value(dataset: Dataset, keyword: str, value: str | None) -> None:
        normalized = value.strip() if isinstance(value, str) else ""
        setattr(dataset, keyword, normalized)

    @staticmethod
    def _ensure_return_keys(dataset: Dataset, keywords: Iterable[str]) -> None:
        for keyword in keywords:
            if keyword not in dataset:
                setattr(dataset, keyword, "")

    @staticmethod
    def _dicom_date_range(start: str | None, end: str | None) -> str | None:
        start_value = PacsDimseService._normalize_dicom_date(start)
        end_value = PacsDimseService._normalize_dicom_date(end)
        if start_value and end_value:
            return f"{start_value}-{end_value}"
        if start_value:
            return f"{start_value}-"
        if end_value:
            return f"-{end_value}"
        return None

    @staticmethod
    def _normalize_dicom_date(value: str | None) -> str | None:
        if not value:
            return None
        stripped = value.strip().replace("-", "")
        return stripped if len(stripped) == 8 and stripped.isdigit() else None

    @staticmethod
    def _parse_study(record: Dataset) -> PacsStudyItem:
        return PacsStudyItem(
            studyInstanceUid=PacsDimseService._text_value(record, "StudyInstanceUID") or "",
            **patient_fields(record),
            studyDate=PacsDimseService._text_value(record, "StudyDate"),
            studyTime=PacsDimseService._text_value(record, "StudyTime"),
            accessionNumber=PacsDimseService._text_value(record, "AccessionNumber"),
            studyDescription=PacsDimseService._text_value(record, "StudyDescription"),
            modalitiesInStudy=PacsDimseService._list_values(record, "ModalitiesInStudy"),
            numberOfStudyRelatedSeries=PacsDimseService._int_value(record, "NumberOfStudyRelatedSeries"),
            numberOfStudyRelatedInstances=PacsDimseService._int_value(record, "NumberOfStudyRelatedInstances"),
            raw=PacsDimseService._raw_dataset(record),
        )

    @staticmethod
    def _parse_series(record: Dataset, fallback_study_uid: str) -> PacsSeriesItem:
        return PacsSeriesItem(
            **patient_fields(record),
            studyInstanceUid=PacsDimseService._text_value(record, "StudyInstanceUID") or fallback_study_uid,
            seriesInstanceUid=PacsDimseService._text_value(record, "SeriesInstanceUID") or "",
            seriesNumber=PacsDimseService._text_value(record, "SeriesNumber"),
            modality=PacsDimseService._text_value(record, "Modality"),
            seriesDescription=PacsDimseService._text_value(record, "SeriesDescription"),
            bodyPartExamined=PacsDimseService._text_value(record, "BodyPartExamined"),
            numberOfSeriesRelatedInstances=PacsDimseService._int_value(record, "NumberOfSeriesRelatedInstances"),
            raw=PacsDimseService._raw_dataset(record),
        )

    @staticmethod
    def _text_value(record: Dataset, keyword: str) -> str | None:
        value = record.get(keyword)
        if value is None:
            return None
        if isinstance(value, MultiValue):
            return "\\".join(str(item) for item in value if item is not None) or None
        text = str(value)
        return text if text else None

    @staticmethod
    def _list_values(record: Dataset, keyword: str) -> list[str]:
        value = record.get(keyword)
        if value is None:
            return []
        if isinstance(value, MultiValue):
            return [str(item) for item in value if item is not None and str(item)]
        text = str(value)
        if not text:
            return []
        return [item for item in text.split("\\") if item]

    @staticmethod
    def _int_value(record: Dataset, keyword: str) -> int | None:
        value = PacsDimseService._text_value(record, keyword)
        if value is None:
            return None
        try:
            return int(value)
        except ValueError:
            return None

    @staticmethod
    def _raw_dataset(record: Dataset) -> dict[str, str]:
        raw: dict[str, str] = {}
        for element in record:
            keyword = element.keyword or str(element.tag)
            raw[keyword] = str(element.value)
        return raw

    @staticmethod
    def _status_code(status: Any) -> int | None:
        return status_code(status)

    @staticmethod
    def _format_status(status: int | None) -> str:
        return format_status(status)

    @staticmethod
    def _suboperation_total(status: Any) -> int:
        return suboperation_total(status)


pacs_dimse_service = PacsDimseService()
