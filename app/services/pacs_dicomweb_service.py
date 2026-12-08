from __future__ import annotations

import base64
import io
from typing import Any
from urllib.parse import quote

import httpx
from PIL import Image, ImageOps
from radforge_pacs.client import PacsError
from radforge_pacs.dicomweb import (
    DICOMWEB_ACCEPT_HEADER,
    DICOMWEB_DICOM_ACCEPT_HEADER,
    DICOMWEB_RENDERED_ACCEPT_HEADER,
    TAG_SOP_INSTANCE_UID,
    build_series_query_params,
    build_study_query_params,
    dicom_json_value,
    extract_dicom_multipart_payload,
    instance_resource_path,
    join_dicomweb_url,
    parse_series_record,
    parse_study_record,
    render_dicom_thumbnail_array,
    summarize_series_preview_records,
)

from app.schemas.pacs import (
    PacsDicomwebProfile,
    PacsDicomwebTestResponse,
    PacsQidoSeriesQueryRequest,
    PacsQidoSeriesQueryResponse,
    PacsQidoStudyQueryRequest,
    PacsQidoStudyQueryResponse,
    PacsSeriesItem,
    PacsSeriesPreviewRequest,
    PacsSeriesPreviewResponse,
    PacsStudyItem,
)

PACS_THUMBNAIL_SIZE = (192, 192)


class PacsDicomwebError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class PacsDicomwebService:
    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport

    def test_connection(self, profile: PacsDicomwebProfile) -> PacsDicomwebTestResponse:
        try:
            url = join_dicomweb_url(profile.base_url, profile.qido_path, "studies")
            response = self._get(profile, url, params={"limit": "1"})
            if 200 <= response.status_code < 300:
                return PacsDicomwebTestResponse(
                    ok=True, statusCode=response.status_code, message="DICOMweb QIDO connection succeeded."
                )
            return PacsDicomwebTestResponse(
                ok=False,
                statusCode=response.status_code,
                message=f"DICOMweb QIDO returned HTTP {response.status_code}.",
            )
        except PacsDicomwebError as exc:
            return PacsDicomwebTestResponse(ok=False, statusCode=exc.status_code, message=str(exc))

    def query_studies(self, payload: PacsQidoStudyQueryRequest) -> PacsQidoStudyQueryResponse:
        params = build_study_query_params(
            limit=payload.limit,
            offset=payload.offset,
            study_instance_uid=payload.study_instance_uid,
            patient_id=payload.patient_id,
            patient_name=payload.patient_name,
            accession_number=payload.accession_number,
            study_description=payload.study_description,
            modality=payload.modality,
            study_date_from=payload.study_date_from,
            study_date_to=payload.study_date_to,
        )
        url = join_dicomweb_url(payload.profile.base_url, payload.profile.qido_path, "studies")
        records = self._get_dicom_json(payload.profile, url, params=params)
        return PacsQidoStudyQueryResponse(items=[PacsStudyItem(**parse_study_record(record)) for record in records])

    def query_series(self, payload: PacsQidoSeriesQueryRequest) -> PacsQidoSeriesQueryResponse:
        params = build_series_query_params(
            limit=payload.limit,
            offset=payload.offset,
            series_instance_uid=payload.series_instance_uid,
            modality=payload.modality,
            series_description=payload.series_description,
            body_part_examined=payload.body_part_examined,
        )
        study_uid = quote(payload.study_instance_uid, safe="")
        url = join_dicomweb_url(payload.profile.base_url, payload.profile.qido_path, f"studies/{study_uid}/series")
        records = self._get_dicom_json(payload.profile, url, params=params)
        return PacsQidoSeriesQueryResponse(
            items=[PacsSeriesItem(**parse_series_record(record, payload.study_instance_uid)) for record in records]
        )

    def preview_series(self, payload: PacsSeriesPreviewRequest) -> PacsSeriesPreviewResponse:
        records = self.query_instance_records(
            payload.profile,
            study_instance_uid=payload.study_instance_uid,
            series_instance_uid=payload.series_instance_uid,
        )
        first_record = records[0] if records else {}
        sop_instance_uid = dicom_json_value(first_record, TAG_SOP_INSTANCE_UID)
        metadata_record: dict[str, Any] = {}
        if sop_instance_uid:
            try:
                metadata_record = self.get_instance_metadata(
                    payload.profile,
                    study_instance_uid=payload.study_instance_uid,
                    series_instance_uid=payload.series_instance_uid,
                    sop_instance_uid=sop_instance_uid,
                )
            except PacsDicomwebError:
                metadata_record = {}

        summary = summarize_series_preview_records(records, first_instance_metadata=metadata_record)
        thumbnail_src: str | None = None
        thumbnail_error: str | None = None

        if payload.thumbnail and sop_instance_uid:
            try:
                media_type, content = self.render_instance_thumbnail(
                    payload.profile,
                    study_instance_uid=payload.study_instance_uid,
                    series_instance_uid=payload.series_instance_uid,
                    sop_instance_uid=sop_instance_uid,
                )
                if content:
                    encoded = base64.b64encode(content).decode("ascii")
                    thumbnail_src = f"data:{media_type};base64,{encoded}"
            except PacsDicomwebError as exc:
                thumbnail_error = str(exc)

        return PacsSeriesPreviewResponse(
            studyInstanceUid=payload.study_instance_uid,
            seriesInstanceUid=payload.series_instance_uid,
            instanceCount=summary["instance_count"],
            rows=summary["rows"],
            columns=summary["columns"],
            numberOfFrames=summary["number_of_frames"],
            hasMultiFrameInstances=summary["has_multi_frame_instances"],
            transferSyntaxes=summary["transfer_syntaxes"],
            isCompressed=summary["is_compressed"],
            photometricInterpretations=summary["photometric_interpretations"],
            sopInstanceUid=summary["sop_instance_uid"],
            thumbnailSrc=thumbnail_src,
            thumbnailError=thumbnail_error,
        )

    def query_instance_uids(
        self,
        profile: PacsDicomwebProfile,
        *,
        study_instance_uid: str,
        series_instance_uid: str,
    ) -> list[str]:
        records = self.query_instance_records(
            profile,
            study_instance_uid=study_instance_uid,
            series_instance_uid=series_instance_uid,
        )
        return [uid for record in records if (uid := dicom_json_value(record, TAG_SOP_INSTANCE_UID))]

    def query_instance_records(
        self,
        profile: PacsDicomwebProfile,
        *,
        study_instance_uid: str,
        series_instance_uid: str,
    ) -> list[dict[str, Any]]:
        path = instance_resource_path(study_instance_uid, series_instance_uid)
        url = join_dicomweb_url(profile.base_url, profile.qido_path, path)
        return self._get_dicom_json(profile, url, params={})

    def get_instance_metadata(
        self,
        profile: PacsDicomwebProfile,
        *,
        study_instance_uid: str,
        series_instance_uid: str,
        sop_instance_uid: str,
    ) -> dict[str, Any]:
        path = f"{instance_resource_path(study_instance_uid, series_instance_uid, sop_instance_uid)}/metadata"
        url = join_dicomweb_url(profile.base_url, profile.wado_path, path)
        records = self._get_dicom_json(profile, url, params={})
        return records[0] if records else {}

    def download_instance(
        self,
        profile: PacsDicomwebProfile,
        *,
        study_instance_uid: str,
        series_instance_uid: str,
        sop_instance_uid: str,
    ) -> bytes:
        path = instance_resource_path(study_instance_uid, series_instance_uid, sop_instance_uid)
        url = join_dicomweb_url(profile.base_url, profile.wado_path, path)
        response = self._get(profile, url, params={}, accept_header=DICOMWEB_DICOM_ACCEPT_HEADER)
        if not 200 <= response.status_code < 300:
            raise PacsDicomwebError(f"DICOMweb WADO returned HTTP {response.status_code}.", status_code=response.status_code)
        try:
            return extract_dicom_multipart_payload(response.content, response.headers.get("content-type", ""))
        except PacsError as exc:
            raise PacsDicomwebError(str(exc)) from exc

    def render_instance_thumbnail(
        self,
        profile: PacsDicomwebProfile,
        *,
        study_instance_uid: str,
        series_instance_uid: str,
        sop_instance_uid: str,
    ) -> tuple[str, bytes]:
        path = f"{instance_resource_path(study_instance_uid, series_instance_uid, sop_instance_uid)}/rendered"
        url = join_dicomweb_url(profile.base_url, profile.wado_path, path)
        response = self._get(profile, url, params={}, accept_header=DICOMWEB_RENDERED_ACCEPT_HEADER)
        if not 200 <= response.status_code < 300:
            rendered_error = PacsDicomwebError(
                f"DICOMweb rendered thumbnail returned HTTP {response.status_code}.", status_code=response.status_code
            )
            try:
                return self.render_downloaded_instance_thumbnail(
                    profile,
                    study_instance_uid=study_instance_uid,
                    series_instance_uid=series_instance_uid,
                    sop_instance_uid=sop_instance_uid,
                )
            except PacsDicomwebError as exc:
                raise PacsDicomwebError(
                    f"{rendered_error} Local DICOM thumbnail fallback failed: {exc}", status_code=response.status_code
                ) from exc
        media_type = response.headers.get("content-type", "image/png").split(";", 1)[0].strip().lower()
        if not media_type.startswith("image/"):
            media_type = "image/png"
        return media_type, response.content

    def render_downloaded_instance_thumbnail(
        self,
        profile: PacsDicomwebProfile,
        *,
        study_instance_uid: str,
        series_instance_uid: str,
        sop_instance_uid: str,
    ) -> tuple[str, bytes]:
        content = self.download_instance(
            profile,
            study_instance_uid=study_instance_uid,
            series_instance_uid=series_instance_uid,
            sop_instance_uid=sop_instance_uid,
        )
        return "image/png", self._render_dicom_thumbnail(content)

    def _get_dicom_json(
        self,
        profile: PacsDicomwebProfile,
        url: str,
        *,
        params: dict[str, str],
    ) -> list[dict[str, Any]]:
        response = self._get(profile, url, params=params)
        if response.status_code == 204:
            return []
        if not 200 <= response.status_code < 300:
            raise PacsDicomwebError(f"DICOMweb QIDO returned HTTP {response.status_code}.", status_code=response.status_code)
        try:
            payload = response.json()
        except ValueError as exc:
            raise PacsDicomwebError("DICOMweb QIDO did not return valid JSON.", status_code=response.status_code) from exc
        if not isinstance(payload, list):
            raise PacsDicomwebError("DICOMweb QIDO response must be a JSON array.", status_code=response.status_code)
        return [record for record in payload if isinstance(record, dict)]

    def _get(
        self,
        profile: PacsDicomwebProfile,
        url: str,
        *,
        params: dict[str, str],
        accept_header: str = DICOMWEB_ACCEPT_HEADER,
    ) -> httpx.Response:
        headers = {"Accept": accept_header}
        if profile.auth_type == "bearer" and profile.bearer_token:
            headers["Authorization"] = f"Bearer {profile.bearer_token}"
        auth: httpx.Auth | None = None
        if profile.auth_type == "basic":
            auth = httpx.BasicAuth(profile.username or "", profile.password or "")
        try:
            with httpx.Client(
                headers=headers,
                auth=auth,
                timeout=profile.timeout_seconds,
                follow_redirects=True,
                trust_env=False,
                transport=self._transport,
            ) as client:
                return client.get(url, params=params)
        except httpx.RequestError as exc:
            raise PacsDicomwebError(f"DICOMweb request failed: {exc}") from exc

    @staticmethod
    def _render_dicom_thumbnail(content: bytes) -> bytes:
        try:
            array = render_dicom_thumbnail_array(content)
        except PacsError as exc:
            raise PacsDicomwebError(str(exc)) from exc
        image = ImageOps.contain(Image.fromarray(array), PACS_THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
        canvas = Image.new(image.mode, PACS_THUMBNAIL_SIZE, 0)
        canvas.paste(image, ((PACS_THUMBNAIL_SIZE[0] - image.width) // 2, (PACS_THUMBNAIL_SIZE[1] - image.height) // 2))

        buffer = io.BytesIO()
        canvas.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()


pacs_dicomweb_service = PacsDicomwebService()
