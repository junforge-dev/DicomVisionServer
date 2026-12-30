from __future__ import annotations

import base64
import io
from typing import Any
from urllib.parse import quote

import httpx
import pydicom
from PIL import Image, ImageOps
from isotome_pacs.client import HTJ2K_LOSSLESS_ACCEPT, PacsError, validate_instance
from isotome_pacs.dicomweb import (
    DICOMWEB_ACCEPT_HEADER,
    DICOMWEB_DICOM_ACCEPT_HEADER,
    DICOMWEB_RENDERED_ACCEPT_HEADER,
    build_series_query_params,
    build_study_query_params,
    extract_dicom_multipart_payload,
    instance_resource_path,
    join_dicomweb_url,
    parse_series_record,
    parse_study_record,
    render_dicom_thumbnail_array,
    summarize_series_preview_records,
)

from app.services.pacs_selection import (
    PacsSelection, PacsSelectionError, checked_query_uids, checked_series, checked_studies, patient_fields,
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


def _origin(url: httpx.URL) -> tuple[str, str, int | None]:
    return url.scheme, url.host, url.port


def _service_url(base_url: str, path: str, resource: str) -> str:
    try:
        base = httpx.URL(base_url.strip())
        service = httpx.URL(path.strip())
        if base.scheme not in {"http", "https"} or not base.host:
            raise ValueError
        if any(u.userinfo or u.query or u.fragment for u in (base, service)):
            raise ValueError
        if (service.scheme or service.host) and _origin(service) != _origin(base):
            raise ValueError
        return join_dicomweb_url(base_url, path, resource)
    except (ValueError, httpx.InvalidURL):
        raise PacsDicomwebError("Invalid DICOMweb address or service path.") from None


class PacsDicomwebService:
    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport

    def test_connection(self, profile: PacsDicomwebProfile) -> PacsDicomwebTestResponse:
        try:
            url = _service_url(profile.base_url, profile.qido_path, "studies")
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
        url = _service_url(payload.profile.base_url, payload.profile.qido_path, "studies")
        records = self._get_dicom_json(payload.profile, url, params={
            **params,
            "includefield": ["IssuerOfPatientID", "TypeOfPatientID", "IssuerOfPatientIDQualifiersSequence"],
        })
        for row in records:
            checked_query_uids(row)
        items = [PacsStudyItem(**(parse_study_record(row) | patient_fields(row))) for row in records]
        return PacsQidoStudyQueryResponse(items=checked_studies(items))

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
        url = _service_url(payload.profile.base_url, payload.profile.qido_path, f"studies/{study_uid}/series")
        records = self._get_dicom_json(payload.profile, url, params=params)
        for row in records:
            checked_query_uids(row, payload.study_instance_uid)
        items = [PacsSeriesItem(**parse_series_record(row, payload.study_instance_uid), **patient_fields(row))
                 for row in records]
        return PacsQidoSeriesQueryResponse(items=checked_series(items, payload))

    def preview_series(self, payload: PacsSeriesPreviewRequest) -> PacsSeriesPreviewResponse:
        selection = PacsSelection(payload)
        records, uids = self._query_instances(
            payload.profile, payload.study_instance_uid, payload.series_instance_uid, selection,
        )
        sop_instance_uid = uids[0] if uids else None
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
            selection.check_json(metadata_record, payload.study_instance_uid, payload.series_instance_uid,
                                 sop_instance_uid)

        summary = summarize_series_preview_records(records, first_instance_metadata=metadata_record)
        thumbnail_src: str | None = None
        thumbnail_error: str | None = None

        if payload.thumbnail and sop_instance_uid:
            try:
                ids = dict(study_instance_uid=payload.study_instance_uid,
                           series_instance_uid=payload.series_instance_uid, sop_instance_uid=sop_instance_uid)
                if selection.identity.model_dump(exclude_none=True):
                    # A rendered JPEG has no DICOM IDs to compare with the requested patient.
                    source = self.download_instance(payload.profile, **ids)
                    ds = pydicom.dcmread(io.BytesIO(source), stop_before_pixels=True)
                    selection.check_header(ds)
                    media_type, content = "image/png", self._render_dicom_thumbnail(source)
                else:
                    media_type, content = self.render_instance_thumbnail(payload.profile, **ids)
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
        selection: PacsSelection | None = None,
    ) -> list[str]:
        _, uids = self._query_instances(profile, study_instance_uid, series_instance_uid, selection or PacsSelection())
        return uids

    def query_instance_records(
        self,
        profile: PacsDicomwebProfile,
        *,
        study_instance_uid: str,
        series_instance_uid: str,
    ) -> list[dict[str, Any]]:
        records, _ = self._query_instances(profile, study_instance_uid, series_instance_uid, PacsSelection())
        return records

    def _query_instances(
        self, profile: PacsDicomwebProfile, study: str, series: str, selection: PacsSelection,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        path = instance_resource_path(study, series)
        url = _service_url(profile.base_url, profile.qido_path, path)
        records, uids, seen = [], [], set()
        expected = selection.expected_count
        while True:
            # Use the original endpoint for every page. Never send credentials
            # to a server-provided Link URL. Older servers can omit paging hints.
            params = {"offset": str(len(records))} if records else {}
            response = self._get(profile, url, params=params)
            page = self._read_dicom_json(response)
            page_uids = selection.check_instances(page, study, series)
            if (records and not page) or seen.intersection(page_uids):
                raise PacsSelectionError
            seen.update(page_uids)
            records.extend(page)
            uids.extend(page_uids)
            if len(records) > 100_000 or (expected is not None and len(records) > expected):
                raise PacsSelectionError
            warning = response.headers.get("warning", "").lower()
            more = "next" in response.links or (
                "299" in warning and ("exceed" in warning or "additional results" in warning or "truncat" in warning)
            )
            if not more and (expected is None or len(records) == expected):
                return records, uids
            if not page or len(records) == expected:
                raise PacsSelectionError

    def get_instance_metadata(
        self,
        profile: PacsDicomwebProfile,
        *,
        study_instance_uid: str,
        series_instance_uid: str,
        sop_instance_uid: str,
    ) -> dict[str, Any]:
        path = f"{instance_resource_path(study_instance_uid, series_instance_uid, sop_instance_uid)}/metadata"
        url = _service_url(profile.base_url, profile.wado_path, path)
        records = self._get_dicom_json(profile, url, params={})
        if len(records) > 1:
            raise PacsSelectionError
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
        url = _service_url(profile.base_url, profile.wado_path, path)
        response = self._get(profile, url, params={}, accept_header=DICOMWEB_DICOM_ACCEPT_HEADER)
        retry = response.status_code == 406
        if retry:
            response = self._get(profile, url, params={}, accept_header=HTJ2K_LOSSLESS_ACCEPT)
        # A partial representation must never enter the full-instance import path.
        if response.status_code != 200:
            raise PacsDicomwebError(f"DICOMweb WADO returned HTTP {response.status_code}.", status_code=response.status_code)
        try:
            data = extract_dicom_multipart_payload(response.content, response.headers.get("content-type", ""))
        except PacsError as exc:
            raise PacsDicomwebError(str(exc)) from exc
        try:
            validate_instance(io.BytesIO(data), study_instance_uid, series_instance_uid, sop_instance_uid,
                              require_htj2k=retry)
        except PacsError as exc:
            if retry:
                raise PacsDicomwebError("WADO did not return the requested lossless HTJ2K instance.") from exc
            raise PacsDicomwebError("WADO did not return the requested instance.") from exc
        return data

    def render_instance_thumbnail(
        self,
        profile: PacsDicomwebProfile,
        *,
        study_instance_uid: str,
        series_instance_uid: str,
        sop_instance_uid: str,
    ) -> tuple[str, bytes]:
        path = f"{instance_resource_path(study_instance_uid, series_instance_uid, sop_instance_uid)}/rendered"
        url = _service_url(profile.base_url, profile.wado_path, path)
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
        params: dict[str, str | list[str]],
    ) -> list[dict[str, Any]]:
        return self._read_dicom_json(self._get(profile, url, params=params))

    @staticmethod
    def _read_dicom_json(response: httpx.Response) -> list[dict[str, Any]]:
        if response.status_code == 204:
            return []
        if response.status_code != 200:
            raise PacsDicomwebError(f"DICOMweb QIDO returned HTTP {response.status_code}.", status_code=response.status_code)
        try:
            payload = response.json()
        except ValueError as exc:
            raise PacsDicomwebError("DICOMweb QIDO did not return valid JSON.", status_code=response.status_code) from exc
        if not isinstance(payload, list):
            raise PacsDicomwebError("DICOMweb QIDO response must be a JSON array.", status_code=response.status_code)
        if not all(isinstance(record, dict) for record in payload):
            raise PacsSelectionError
        return payload

    def _get(
        self,
        profile: PacsDicomwebProfile,
        url: str,
        *,
        params: dict[str, str | list[str]],
        accept_header: str = DICOMWEB_ACCEPT_HEADER,
    ) -> httpx.Response:
        headers = {"Accept": accept_header}
        if profile.auth_type == "bearer":
            if not (profile.bearer_token or "").strip():
                raise PacsDicomwebError("DICOMweb bearer token is required.")
            headers["Authorization"] = f"Bearer {profile.bearer_token}"
        auth: httpx.Auth | None = None
        if profile.auth_type == "basic":
            if not (profile.username or "").strip():
                raise PacsDicomwebError("DICOMweb username is required.")
            auth = httpx.BasicAuth(profile.username, profile.password or "")

        expected = _origin(httpx.URL(profile.base_url.strip()))

        def verify_origin(request: httpx.Request) -> None:
            # This hook runs before the initial request and each redirect.
            if request.url.userinfo or _origin(request.url) != expected:
                raise PacsDicomwebError("DICOMweb response redirected outside the configured server.")

        try:
            with httpx.Client(
                headers=headers,
                auth=auth,
                timeout=profile.timeout_seconds,
                follow_redirects=True,
                event_hooks={"request": [verify_origin]},
                trust_env=False,
                transport=self._transport,
            ) as client:
                return client.get(url, params=params)
        except (httpx.RequestError, httpx.InvalidURL, ValueError):
            raise PacsDicomwebError("DICOMweb request failed.") from None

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
