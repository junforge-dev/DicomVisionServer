from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.workspace import RegistrationHeader, get_request_workspace_id
from app.core.config import get_settings
from app.models.viewer import SeriesRecord
from app.schemas.dicom import (
    CornerInfoRequest,
    CornerInfoResponse,
    DicomCompatibilityRequest,
    DicomCompatibilityResponse,
    DicomDeidentifyRequest,
    DicomTagsRequest,
    DicomTagsResponse,
    DicomTagModifyJobStatusResponse,
    DicomTagModifyRequest,
    FourDPhasesRequest,
    FourDPhasesResponse,
    LoadFolderRequest,
    LoadFolderResponse,
    LoadSampleResponse,
    SliceIdentityRequest,
    SliceIdentityResponse,
)
from app.services.dicom_deidentify_job_service import dicom_deidentify_job_service
from app.services.dicom_deidentify_service import dicom_deidentify_service
from app.services.dicom_source_guard import resolve_slice_identity
from app.services.dicom_tag_job_service import dicom_tag_job_service
from app.services.dicom_tag_service import dicom_tag_service
from app.services.dicom_upload_service import dicom_upload_service
from app.services.four_d_service import four_d_service
from app.services.registration_recovery import RegistrationRequest
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from app.schemas.view import MontageDisplayConfigResponse


class DicomUploadRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()
        if self.path.endswith("/loadFolder"):
            async def folder_handler(request: Request):
                if not get_settings().web_server_folders_enabled:
                    raise HTTPException(403, "Server file access is disabled on this site")
                return await handler(request)

            return folder_handler
        if self.path.endswith((
            "/slice-identity", "/tags", "/modifyTag", "/modifyTag/jobs", "/deidentify", "/deidentify/jobs",
        )):
            async def source_handler(request: Request):
                try:
                    return await handler(request)
                except RequestValidationError:
                    # FastAPI's default detail may echo tag values or source identifiers.
                    raise HTTPException(422, "Invalid DICOM source request") from None

            return source_handler
        if not self.path.endswith("/upload"):
            return handler

        async def upload_handler(request: Request):
            # Parse before FastAPI's File/Form dependency parsing, which defaults
            # to 1000 files/fields even when the upload service allows more.
            limit = max(1, int(get_settings().web_upload_max_files))
            try:
                hints = ("retainedSeriesIds", "uploadViewGroups")
                async with request.form(max_files=limit, max_fields=limit + len(hints)) as form:
                    # Reserve at most one field per hint without raising the paths limit.
                    for key in hints:
                        hint = form.getlist(key)
                        if hint and (len(hint) != 1 or not isinstance(hint[0], str) or not hint[0]):
                            raise HTTPException(422, "Expected one value per upload hint.")
                    if sum(isinstance(v, str) and k not in hints
                           for k, v in form.multi_items()) > limit:
                        raise HTTPException(413, f"Upload exceeds the configured limit of {limit} files or paths")
                    return await handler(request)
            except StarletteHTTPException as exc:
                if exc.status_code == 400 and str(exc.detail).startswith(("Too many files.", "Too many fields.")):
                    raise HTTPException(status_code=413, detail=f"Upload exceeds the configured limit of {limit} files or paths") from exc
                raise

        return upload_handler


router = APIRouter(prefix="/dicom", tags=["dicom"], route_class=DicomUploadRoute)
settings = get_settings()
BUNDLED_SAMPLE_DICOM_PATH = Path(__file__).resolve().parents[3] / "generated-demo"
LEGACY_SAMPLE_DICOM_PATH = Path(__file__).resolve().parents[3] / "sample-data"
_demo_lock = Lock()


def _resolve_existing_path(path: Path) -> str | None:
    expanded_path = path.expanduser()
    if expanded_path.exists():
        return str(expanded_path.resolve())
    return None


def _dicom_artifact_headers(
    *,
    artifact_kind: str,
    data_version: str | None = None,
    file_name: str,
    modified_count: int,
    series_folder: str,
    fallback_file_name: str,
    keyword: str = "",
    purpose: str = "",
    tag: str = "",
    vr: str = "",
) -> dict[str, str]:
    ascii_file_name = file_name.replace("\\", "-").replace("/", "-").encode("ascii", errors="ignore").decode("ascii").strip()
    quoted_file_name = quote(file_name, safe="")
    headers = {
        "Content-Disposition": f"attachment; filename=\"{ascii_file_name or fallback_file_name}\"; filename*=UTF-8''{quoted_file_name}",
        "X-DicomVision-Artifact-Kind": artifact_kind,
        "X-DicomVision-File-Name": quoted_file_name,
        "X-DicomVision-Keyword": keyword,
        "X-DicomVision-Modified-Count": str(modified_count),
        "X-DicomVision-Series-Folder": series_folder,
        "X-DicomVision-Tag": tag,
        "X-DicomVision-VR": vr,
    }
    if data_version:
        headers["X-DicomVision-Data-Version"] = data_version
    if purpose:
        headers["X-DicomVision-Artifact-Purpose"] = purpose
    if purpose == "deidentify":
        headers["Cache-Control"] = "no-store"
    return headers


def _dicom_tag_artifact_headers(
    *,
    artifact_kind: str,
    data_version: str | None = None,
    file_name: str,
    keyword: str,
    modified_count: int,
    series_folder: str,
    tag: str,
    vr: str,
) -> dict[str, str]:
    fallback_file_name = "dicom-tag-edits.zip" if artifact_kind == "zip" else "dicom-tag-edit.dcm"
    return _dicom_artifact_headers(
        artifact_kind=artifact_kind,
        data_version=data_version,
        fallback_file_name=fallback_file_name,
        file_name=file_name,
        keyword=keyword,
        modified_count=modified_count,
        purpose="tag-edit",
        series_folder=series_folder,
        tag=tag,
        vr=vr,
    )


def _includes_legacy_samples(path: str) -> bool:
    # A recursive scan of a parent directory would also serve the old images.
    candidate = Path(path).expanduser().resolve()
    legacy = LEGACY_SAMPLE_DICOM_PATH.resolve()
    return candidate.is_relative_to(legacy) or legacy.is_relative_to(candidate)


@cache
def _temporary_demo() -> TemporaryDirectory:
    # Retain one private directory per process for later slice requests.
    from scripts.create_demo import create_demo

    folder = TemporaryDirectory(prefix="dicomvision-demo-")
    create_demo(Path(folder.name) / "generated-demo")
    return folder


def _resolve_sample_dicom_path() -> str:
    configured = (settings.web_sample_dicom_path or "").strip()
    configured_path = _resolve_existing_path(Path(configured)) if configured else None
    if configured_path and not _includes_legacy_samples(configured_path):
        return configured_path

    bundled_path = _resolve_existing_path(BUNDLED_SAMPLE_DICOM_PATH)
    if bundled_path and not _includes_legacy_samples(bundled_path):
        return bundled_path

    # Older source deployments can still have a legacy environment override
    # without the new build step. Never use that directory even as a fallback.
    if configured_path or bundled_path or (configured and _includes_legacy_samples(configured)):
        with _demo_lock:
            return str((Path(_temporary_demo().name) / "generated-demo").resolve())

    if configured:
        raise HTTPException(status_code=400, detail="WEB_SAMPLE_DICOM_PATH does not point to an existing file or folder")
    raise HTTPException(status_code=400, detail="WEB_SAMPLE_DICOM_PATH is not configured")


@router.post(
    "/loadFolder",
    response_model=LoadFolderResponse,
    summary="Scan a DICOM file or folder",
    description=(
        "Reads DICOM headers from a local file or folder, groups instances into series, "
        "registers them in memory, and returns lightweight series summaries. "
        "Pixel data is decoded later on demand by rendering APIs."
    ),
)
def load_folder(
    payload: LoadFolderRequest,
    workspace_id: str = Depends(get_request_workspace_id),
    registration: RegistrationHeader = None,
) -> LoadFolderResponse:
    """Register DICOM files without decoding all pixel data up front."""
    request = RegistrationRequest.parse(registration)
    if Path(payload.folder_path).expanduser().suffix.lower() in {".zip", ".7z", ".rar"}:
        return dicom_upload_service.load_archive_path(payload.folder_path, workspace_id=workspace_id, registration=request)
    return series_registry.load_folder(payload, workspace_id=workspace_id, registration=request)


@router.post(
    "/upload",
    response_model=LoadFolderResponse,
    summary="Upload and scan DICOM files",
    description=(
        "Receives browser-selected DICOM files or ZIP/7z/RAR archives, stores them in a server-side temporary upload session, "
        "groups them into series, registers those series in memory, and returns the same summary shape as loadFolder."
    ),
)
async def upload_dicom_files(
    files: list[UploadFile] = File(..., description="One or more DICOM files selected by the browser."),
    relativePaths: list[str] | None = Form(
        default=None,
        description="Optional browser-relative paths, used to preserve folder structure for webkitdirectory uploads.",
    ),
    retainedSeriesIds: str | None = Form(
        default=None,
        description="JSON array of up to 1024 visible series UUIDs (65536 UTF-8 bytes). "
                    "With a confirmed registration, keep a live upload when identical files are reselected.",
    ),
    uploadViewGroups: str | None = Form(
        default=None,
        description="JSON array of open tabs {seriesIds, viewIds, hasLocalEdits}. "
                    "Protect linked panes with drawings. Up to 128 groups, 2048 IDs and 131072 UTF-8 bytes.",
    ),
    workspace_id: str = Depends(get_request_workspace_id),
    registration: RegistrationHeader = None,
) -> LoadFolderResponse:
    """Upload browser-selected files and register discovered DICOM series."""
    request = RegistrationRequest.parse(
        registration, retained_series_ids=retainedSeriesIds, upload_view_groups=uploadViewGroups,
    )
    return await dicom_upload_service.upload_and_load(files, relativePaths, workspace_id=workspace_id,
                                                      registration=request)


@router.post(
    "/loadSample",
    response_model=LoadSampleResponse,
    summary="Load configured sample DICOM data",
    description="Loads the sample folder configured by WEB_SAMPLE_DICOM_PATH and returns the same series summary shape as loadFolder.",
)
def load_sample_folder(
    workspace_id: str = Depends(get_request_workspace_id),
    registration: RegistrationHeader = None,
) -> LoadSampleResponse:
    """Load the demo dataset used by the web preview mode."""
    sample_path = _resolve_sample_dicom_path()
    response = series_registry.load_folder(LoadFolderRequest(folderPath=sample_path), workspace_id=workspace_id,
                                           registration=RegistrationRequest.parse(registration))
    return LoadSampleResponse(**response.model_dump(), samplePath=sample_path)


@router.post(
    "/cornerInfo",
    response_model=CornerInfoResponse,
    summary="Build series corner information",
    description="Returns patient, study, series, image, and display metadata used by viewport corner overlays.",
)
def get_corner_info(
    payload: CornerInfoRequest,
    response: Response,
    workspace_id: str = Depends(get_request_workspace_id),
) -> CornerInfoResponse:
    """Return corner overlay metadata for the selected series."""
    series = series_registry.get(payload.series_id, workspace_id=workspace_id)
    result = viewer_service.get_series_corner_info(payload, workspace_id=workspace_id)
    response.headers.update(_registered_series_headers(series))
    return result


@router.get(
    "/thumbnail",
    summary="Get a series thumbnail",
    description="Returns a PNG thumbnail generated from the middle slice of a registered series.",
)
def get_series_thumbnail(
    seriesId: str,
    workspace_id: str = Depends(get_request_workspace_id),
) -> Response:
    """Return a small PNG preview for sidebar series cards."""
    return Response(
        content=series_registry.get_series_thumbnail_png(seriesId, workspace_id=workspace_id),
        media_type="image/png",
    )


def _registered_series_headers(series: SeriesRecord, index: int | None = None) -> dict[str, str]:
    # An append or reorder can reuse the logical ID. Never label already
    # rendered pixels or text with the version from a later registration.
    if series_registry.get(series.series_id, workspace_id=series.workspace_id) is not series:
        raise HTTPException(409, "Source changed. Reload the series.")
    # The same workspace, series ID and tile URL can now refer to a different slice.
    headers = {"Cache-Control": "no-store"}
    if series.registered_version:
        headers["X-DicomVision-Data-Version"] = series.registered_version
        if index is not None:
            headers["X-DicomVision-Slice-Index"] = str(index)
    return headers


@router.get(
    "/montage/corner-info",
    response_model=CornerInfoResponse,
    summary="Build corner information for a montage slice",
    description="Returns one slice's complete corner overlay without changing any open viewer state.",
)
def get_montage_corner_info(
    response: Response,
    seriesId: str,
    sliceIndex: int,
    ww: float | None = None,
    wl: float | None = None,
    workspace_id: str = Depends(get_request_workspace_id),
) -> CornerInfoResponse:
    series = series_registry.get(seriesId, workspace_id=workspace_id)
    result = viewer_service.get_montage_corner_info(
        seriesId,
        sliceIndex,
        window_width=ww,
        window_center=wl,
        workspace_id=workspace_id,
    )
    response.headers.update(_registered_series_headers(series, sliceIndex))
    return result


@router.get(
    "/montage/display-config",
    response_model=MontageDisplayConfigResponse,
    summary="Resolve montage display configuration",
)
def get_montage_display_config(
    response: Response,
    seriesId: str,
    petUnit: str | None = None,
    workspace_id: str = Depends(get_request_workspace_id),
) -> MontageDisplayConfigResponse:
    series = series_registry.get(seriesId, workspace_id=workspace_id)
    result = viewer_service.get_montage_display_config(
        seriesId,
        pet_unit=petUnit,
        workspace_id=workspace_id,
    )
    response.headers.update(_registered_series_headers(series))
    return result


@router.get(
    "/montage/tile",
    summary="Render a montage slice tile",
    description="Returns one WebP stack slice without changing the current index of an open viewer.",
)
def get_montage_tile(
    seriesId: str,
    sliceIndex: int,
    size: int = 256,
    ww: float | None = None,
    wl: float | None = None,
    pseudocolorPreset: str | None = None,
    petUnit: str | None = None,
    zoom: float = 1.0,
    offsetX: float = 0.0,
    offsetY: float = 0.0,
    rotationDegrees: float = 0.0,
    horFlip: bool = False,
    verFlip: bool = False,
    renderIntent: Literal["preview", "final"] = "final",
    workspace_id: str = Depends(get_request_workspace_id),
) -> Response:
    series = series_registry.get(seriesId, workspace_id=workspace_id)
    content = series_registry.get_montage_tile_webp(
        seriesId,
        sliceIndex,
        size=size,
        window_width=ww,
        window_center=wl,
        pseudocolor_preset=pseudocolorPreset,
        pet_unit=petUnit,
        zoom=zoom,
        offset_x=offsetX,
        offset_y=offsetY,
        rotation_degrees=rotationDegrees,
        hor_flip=horFlip,
        ver_flip=verFlip,
        render_intent=renderIntent,
        workspace_id=workspace_id,
    )
    return Response(content=content, media_type="image/webp", headers=_registered_series_headers(series, sliceIndex))


@router.post(
    "/compatibility",
    response_model=DicomCompatibilityResponse,
    summary="Check DICOM series compatibility",
    description="Runs compatibility checks for a registered series on demand.",
)
def check_dicom_compatibility(
    payload: DicomCompatibilityRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> DicomCompatibilityResponse:
    """Return on-demand compatibility notices for a registered series."""
    return DicomCompatibilityResponse(
        seriesId=payload.series_id,
        issues=series_registry.check_compatibility(payload.series_id, workspace_id=workspace_id),
    )


@router.post(
    "/fourD/phases",
    response_model=FourDPhasesResponse,
    summary="Resolve 4D phase manifest",
    description=(
        "Detects phase partitions for a 4D-capable series and returns phase metadata. "
        "For single-series 4D data, this also materializes virtual phase series IDs."
    ),
)
def get_four_d_phases(
    payload: FourDPhasesRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> FourDPhasesResponse:
    """Return the phase list needed by the frontend 4D timeline."""
    series_registry.ensure_four_d_phase_series(payload.series_id, workspace_id=workspace_id)
    return four_d_service.get_four_d_phases(
        payload.series_id,
        series_registry.list_all(workspace_id=workspace_id),
        include_preview_images=payload.include_preview_images,
        preview_phase_index=payload.preview_phase_index,
        workspace_id=workspace_id,
    )


@router.get(
    "/fourD/preview",
    summary="Get a 4D phase preview",
    description="Returns a PNG preview for one phase and MPR viewport in a registered 4D series.",
)
def get_four_d_preview(
    seriesId: str,
    phaseIndex: int,
    viewportKey: str,
    workspace_id: str = Depends(get_request_workspace_id),
) -> Response:
    """Return a preview image for a phase selector item."""
    series_registry.ensure_four_d_phase_series(seriesId, workspace_id=workspace_id)
    return Response(
        content=four_d_service.get_four_d_preview_png(
            seriesId,
            series_registry.list_all(workspace_id=workspace_id),
            phase_index=phaseIndex,
            viewport_key=viewportKey,
        ),
        media_type="image/png",
    )


@router.post(
    "/slice-identity",
    response_model=SliceIdentityResponse,
    summary="Verify a key slice against the registered image order",
)
def get_slice_identity(
    payload: SliceIdentityRequest,
    response: Response,
    workspace_id: str = Depends(get_request_workspace_id),
) -> SliceIdentityResponse:
    response.headers["Cache-Control"] = "no-store"
    return resolve_slice_identity(payload, workspace_id)


@router.post(
    "/tags",
    response_model=DicomTagsResponse,
    summary="Read DICOM tags",
    description="Returns formatted DICOM tags for a specific instance index in a registered series.",
)
def get_dicom_tags(
    payload: DicomTagsRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> DicomTagsResponse:
    """Return metadata rows for the DICOM tag viewer."""
    return dicom_tag_service.get_series_tags(payload, workspace_id=workspace_id)


@router.post(
    "/deidentify",
    summary="Create a DICOM series copy with selected metadata fields processed",
    description=(
        "Processes only the selected metadata fields and does not remove information from pixels. "
        "The result is not guaranteed anonymous. "
        "Original files are never overwritten; the ZIP archive is returned to the client "
        "so desktop and web frontends can save it with the same export pipeline."
    ),
    responses={
        200: {
            "content": {"application/zip": {}},
            "description": "A ZIP archive of field-selective DICOM copies.",
        }
    },
)
def deidentify_dicom_series(
    payload: DicomDeidentifyRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> Response:
    """Return a ZIP of field-selective copies; pixels are unchanged."""
    artifact = dicom_deidentify_service.deidentify_series(payload, workspace_id=workspace_id)
    return Response(
        content=artifact.content,
        media_type=artifact.media_type,
        headers=_dicom_artifact_headers(
            artifact_kind=artifact.artifact_kind,
            data_version=artifact.data_version,
            fallback_file_name="dicom-metadata-copy.zip",
            file_name=artifact.file_name,
            modified_count=artifact.modified_count,
            purpose="deidentify",
            series_folder=artifact.series_folder,
        ),
    )


@router.post(
    "/deidentify/jobs",
    response_model=DicomTagModifyJobStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start an asynchronous DICOM de-identification job",
    description=(
        "Creates DICOM copies with the selected metadata fields processed. Pixels are unchanged. "
        "Use the returned statusUrl to poll progress until the ZIP artifact is ready."
    ),
)
def create_deidentify_dicom_series_job(
    payload: DicomDeidentifyRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> DicomTagModifyJobStatusResponse:
    """Start a background DICOM de-identification job."""
    return dicom_deidentify_job_service.create_job(payload, workspace_id=workspace_id)


@router.get(
    "/deidentify/jobs/{job_id}",
    response_model=DicomTagModifyJobStatusResponse,
    summary="Get asynchronous DICOM de-identification job status",
)
def get_deidentify_dicom_series_job(
    job_id: str,
    workspace_id: str = Depends(get_request_workspace_id),
) -> DicomTagModifyJobStatusResponse:
    """Return current status for a background DICOM de-identification job."""
    return dicom_deidentify_job_service.get_status(job_id, workspace_id=workspace_id)


@router.get(
    "/deidentify/jobs/{job_id}/artifact",
    summary="Download asynchronous DICOM de-identification artifact",
    responses={
        200: {
            "content": {"application/zip": {}},
            "description": "The ZIP archive produced by the background de-identification job.",
        }
    },
)
def get_deidentify_dicom_series_job_artifact(
    job_id: str,
    workspace_id: str = Depends(get_request_workspace_id),
) -> FileResponse:
    """Download the artifact produced by a completed background DICOM de-identification job."""
    artifact = dicom_deidentify_job_service.get_completed_artifact(job_id, workspace_id=workspace_id)
    return FileResponse(
        artifact.path,
        media_type=artifact.media_type,
        filename=artifact.file_name,
        headers=_dicom_artifact_headers(
            artifact_kind=artifact.artifact_kind,
            data_version=artifact.data_version,
            fallback_file_name="dicom-metadata-copy.zip",
            file_name=artifact.file_name,
            modified_count=artifact.modified_count,
            purpose="deidentify",
            series_folder=artifact.series_folder,
        ),
    )


@router.post(
    "/modifyTag",
    summary="Create modified DICOM tag download artifact",
    description=(
        "Updates one editable DICOM tag in the current instance or every instance in a registered series. "
        "The source files are never overwritten; the modified DICOM file or ZIP archive is returned to the client "
        "so desktop and web frontends can save it in the user's chosen location."
    ),
    responses={
        200: {
            "content": {
                "application/dicom": {},
                "application/zip": {},
            },
            "description": "A modified DICOM file for current scope, or a ZIP archive for series scope.",
        }
    },
)
def modify_dicom_tag(
    payload: DicomTagModifyRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> Response:
    """Return modified DICOM bytes for the requested tag edit."""
    artifact = dicom_tag_service.modify_series_tag(payload, workspace_id=workspace_id)
    return Response(
        content=artifact.content,
        media_type=artifact.media_type,
        headers=_dicom_tag_artifact_headers(
            artifact_kind=artifact.artifact_kind,
            data_version=artifact.data_version,
            file_name=artifact.file_name,
            keyword=artifact.keyword,
            modified_count=artifact.modified_count,
            series_folder=artifact.series_folder,
            tag=artifact.tag,
            vr=artifact.vr,
        ),
    )


@router.post(
    "/modifyTag/jobs",
    response_model=DicomTagModifyJobStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start an asynchronous DICOM tag edit job",
    description=(
        "Starts a background job that updates one editable DICOM tag in the current instance or every instance "
        "in a registered series. Use the returned statusUrl to poll until the artifact is ready."
    ),
)
def create_modify_dicom_tag_job(
    payload: DicomTagModifyRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> DicomTagModifyJobStatusResponse:
    """Start a background DICOM tag edit job."""
    return dicom_tag_job_service.create_job(payload, workspace_id=workspace_id)


@router.get(
    "/modifyTag/jobs/{job_id}",
    response_model=DicomTagModifyJobStatusResponse,
    summary="Get asynchronous DICOM tag edit job status",
)
def get_modify_dicom_tag_job(
    job_id: str,
    workspace_id: str = Depends(get_request_workspace_id),
) -> DicomTagModifyJobStatusResponse:
    """Return current status for a background DICOM tag edit job."""
    return dicom_tag_job_service.get_status(job_id, workspace_id=workspace_id)


@router.get(
    "/modifyTag/jobs/{job_id}/artifact",
    summary="Download asynchronous DICOM tag edit artifact",
    responses={
        200: {
            "content": {
                "application/dicom": {},
                "application/zip": {},
            },
            "description": "The modified DICOM file or ZIP archive produced by the background job.",
        }
    },
)
def get_modify_dicom_tag_job_artifact(
    job_id: str,
    workspace_id: str = Depends(get_request_workspace_id),
) -> FileResponse:
    """Download the artifact produced by a completed background DICOM tag edit job."""
    artifact = dicom_tag_job_service.get_completed_artifact(job_id, workspace_id=workspace_id)
    return FileResponse(
        artifact.path,
        media_type=artifact.media_type,
        filename=artifact.file_name,
        headers=_dicom_tag_artifact_headers(
            artifact_kind=artifact.artifact_kind,
            data_version=artifact.data_version,
            file_name=artifact.file_name,
            keyword=artifact.keyword,
            modified_count=artifact.modified_count,
            series_folder=artifact.series_folder,
            tag=artifact.tag,
            vr=artifact.vr,
        ),
    )
