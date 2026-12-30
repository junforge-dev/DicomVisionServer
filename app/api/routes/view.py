import gzip
import re
from threading import Event
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from app.api.local_ai_disconnect import run_until_disconnect
from app.core.config import get_settings
from app.api.workspace import get_request_workspace_id
from app.schemas.slice import MprLocatorRequest, MprLocatorResponse
from app.services.mpr_locator import request_locator
from app.schemas.ramp import RampRequest, RampResponse, RampSourceRequest, RampSourceResponse, RampReferenceRequest, RampReferenceResponse
from app.schemas.slice import CprExportCheck, CprHistoricalReferenceRequest, CprReferenceRequest, CprRequest, CprSourceRequest, SliceRequest, VolumeRequest
from app.services.cpr_service import check_export_source, document_source, historical_reference, request_cpr, request_reference
from app.services.slice_service import request_slice
from app.services.volume_transfer_service import request_volume
from app.schemas.view import (
    FusionRegistrationArtifactExportRequest,
    FusionRegistrationExportRequest,
    FusionRegistrationExportResponse,
    OperationAcceptedResponse,
    ViewCloseRequest,
    ViewCreateRequest,
    ViewCreateResponse,
    ViewExportRequest,
    ViewMtfAnalyzeRequest,
    ViewMtfAnalyzeResponse,
    ViewQaWaterAnalyzeRequest,
    ViewQaWaterAnalyzeResponse,
    ViewSetSizeRequest,
    ViewSizeAcceptedResponse,
)
from app.sockets.runtime import view_socket_hub
from app.services.view_reanchor import require_current_revision
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service

router = APIRouter(prefix="/view", tags=["view"])


_SLICE_GZIP_MIN = 64 * 1024
_SLICE_GZIP_MAX = 5 * 1024 * 1024
_CONTENT_CODING = re.compile(r"(gzip|identity|\*)(?:\s*;\s*q=(0(?:\.\d{0,3})?|1(?:\.0{0,3})?))?")


def _slice_codings(request: Request) -> tuple[bool, bool]:
    """Return whether to try gzip and whether an identity fallback is allowed."""
    weights = {}
    for field in request.headers.getlist("accept-encoding"):
        for part in field.lower().split(","):
            match = _CONTENT_CODING.fullmatch(part.strip())
            if match:
                key, weight = match.groups()
                weights[key] = min(weights.get(key, 1.0), float(weight or 1))
    # Keep the previous wire representation on ambiguous offers. A wildcard
    # suffices for gzip if the caller explicitly rules out identity.
    identity = weights["identity"] > 0 if "identity" in weights else weights.get("*") != 0
    offer = weights.get("gzip", 0 if identity else weights.get("*", 0))
    return offer > 0 and offer >= weights.get("identity", 0), identity


@router.post("/mpr/locator", response_model=MprLocatorResponse, summary="Project MPR voxels onto the verified volume camera")
def project_mpr_locator(
    payload: MprLocatorRequest,
    response: Response,
    workspace_id: str = Depends(get_request_workspace_id),
) -> MprLocatorResponse:
    response.headers["Cache-Control"] = "no-store"
    return request_locator(viewer_service, payload, workspace_id)


@router.post("/slice", summary="Sample an unwindowed numeric plane")
async def get_numeric_slice(
    request: Request,
    payload: SliceRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> Response:
    try_gzip, allow_identity = _slice_codings(request)
    headers = {"Cache-Control": "no-store", "Vary": "Accept-Encoding"}
    if not (try_gzip or allow_identity):
        return Response(status_code=406, headers=headers)

    def render(cancel: Event) -> Response:
        # The browser may supersede this request while it waits for a worker.
        # A disconnect belongs only to this HTTP request, never to a whole view.
        if cancel.is_set():
            return Response(status_code=204, headers=headers)
        frame = request_slice(viewer_service, payload, workspace_id)
        if cancel.is_set():
            return Response(status_code=204, headers=headers)
        data = frame.http_bytes()
        if cancel.is_set():
            return Response(status_code=204, headers=headers)
        if not allow_identity and len(data) > _SLICE_GZIP_MAX:
            return Response(status_code=406, headers=headers)
        # Limit the extra CPU and temporary allocation to individual planes.
        # A proxy or browser will decode the original slice-v1 byte stream.
        if try_gzip and (not allow_identity or _SLICE_GZIP_MIN <= len(data) <= _SLICE_GZIP_MAX):
            compressed = gzip.compress(data, compresslevel=1, mtime=0)
            if cancel.is_set():
                return Response(status_code=204, headers=headers)
            if not allow_identity or len(compressed) * 10 <= len(data) * 9:
                data = compressed
                headers["Content-Encoding"] = "gzip"
        revision = getattr(frame, "source_revision", None)
        if revision is not None:
            # Do not hold the publication lock while sampling or encoding.
            with view_registry.publication_guard():
                if cancel.is_set():
                    return Response(status_code=204, headers=headers)
                require_current_revision(payload.view_id, workspace_id, revision)
        headers["X-Slice-Frame-Id"] = frame.header.frame_id
        return Response(content=data, media_type="application/vnd.dicomvision.slice-v1", headers=headers)

    return await run_until_disconnect(request, render)


@router.post("/volume", summary="Transfer a bounded KJI volume for Hybrid-Volume local reslicing")
def get_numeric_volume(
    payload: VolumeRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> Response:
    volume = request_volume(viewer_service, payload, workspace_id)
    return Response(
        content=volume.http_bytes(),
        media_type="application/vnd.dicomvision.volume-v1",
        headers={"Cache-Control": "no-store", "X-Volume-Data-Version": volume.header.data_version},
    )


@router.post("/cpr", summary="Sample a curved strip or a perpendicular cross-section")
def get_cpr(payload: CprRequest, workspace_id: str = Depends(get_request_workspace_id)) -> Response:
    frame = request_cpr(viewer_service, payload, workspace_id)
    return Response(content=frame.http_bytes(), media_type="application/vnd.dicomvision.slice-v1",
                    headers={"Cache-Control": "no-store", "X-Slice-Frame-Id": frame.header.frame_id})


@router.post("/cpr/source", summary="Identify the source for a portable CPR path")
def get_cpr_source(payload: CprSourceRequest, workspace_id: str = Depends(get_request_workspace_id)) -> dict:
    return document_source(viewer_service, payload, workspace_id)


@router.post("/cpr/export-check", summary="Check the source headers for declared pixel identity risks")
def check_cpr_export(payload: CprSourceRequest, workspace_id: str = Depends(get_request_workspace_id)) -> CprExportCheck:
    return check_export_source(viewer_service, payload, workspace_id)


@router.post("/cpr/reference", summary="Navigate a thin CPR reference plane independently of the MPR cursor")
def get_cpr_reference(payload: CprReferenceRequest, workspace_id: str = Depends(get_request_workspace_id)) -> Response:
    frame = request_reference(viewer_service, payload, workspace_id)
    return Response(content=frame.http_bytes(), media_type="application/vnd.dicomvision.slice-v1",
                    headers={"Cache-Control": "no-store", "X-Slice-Frame-Id": frame.header.frame_id})


@router.post("/cpr/reference/history", summary="Resample a measured reference in original patient coordinates")
def get_historical_reference(payload: CprHistoricalReferenceRequest, workspace_id: str = Depends(get_request_workspace_id)) -> Response:
    frame = historical_reference(viewer_service, payload, workspace_id)
    return Response(content=frame.http_bytes(), media_type="application/vnd.dicomvision.slice-v1",
                    headers={"Cache-Control": "no-store", "X-Slice-Frame-Id": frame.header.frame_id})


@router.post("/qa/ramp/analyze", response_model=RampResponse, summary="Measure an axis-aligned wire ramp on a source slice")
def analyze_qa_ramp(payload: RampRequest, workspace_id: str = Depends(get_request_workspace_id)) -> RampResponse:
    return viewer_service.analyze_qa_ramp(payload, workspace_id)


@router.post("/qa/ramp/source", response_model=RampSourceResponse, summary="Identify a wire-ramp source without recalculation")
def identify_qa_ramp(payload: RampSourceRequest, workspace_id: str = Depends(get_request_workspace_id)) -> RampSourceResponse:
    return viewer_service.identify_qa_ramp(payload, workspace_id)


@router.post("/qa/ramp/reference", response_model=RampReferenceResponse, summary="Render a verified wire-ramp source for reporting")
def render_qa_ramp_reference(payload: RampReferenceRequest, workspace_id: str = Depends(get_request_workspace_id)) -> RampReferenceResponse:
    return viewer_service.render_qa_ramp_reference(payload, workspace_id)


def _sanitize_attachment_filename(file_name: str) -> str:
    sanitized = file_name.replace("\r\n", "_").replace("\r", "_").replace("\n", "_").strip()
    return sanitized or "dicomvision-export"


def _build_ascii_attachment_fallback(file_name: str) -> str:
    fallback = "".join(
        character if 32 <= ord(character) < 127 and character not in {'"', "\\", ";"} else "_"
        for character in file_name
    ).strip(" ._")
    return fallback or "dicomvision-export"


def _build_attachment_headers(file_name: str) -> dict[str, str]:
    safe_file_name = _sanitize_attachment_filename(file_name)
    ascii_fallback = _build_ascii_attachment_fallback(safe_file_name)
    encoded_file_name = quote(safe_file_name, safe="")
    return {
        "Content-Disposition": f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded_file_name}"
    }


async def _emit_render_after_resize(view_id: str, image_format: str, opening: ViewSetSizeRequest | None) -> None:
    # Freeze the opening recipients before the render queue can yield to
    # a late bind. Later subscribers get their own targeted first frame.
    targets = view_socket_hub.release_initial_resize(opening, rendering=True) if opening is not None else None
    try:
        await view_socket_hub.emit_render_for_view(view_id, image_format=image_format, target_sids=targets)
    except Exception as exc:
        await view_socket_hub.emit_error_for_view(view_id, getattr(exc, "detail", str(exc)))


@router.post(
    "/create",
    response_model=ViewCreateResponse,
    summary="Create a render view",
    description=(
        "Creates a server-side view state for Stack, MPR, 3D volume, or 4D phase rendering. "
        "MPR viewports can share a viewGroupKey so crosshair, window, and MIP state stay synchronized."
    ),
)
def create_view(
    payload: ViewCreateRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> ViewCreateResponse:
    """Create the server-side state object that Socket events will operate on."""
    return view_registry.create(payload, workspace_id=workspace_id)


@router.post(
    "/close",
    response_model=OperationAcceptedResponse,
    summary="Close a render view",
    description="Releases a view, detaches Socket bindings, and drops view-owned resources such as VTK sessions.",
)
async def close_view(
    payload: ViewCloseRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> OperationAcceptedResponse:
    """Close a view and remove any realtime bindings for it."""
    view = view_registry.get_for_close(payload.view_id, workspace_id=workspace_id)
    view_socket_hub.close_view(payload.view_id)
    if get_settings().defer_desktop_vtk and view.view_type == "3D":
        # Session disposal may wait for the first GPU frame or its startup.
        return await run_in_threadpool(viewer_service.close_view_by_id, payload.view_id, workspace_id=workspace_id)
    return viewer_service.close_view_by_id(payload.view_id, workspace_id=workspace_id)


@router.post(
    "/setSize",
    response_model=ViewSizeAcceptedResponse,
    summary="Set viewport size and render",
    description=(
        "Updates the server-side canvas size for a view. The HTTP response only acknowledges the size update; "
        "the rendered image is pushed asynchronously through Socket.IO as image_update."
    ),
)
def set_view_size(
    payload: ViewSetSizeRequest,
    background_tasks: BackgroundTasks,
    workspace_id: str = Depends(get_request_workspace_id),
) -> ViewSizeAcceptedResponse:
    """Resize a view and schedule an image_update for connected clients."""
    view = view_registry.get(payload.view_id, workspace_id=workspace_id)
    opening = payload if view.view_type in {"Stack", "PET"} and not (view.width and view.height) else None
    if opening is not None:
        view_socket_hub.reserve_initial_resize(opening)
    try:
        result = viewer_service.set_view_size(payload, workspace_id=workspace_id)
        background_tasks.add_task(_emit_render_after_resize, payload.view_id, payload.image_format, opening)
    except Exception:
        if opening is not None:
            view_socket_hub.release_initial_resize(opening)
        raise
    return ViewSizeAcceptedResponse(**result.model_dump())


@router.post(
    "/mtf/analyze",
    response_model=ViewMtfAnalyzeResponse,
    summary="Analyze MTF in a viewport ROI",
    description="Maps a frontend ROI into image coordinates and returns MTF metrics, curve points, and frequency units.",
)
def analyze_mtf(
    payload: ViewMtfAnalyzeRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> ViewMtfAnalyzeResponse:
    """Run MTF analysis for an ROI drawn on a 2D viewport."""
    return viewer_service.analyze_mtf(payload, workspace_id=workspace_id)


@router.post(
    "/qa/water/analyze",
    response_model=ViewQaWaterAnalyzeResponse,
    summary="Analyze water phantom QA",
    description="Detects water phantom ROIs in the current 2D view and returns CT value, uniformity, and noise metrics.",
)
def analyze_qa_water(
    payload: ViewQaWaterAnalyzeRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> ViewQaWaterAnalyzeResponse:
    """Run water phantom QA analysis for the active 2D view."""
    return viewer_service.analyze_qa_water(payload, workspace_id=workspace_id)


@router.post(
    "/export",
    summary="Export current view",
    description=(
        "Export a cached lossless legacy PNG still with exportFrameToken (409 if unavailable), "
        "or render the current view, export a numeric snapshot, or produce DICOM SR/GSPS."
    ),
)
def export_view(
    payload: ViewExportRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> Response:
    """Render and package the current view for download/export."""
    exported = viewer_service.export_view_by_id(
        payload.view_id,
        payload.export_format,
        overlays=payload.overlays,
        workspace_id=workspace_id,
        client_snapshot=payload.client_snapshot,
        export_frame_token=payload.export_frame_token,
        expected_frame_id=payload.expected_frame_id,
        png_long_edge=payload.png_long_edge,
        png_guides=payload.png_guides,
    )
    return Response(
        content=exported.file_bytes,
        media_type=exported.media_type,
        headers={**_build_attachment_headers(exported.file_name), **(exported.extra_headers or {})},
    )


@router.post(
    "/fusion/registration/export",
    response_model=FusionRegistrationExportResponse,
    summary="Export PET/CT fusion registration result",
    description="Saves the current PET/CT fusion registration as a derived DICOM series or DicomVision .br sidecar.",
)
def export_fusion_registration(
    payload: FusionRegistrationExportRequest,
    response: Response,
    workspace_id: str = Depends(get_request_workspace_id),
) -> FusionRegistrationExportResponse:
    """Persist the current fusion registration result without overwriting source DICOM files."""
    result = viewer_service.export_fusion_registration(payload, workspace_id=workspace_id)
    if payload.expected_registration is not None:
        response.headers["X-DicomVision-Registration-Checked"] = "1"
    if payload.expected_pet_display is not None:
        response.headers["X-DicomVision-PET-Display-Checked"] = "1"
    if payload.displayed_pet_settings is not None:
        response.headers["X-DicomVision-Local-Display-Checked"] = "1"
    return result


@router.post(
    "/fusion/registration/export/artifact",
    summary="Download PET/CT fusion registration result artifact",
    description="Packages the current PET/CT fusion registration as a downloadable .br file or derived DICOM zip.",
)
def export_fusion_registration_artifact(
    payload: FusionRegistrationArtifactExportRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> Response:
    """Return a browser-downloadable fusion registration artifact."""
    exported = viewer_service.export_fusion_registration_artifact(payload, workspace_id=workspace_id)
    checked = {"X-DicomVision-Registration-Checked": "1"} if payload.expected_registration is not None else {}
    if payload.expected_pet_display is not None:
        checked["X-DicomVision-PET-Display-Checked"] = "1"
    if payload.displayed_pet_settings is not None:
        checked["X-DicomVision-Local-Display-Checked"] = "1"
    return Response(
        content=exported.file_bytes,
        media_type=exported.media_type,
        headers={**_build_attachment_headers(exported.file_name), **(exported.extra_headers or {}), **checked},
    )
