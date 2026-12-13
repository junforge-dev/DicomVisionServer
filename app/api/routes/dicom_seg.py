"""DICOM binary SEG documents use the ordinary viewer workspace."""

from threading import BoundedSemaphore
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.routing import APIRoute

from app.api.workspace import get_request_workspace_id
from app.schemas.dicom_seg import SegDocument, SegExport, SegSlice
from app.services.dicom_seg_document import document, export_document, slice_document

MAX_BODY_BYTES = 8 * 1024**2
_body_slots = BoundedSemaphore(2)


class BoundedExportRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()
        if not self.path.endswith("/export"):
            return handler

        async def read_export(request: Request):
            # Bound chunked JSON as well as declared content before Pydantic parsing.
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    raise HTTPException(
                        413, "SEG edit request exceeds the byte budget."
                    )
                body.extend(chunk)
            request._body = bytes(body)
            return await handler(request)

        async def bounded(request: Request):
            if not _body_slots.acquire(blocking=False):
                raise HTTPException(429, "The SEG exporter is busy; retry shortly.")
            try:
                return await read_export(request)
            finally:
                _body_slots.release()

        return bounded


router = APIRouter(prefix="/dicom/seg", tags=["dicom"], route_class=BoundedExportRoute)
Workspace = Annotated[str, Depends(get_request_workspace_id)]
InstanceIndex = Annotated[int, Query(ge=0)]
Revision = Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")]


@router.get("/{seriesId}/open", response_model=SegDocument)
def open_seg(
    seriesId: str,
    workspace: Workspace,
    response: Response,
    instanceIndex: InstanceIndex = 0,
):
    response.headers["Cache-Control"] = "no-store"
    with document(workspace, seriesId, instanceIndex) as data:
        return data.description


@router.get("/{seriesId}/slice", response_model=SegSlice)
def slice_seg(
    seriesId: str,
    workspace: Workspace,
    response: Response,
    sliceIndex: Annotated[int, Query(ge=0)],
    revision: Revision,
    instanceIndex: InstanceIndex = 0,
):
    response.headers["Cache-Control"] = "no-store"
    with document(workspace, seriesId, instanceIndex, revision) as data:
        return slice_document(data, sliceIndex)


@router.post(
    "/{seriesId}/export",
    response_class=Response,
    responses={
        200: {
            "content": {
                "application/dicom": {"schema": {"type": "string", "format": "binary"}}
            }
        }
    },
)
def export_seg(
    seriesId: str, workspace: Workspace, payload: SegExport, request: Request
):
    with document(workspace, seriesId, payload.instanceIndex, payload.revision) as data:
        result = export_document(data, payload, software_version=request.app.version)
    return Response(
        result,
        media_type="application/dicom",
        headers={
            "Content-Disposition": 'attachment; filename="segmentation.dcm"',
            "Cache-Control": "no-store",
        },
    )
