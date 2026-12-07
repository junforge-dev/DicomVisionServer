from fastapi import APIRouter, Depends

from app.api.routes.frame_indices import router as frame_indices_router
from app.api.workspace import get_request_workspace_id
from app.schemas.workspace import SourceIdentitiesRequest, SourceIdentitiesResponse
from app.services.source_identities import identify_sources
from app.services.workspace_activity import workspace_activity_service

router = APIRouter(prefix="/workspace", tags=["workspace"])
router.include_router(frame_indices_router)


@router.post("/source-identities", summary="Fingerprint explicitly selected registered image series")
def source_identities(
    payload: SourceIdentitiesRequest,
    workspace_id: str = Depends(get_request_workspace_id),
) -> SourceIdentitiesResponse:
    return identify_sources(workspace_id, payload.series_ids)


@router.get("/stats", summary="Get current anonymous workspace stats")
def get_workspace_stats(
    workspace_id: str = Depends(get_request_workspace_id),
) -> dict[str, object]:
    return workspace_activity_service.stats(workspace_id)


@router.post("/release", summary="Release current anonymous workspace resources")
def release_workspace(
    workspace_id: str = Depends(get_request_workspace_id),
) -> dict[str, object]:
    return workspace_activity_service.release(workspace_id)
