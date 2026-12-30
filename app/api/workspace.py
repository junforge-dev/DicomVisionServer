from __future__ import annotations

from typing import Annotated

from fastapi import Header, HTTPException, Query, Request
from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.workspace import WORKSPACE_HEADER, WORKSPACE_QUERY_PARAM, normalize_workspace_id
from app.services.workspace_activity import workspace_activity_service


RegistrationHeader = Annotated[str | None, Header(alias="X-DicomVision-Registration",
    description="Viewer ID, increasing request number and last applied registrationRevision (initially 0), colon-separated.")]


def get_request_workspace_id(
    header_workspace_id: Annotated[str | None, Header(alias=WORKSPACE_HEADER)] = None,
    query_workspace_id: Annotated[str | None, Query(alias=WORKSPACE_QUERY_PARAM)] = None,
) -> str:
    # The query fallback exists for image/preview URLs rendered by <img>, where
    # browsers cannot attach custom headers.
    workspace_id = normalize_workspace_id(header_workspace_id or query_workspace_id)
    workspace_activity_service.touch(workspace_id)
    return workspace_id


class WorkspaceLeaseMiddleware:
    """Protect uploads before multipart parsing, streaming exports and background response work."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (scope["type"] != "http" or scope["method"] == "OPTIONS"
                or not scope["path"].removeprefix(scope.get("root_path", "")).startswith("/api/v1/")):
            return await self.app(scope, receive, send)
        request = Request(scope)
        ids = request.headers.getlist(WORKSPACE_HEADER)
        header = ids[0] if ids else None
        candidate = header or request.query_params.get(WORKSPACE_QUERY_PARAM)
        try:
            key = normalize_workspace_id(candidate)
        except HTTPException:
            # Keep endpoint-specific validation and the pre-authorization boundary intact.
            return await self.app(scope, receive, send)
        if not ids and scope["method"] in {"GET", "HEAD"}:
            session = None
        else:
            session = (ids == [key] and request.headers.getlist("X-DicomVision-Workspace-Lifetime") == ["session"])
        async with workspace_activity_service.http_request(key, session=session):
            await self.app(scope, receive, send)
