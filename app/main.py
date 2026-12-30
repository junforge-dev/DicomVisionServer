import asyncio
from contextlib import asynccontextmanager

import socketio
from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.types import Message, Receive, Scope, Send
from app.api.local_ai_access import start_local_ai, revoke_local_ai
from app.api.routes.local_ai import router as local_ai_router
from app.api.routes.segmentation import router as segmentation_router

from app.api.routes.dicom import router as dicom_router
from app.api.routes.dicom_seg import router as dicom_seg_router
from app.api.routes.health import router as health_router
from app.api.routes.pacs import router as pacs_router
from app.api.routes.view import router as view_router
from app.api.routes.workspace import router as workspace_router
from app.api.workspace import WorkspaceLeaseMiddleware
from app.services.workspace_activity import workspace_activity_service
from app.core.config import VIEWER_PING_TIMEOUT, get_settings
from app.core.logging import get_logger, setup_logging
from app.core.origins import configure_browser_origins
from app.sockets.handlers import register_socket_handlers

setup_logging()
logger = get_logger(__name__)
settings = get_settings()


@asynccontextmanager
async def application_lifespan(_app: FastAPI):
    start_local_ai(_app, settings)
    from app.services.local_ai.jobs import LocalAiJobService
    _app.state.local_ai_jobs = LocalAiJobService(_app)
    from app.services.volume_rendering.gpu_render_process import shutdown_gpu_render_process
    from app.services.volume_rendering.startup import initialize_rendering

    if settings.defer_desktop_vtk:
        logger.info("VTK render diagnostics deferred until the first 3D frame")
    else:
        try:
            initialize_rendering()
        except Exception as exc:
            logger.error("failed to initialize VTK render diagnostics error_type=%s", type(exc).__name__)
    logger.info(
        (
            "3D transport configuration transport=%s codec=%s bitrate_bps=%s fps=%s "
            "initial_burst_frames=%s"
        ),
        settings.normalized_three_d_transport,
        settings.normalized_webrtc_video_codec,
        settings.normalized_webrtc_video_bitrate_bps,
        settings.normalized_webrtc_video_fps,
        settings.normalized_webrtc_initial_burst_frames,
    )
    stop = asyncio.Event()
    worker = asyncio.create_task(workspace_activity_service.reap(stop, settings.web_workspace_idle_seconds))
    try:
        yield
    finally:
        stop.set()
        await worker
        revoke_local_ai(_app)
        await run_in_threadpool(_app.state.local_ai_jobs.shutdown)
        from app.services.segmentation.sampling import mask_sampling
        from app.services.segmentation.statistics import mask_statistics
        await run_in_threadpool(mask_statistics.close)
        mask_sampling.clear()
        await run_in_threadpool(shutdown_gpu_render_process)


fastapi_app = FastAPI(
    title=settings.app_name,
    version="3.6.1",
    docs_url="/docs" if settings.api_docs_enabled else None,
    redoc_url="/redoc" if settings.api_docs_enabled else None,
    openapi_url="/openapi.json" if settings.api_docs_enabled else None,
    lifespan=application_lifespan,
)

fastapi_app.add_middleware(WorkspaceLeaseMiddleware)
socket_origins = configure_browser_origins(
    fastapi_app, settings,
    expose_headers=[
        "Content-Disposition",
        "X-DicomVision-Artifact-Kind",
        "X-DicomVision-File-Name",
        "X-DicomVision-Keyword",
        "X-DicomVision-Modified-Count",
        "X-DicomVision-Png-Guides",
        "X-DicomVision-Export-Frame-Id",
        "X-DicomVision-Registration-Checked",
        "X-DicomVision-PET-Display-Checked",
        "X-DicomVision-Local-Display-Checked",
        "X-DicomVision-Data-Version",
        "X-DicomVision-Slice-Index",
        "X-DicomVision-Series-Folder",
        "X-DicomVision-Tag",
        "X-DicomVision-VR",
    ],
)

fastapi_app.include_router(health_router)
fastapi_app.include_router(dicom_router, prefix="/api/v1")
fastapi_app.include_router(dicom_seg_router, prefix="/api/v1")
fastapi_app.include_router(pacs_router, prefix="/api/v1")
fastapi_app.include_router(view_router, prefix="/api/v1")
fastapi_app.include_router(workspace_router, prefix="/api/v1")
fastapi_app.include_router(local_ai_router, prefix="/api/v1")
fastapi_app.include_router(segmentation_router, prefix="/api/v1")

sio = socketio.AsyncServer(
    async_mode="asgi",
    ping_timeout=VIEWER_PING_TIMEOUT,
    cors_allowed_origins=socket_origins,
)
register_socket_handlers(sio)
logger.info("application initialized env=%s port=%s", settings.app_env, settings.app_port)

_viewer = socketio.ASGIApp(
    socketio_server=sio,
    other_asgi_app=fastapi_app,
    socketio_path="/socket.io",
)


async def app(scope: Scope, receive: Receive, send: Send) -> None:
    # The same URL can refer to different workspaces. Cover ordinary HTTP,
    # streaming downloads, errors and Engine.IO polling at the same boundary.
    # Static assets are served separately by the web gateway.
    if scope["type"] != "http":
        await _viewer(scope, receive, send)
        return

    async def private_response(message: Message) -> None:
        if message["type"] == "http.response.start":
            MutableHeaders(scope=message)["Cache-Control"] = "no-store"
        await send(message)

    await _viewer(scope, receive, private_response)
