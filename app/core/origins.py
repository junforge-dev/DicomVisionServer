"""Browser origin restrictions shared by HTTP and Socket.IO."""
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.config import Settings


def _allowed(origin: str | None, scheme: str, host: str, explicit: list[str], *, same_origin: bool) -> bool:
    if origin is None or origin in explicit:
        return True  # Native clients can omit Origin. Explicit entries are exact.
    protocol = {"ws": "http", "wss": "https", "http": "http", "https": "https"}.get(scheme)
    if not same_origin or not protocol or not host:
        return False
    # Use only ASGI's resolved scheme and the actual Host. A trusted proxy
    # must preserve the public authority including non-default ports.
    default_port = ":443" if protocol == "https" else ":80"
    authority = host.lower().removesuffix(default_port)
    if origin.lower() == f"{protocol}://{authority}":
        return True
    # Starscream serializes the WebSocket URL itself as Origin. Only accept
    # that spelling on the corresponding WS upgrade, never for HTTP or polling.
    if scheme not in ("ws", "wss"):
        return False
    expected = f"{scheme}://{authority}"
    if origin.lower() == expected:
        return True
    no_port = ":" not in authority or authority.endswith("]")  # bracketed IPv6
    return no_port and origin.lower() == expected + default_port


def browser_origins(configured: list[str], *, production: bool = False):
    """Use an exact allowlist unless the operator also selected same-origin."""
    same_origin = "same-origin" in configured
    if not same_origin and (not production or "*" in configured):
        return configured, configured
    if "*" in configured:
        raise ValueError("CORS_ORIGINS cannot combine same-origin with a wildcard")
    explicit = [item for item in configured if item != "same-origin"]
    if not configured:
        # Engine.IO treats a raw [] as "disable origin checks". Keep the
        # callable below even for an empty production allowlist.
        logging.getLogger(__name__).warning(
            'CORS_ORIGINS=[] rejects HTTP and Socket.IO requests with Origin in production. '
            'Use ["same-origin"] or list the allowed browser origins to enable Web access.'
        )

    def socket_origin(origin, environ):
        scope = environ.get("asgi.scope", {})
        return _allowed(
            origin, scope.get("scheme", ""), environ.get("HTTP_HOST", ""), explicit, same_origin=same_origin,
        )

    return explicit, socket_origin


class SameOriginGuard:
    """Reject disallowed browser writes before a simple request reaches a route."""
    def __init__(self, app: ASGIApp, origins: list[str], *, allow_same_origin: bool = True) -> None:
        self.app = app
        self.origins = origins
        self.allow_same_origin = allow_same_origin

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            if len(headers.getlist("origin")) > 1 or not _allowed(
                headers.get("origin"), scope["scheme"], headers.get("host", ""),
                self.origins, same_origin=self.allow_same_origin,
            ):
                await PlainTextResponse("Origin not allowed", status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def configure_browser_origins(app: FastAPI, settings: Settings, *, expose_headers: list[str]):
    """Install the HTTP checks and return the matching Socket.IO policy."""
    explicit, socket_origins = browser_origins(settings.cors_origins, production=settings.is_production)
    app.add_middleware(
        CORSMiddleware, allow_origins=explicit, allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"], expose_headers=expose_headers,
    )
    if callable(socket_origins):
        app.add_middleware(
            SameOriginGuard, origins=explicit, allow_same_origin="same-origin" in settings.cors_origins,
        )
    return socket_origins
