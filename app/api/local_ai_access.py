"""Host-owned, session-lifetime authorization for local AI only."""
from dataclasses import dataclass, field
from contextlib import contextmanager
from ipaddress import ip_address
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request

from app.core.config import Settings
from app.core.workspace import WORKSPACE_HEADER, normalize_workspace_id
from app.services.local_ai.environment import LocalAiCapabilities, LocalAiConfig
from app.services.workspace_activity import workspace_activity_service


# Covers authorization, host replacement and short worker-admission sections,
# never discovery, probe execution, or process-tree cleanup.
_AUTHORIZATION_LOCK = threading.RLock()


@dataclass(frozen=True)
class LocalAiAccess:
    workspace_id: str
    _state: 'LocalAiState' = field(repr=False, compare=False)
    _config: LocalAiConfig = field(repr=False, compare=False)
    _revision: int = field(repr=False, compare=False)


@dataclass
class LocalAiState:
    capability: str | None = field(repr=False)
    _config: LocalAiConfig = field(repr=False)
    hosts: frozenset[str]
    origins: frozenset[str]
    capabilities: LocalAiCapabilities | None = None
    _revision: int = field(default=0, repr=False)
    _operations: set[threading.Event] = field(default_factory=set, repr=False)

    @property
    def config(self) -> LocalAiConfig:
        return self._config

    @config.setter
    def config(self, config: LocalAiConfig) -> None:
        with _AUTHORIZATION_LOCK:
            self._config = config
            self._revision += 1
            self._invalidate_operations()

    def _invalidate_operations(self) -> None:
        self.capabilities = None
        for cancel in self._operations:
            cancel.set()


@contextmanager
def local_ai_access_guard(app: FastAPI, access: LocalAiAccess):
    """Revalidate the original grant and linearize a short admission/publication."""
    with _AUTHORIZATION_LOCK:
        state = access._state
        if state is not getattr(app.state, 'local_ai', None) or state.capability is None:
            raise HTTPException(403, 'local_ai_access_denied')
        if state.config is not access._config or state._revision != access._revision:
            raise HTTPException(409, 'local_ai_stale_configuration')
        yield state


@contextmanager
def local_ai_operation(app: FastAPI, access: LocalAiAccess, *, cancel=None):
    """Register cancellation before dispatch; unregister only after supervision."""
    if cancel is None:
        cancel = threading.Event()
    with local_ai_access_guard(app, access) as state:
        state._operations.add(cancel)
    try:
        yield cancel
    finally:
        with _AUTHORIZATION_LOCK:
            state._operations.discard(cancel)


def _local_origin(value: str) -> bool:
    try:
        url = urlsplit(value)
        return (url.scheme in {'http', 'https'} and url.hostname in {'localhost', '127.0.0.1', '::1'}
                and not url.username and not url.password and not url.path and not url.query
                and not url.fragment and url.netloc == value.split('://', 1)[1]
                and (url.port is None or 0 < url.port <= 65535))
    except ValueError:
        return False


def start_local_ai(app: FastAPI, settings: Settings) -> LocalAiState:
    configured = settings.local_ai_capability
    token = configured.get_secret_value() if configured else secrets.token_hex(32)
    # Malformed host provisioning disables AI without echoing configuration.
    if not re.fullmatch(r'[a-fA-F0-9]{64}', token):
        token = None
    port = settings.app_port
    hosts = frozenset(f'{host}:{port}' for host in ('localhost', '127.0.0.1', '[::1]'))
    if port == 80:
        hosts |= frozenset(('localhost', '127.0.0.1', '[::1]'))
    origins = frozenset(value for value in settings.local_ai_allowed_origins if _local_origin(value))
    if settings.local_ai_allow_null_origin:
        origins |= {'null'}
    state = LocalAiState(token, LocalAiConfig(
        python_path=Path(settings.local_ai_python_path) if settings.local_ai_python_path else None,
        weights_path=Path(settings.local_ai_weights_path) if settings.local_ai_weights_path else None,
        generation=secrets.randbits(52), timeout_seconds=settings.local_ai_timeout_seconds,
        probe_timeout_seconds=settings.local_ai_probe_timeout_seconds,
    ), hosts, origins)
    with _AUTHORIZATION_LOCK:
        revoke_local_ai(app)
        app.state.local_ai = state
    return state


def revoke_local_ai(app: FastAPI) -> None:
    with _AUTHORIZATION_LOCK:
        state = getattr(app.state, 'local_ai', None)
        if state is not None:
            state.capability = None
            state._invalidate_operations()


def require_local_ai_access(request: Request) -> LocalAiAccess:
    with _AUTHORIZATION_LOCK:
        return _authorize_local_ai(request)


def _authorize_local_ai(request: Request) -> LocalAiAccess:
    def deny():
        raise HTTPException(403, 'local_ai_access_denied')

    state = getattr(request.app.state, 'local_ai', None)
    if state is None or state.capability is None:
        deny()
    try:
        if request.client is None or not ip_address(request.client.host).is_loopback:
            deny()
    except ValueError:
        deny()
    names = [name.decode('latin1').lower() for name, _ in request.scope['headers']]
    if any(name == 'forwarded' or name.startswith('x-forwarded-') or name in {'via', 'x-real-ip'} for name in names):
        deny()
    for name in ('host', 'origin', 'x-dicomvision-ai-capability', WORKSPACE_HEADER.lower()):
        if names.count(name) != 1:
            deny()
    if request.headers['host'] not in state.hosts or request.headers['origin'] not in state.origins:
        deny()
    token = request.headers['x-dicomvision-ai-capability']
    if not re.fullmatch(r'[a-fA-F0-9]{64}', token) or not secrets.compare_digest(token, state.capability):
        deny()
    workspace = request.headers[WORKSPACE_HEADER]
    if not workspace or workspace != workspace.strip():
        deny()
    try:
        workspace = normalize_workspace_id(workspace)
    except HTTPException:
        deny()
    access = LocalAiAccess(workspace, state, state.config, state._revision)
    workspace_activity_service.touch(workspace)
    return access
