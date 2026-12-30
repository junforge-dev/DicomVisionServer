"""HTTP and Socket.IO policies for a browser deployment behind the same gateway."""

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.origins import SameOriginGuard, browser_origins


def test_web_profile_requests_same_origin_without_changing_existing_settings(monkeypatch):
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    monkeypatch.delenv("APP_ENV", raising=False)
    profile = Path(__file__).resolve().parents[1] / ".env.web.production"
    assert Settings(_env_file=profile).cors_origins == ["same-origin"]
    assert Settings(_env_file=None).cors_origins == ["*"]
    for existing in (["*"], [], ["http://127.0.0.1:8143"]):
        assert browser_origins(existing) == (existing, existing)
    with pytest.raises(ValueError):
        browser_origins(["same-origin", "*"])


@pytest.mark.parametrize("env", ["prod", "production", "PrOdUcTiOn"])
def test_production_defaults_to_same_origin_even_when_bound_to_loopback(monkeypatch, env):
    monkeypatch.setenv("APP_ENV", env)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    settings = Settings(APP_HOST="127.0.0.1", _env_file=None)
    assert settings.cors_origins == ["same-origin"]
    assert "cors_origins" not in settings.model_fields_set


def test_dotenv_default_respects_environment_precedence_and_isolation(monkeypatch, tmp_path):
    import desktop_entry

    for key in ("APP_ENV", "APP_HOST", "CORS_ORIGINS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("APP_ENV=production\nAPP_HOST=127.0.0.1\n")
    desktop = Settings(LOCAL_AI_ALLOW_NULL_ORIGIN=True)
    desktop_entry._configure_desktop_origins(desktop)
    assert desktop.cors_origins == ["same-origin", "null"]
    assert Settings().cors_origins == ["same-origin"]
    monkeypatch.setenv("APP_ENV", "development")
    assert Settings().cors_origins == ["*"]
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("CORS_ORIGINS", "[]")
    assert Settings().cors_origins == []
    assert desktop.cors_origins == ["same-origin", "null"]


@pytest.mark.parametrize("host, allow_file_origin", [
    ("127.0.0.1", True), ("::1", True), ("0.0.0.0", False), ("::", False),
    ("192.0.2.1", False), ("127.0.0.1.example", False),
])
def test_embedded_entry_only_accepts_file_origin_on_loopback(monkeypatch, host, allow_file_origin):
    import desktop_entry

    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    settings = Settings(APP_ENV="production", APP_HOST=host, LOCAL_AI_ALLOW_NULL_ORIGIN=True, _env_file=None)
    assert settings.cors_origins == ["same-origin"]
    desktop_entry._configure_desktop_origins(settings)
    explicit, check = browser_origins(settings.cors_origins)
    assert explicit == (["null"] if allow_file_origin else [])
    scope = {"asgi.scope": {"scheme": "ws"}, "HTTP_HOST": "127.0.0.1:8111"}
    assert check("null", scope) is allow_file_origin
    assert check("http://127.0.0.1:8112", scope) is False
    assert check("http://127.0.0.1:8111", scope) is True
    assert check(None, scope) is True


def test_desktop_entry_without_packaged_file_opt_in_still_rejects_null(monkeypatch):
    import desktop_entry

    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    monkeypatch.delenv("LOCAL_AI_ALLOW_NULL_ORIGIN", raising=False)
    settings = Settings(APP_ENV="production", APP_HOST="127.0.0.1", _env_file=None)
    desktop_entry._configure_desktop_origins(settings)
    assert settings.cors_origins == ["same-origin"]


@pytest.mark.parametrize("configured", [
    ["*"], [], ["same-origin"], ["http://127.0.0.1:8112"], ["same-origin", "http://127.0.0.1:8112"],
])
def test_configured_origin_policy_takes_precedence_in_both_entrypoints(monkeypatch, tmp_path, configured):
    import desktop_entry

    profile = tmp_path / ".env"
    profile.write_text(f"APP_ENV=production\nAPP_HOST=127.0.0.1\nCORS_ORIGINS={json.dumps(configured)}\n")
    for key in ("APP_ENV", "APP_HOST", "CORS_ORIGINS"):
        monkeypatch.delenv(key, raising=False)
    for override in (None, ["same-origin", "https://127.0.0.1:8443"]):
        if override:
            monkeypatch.setenv("CORS_ORIGINS", json.dumps(override))
        settings = Settings(LOCAL_AI_ALLOW_NULL_ORIGIN=True, _env_file=profile)
        assert settings.cors_origins == (override or configured)
        desktop_entry._configure_desktop_origins(settings)
        assert settings.cors_origins == (override or configured)


def test_development_standalone_and_desktop_defaults_keep_local_workflows(monkeypatch):
    import desktop_entry

    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    settings = Settings(APP_ENV="development", APP_HOST="127.0.0.1", _env_file=None)
    desktop_entry._configure_desktop_origins(settings)
    assert settings.cors_origins == ["*"]


@pytest.mark.parametrize("scheme, host, origin, allowed", [
    ("ws", "127.0.0.1:8123", "http://127.0.0.1:8123", True),
    ("ws", "127.0.0.1:8123", "ws://127.0.0.1:8123", True),
    ("wss", "127.0.0.1:8443", "wss://127.0.0.1:8443", True),
    ("ws", "127.0.0.1:80", "ws://127.0.0.1", True),
    ("wss", "127.0.0.1", "wss://127.0.0.1:443", True),
    ("wss", "[::1]:443", "wss://[::1]:443", True),
    ("ws", "[::1]", "ws://[::1]:80", True),
    ("ws", "127.0.0.1:8123", "ws://127.0.0.1:8124", False),
    ("ws", "127.0.0.1:8123", "wss://127.0.0.1:8123", False),
    ("wss", "127.0.0.1:8443", "ws://127.0.0.1:8443", False),
    ("http", "127.0.0.1:8123", "ws://127.0.0.1:8123", False),
    ("ws", "127.0.0.1:8123", "ws://localhost:8123", False),
    ("ws", "127.0.0.1:8123", "ws://127.0.0.1:8123:80", False),
    ("ws", "127.0.0.1:8123", "ws://127.0.0.1:8123/", False),
    ("wss", "127.0.0.1:8443", "https://127.0.0.1:8443", True),
    ("https", "127.0.0.1:443", "https://127.0.0.1", True),
    ("http", "127.0.0.1:80", "http://127.0.0.1", True),
    ("ws", "127.0.0.1:8123", "https://127.0.0.1:8123", False),
    ("wss", "127.0.0.1:8443", "http://127.0.0.1:8443", False),
    ("ws", "127.0.0.1:8123", "http://127.0.0.1:8124", False),
    ("ws", "127.0.0.1:8123", "null", False),
    ("ws", "127.0.0.1:8123", "https://127.0.0.1:8443", True),
    ("ws", "127.0.0.1:8123", None, True),
])
def test_socket_origins_use_resolved_protocol_host_and_port(scheme, host, origin, allowed):
    explicit, check_origin = browser_origins(["same-origin", "https://127.0.0.1:8443"])
    assert explicit == ["https://127.0.0.1:8443"]
    environ = {"asgi.scope": {"scheme": scheme}, "HTTP_HOST": host,
               "HTTP_X_FORWARDED_HOST": "127.0.0.1:8124", "HTTP_X_FORWARDED_PROTO": "https"}
    assert check_origin(origin, environ) is allowed


def test_opted_in_http_rejects_disallowed_browser_requests_before_route_execution():
    app = FastAPI()
    accepted = []

    @app.post("/save")
    def save():
        accepted.append(True)
        return {"saved": True}

    app.add_middleware(SameOriginGuard, origins=["http://127.0.0.1:8222"])
    with TestClient(app, base_url="http://127.0.0.1:8111") as client:
        for origin in ("null", "http://127.0.0.1:8223", "https://127.0.0.1:8111"):
            assert client.post("/save", headers={"Origin": origin}).status_code == 403
        assert not accepted
        for origin in ("http://127.0.0.1:8111", "http://127.0.0.1:8222"):
            assert client.post("/save", headers={"Origin": origin}).status_code == 200
        assert client.post("/save").status_code == 200
        assert len(accepted) == 3


@pytest.mark.parametrize("environment", ["production", "prod"])
@pytest.mark.parametrize("configured", [[], ["https://127.0.0.1:8443"], ["null"]])
def test_production_list_checks_http_before_side_effects_and_matches_the_socket(
    environment, configured, caplog,
):
    from app.core.origins import configure_browser_origins

    settings = Settings(APP_ENV=environment, CORS_ORIGINS=configured, _env_file=None)
    app = FastAPI()
    writes = []

    @app.post("/save")
    def save():
        writes.append(True)
        return {"ok": True}

    check_socket = configure_browser_origins(app, settings, expose_headers=["X-Test"])
    assert callable(check_socket)
    if not configured:
        assert "CORS_ORIGINS=[]" in caplog.text and "same-origin" in caplog.text
    host = "127.0.0.1:8123"
    environ = {"HTTP_HOST": host, "HTTP_X_FORWARDED_HOST": "127.0.0.1:8443", "asgi.scope": {"scheme": "ws"}}
    with TestClient(app, base_url=f"http://{host}") as client:
        for source in [None, "null", f"http://{host}", "http://127.0.0.1:8443", "https://127.0.0.1:8443"]:
            accepted = source is None or source in configured
            assert check_socket(source, environ) is accepted
            before = len(writes)
            headers = {} if source is None else {"Origin": source}
            res = client.post("/save", headers=headers, files={"file": ("synthetic.txt", b"test")})
            assert res.status_code == (200 if accepted else 403)
            assert len(writes) == before + int(accepted)
            if source is not None:
                preflight = client.options("/save", headers={**headers, "Access-Control-Request-Method": "POST"})
                assert preflight.status_code == (200 if accepted else 403)
                assert preflight.headers.get("access-control-allow-origin") == (source if accepted else None)
        assert client.post("/save", headers=[("Origin", "null"), ("Origin", "null")]).status_code == 403


def test_wildcard_and_explicit_development_policies_keep_library_defaults():
    from app.core.origins import configure_browser_origins

    for env, configured in (("prod", ["*"]), ("development", []), ("development", ["http://127.0.0.1"])):
        settings = Settings(APP_ENV=env, CORS_ORIGINS=configured, _env_file=None)
        app = FastAPI()
        assert configure_browser_origins(app, settings, expose_headers=[]) == configured
        assert not any(middleware.cls is SameOriginGuard for middleware in app.user_middleware)
