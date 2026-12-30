"""Desktop cold starts must not load the renderer in the HTTP process."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, get_ident
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("transport", ["webp", "webrtc"])
def test_packaged_loopback_startup_defers_renderer_and_unused_codecs(tmp_path, transport):
    # A clean interpreter is essential: the ordinary test session imports VTK.
    script = """
import asyncio
import sys
from types import SimpleNamespace

import desktop_entry
import uvicorn

desktop_entry.sys = SimpleNamespace(argv=["reader"], frozen=True)

def inspect_app(app, **kwargs):
    from app import main
    from app.services.volume_rendering import gpu_render_process as gpu
    from app.services.webrtc_3d_transport import get_webrtc_3d_client_config
    starts = []
    gpu.start_gpu_render_process_if_enabled = lambda: starts.append(True) or {}
    async def exercise():
        async with main.application_lifespan(main.fastapi_app):
            assert kwargs["host"] == "127.0.0.1"
            assert get_webrtc_3d_client_config()["transport"] == sys.argv[1]
    asyncio.run(exercise())
    assert not starts and gpu._gpu_client is None
    assert "vtkmodules" not in sys.modules
    assert ("av" in sys.modules) == ("aiortc" in sys.modules) == (sys.argv[1] == "webrtc")

uvicorn.run = inspect_app
desktop_entry.main()
"""
    env = {
        **os.environ, "APP_HOST": "127.0.0.1", "APP_ENV": "production",
        "DICOMVISION_3D_TRANSPORT": transport, "VTK_RENDER_PROCESS_ENABLED": "true",
        "WEB_UPLOAD_DICOM_ROOT": str(tmp_path / "upload"), "PACS_WADO_CACHE_ROOT": str(tmp_path / "cache"),
    }
    subprocess.run(
        [sys.executable, "-B", "-c", script, transport], check=True, timeout=60,
        cwd=Path(__file__).resolve().parents[1], env=env,
    )


def test_only_packaged_loopback_uses_lazy_desktop_services(monkeypatch):
    import desktop_entry
    import uvicorn
    from app import main  # noqa: F401 - load the ordinary app before replacing settings
    from app.core import config

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    for frozen, host, expected in [(False, "127.0.0.1", False), (True, "0.0.0.0", False), (True, "::1", True)]:
        settings = config.Settings(APP_HOST=host, VTK_RENDER_PROCESS_ENABLED=True)
        monkeypatch.setattr(config, "get_settings", lambda: settings)
        monkeypatch.setattr(desktop_entry, "sys", SimpleNamespace(argv=["reader"], frozen=frozen))
        desktop_entry.main()
        assert settings.defer_desktop_vtk is expected
        assert "_frozen_reader" not in settings.model_dump()


@pytest.fixture
def deferred_gpu(monkeypatch):
    from unittest.mock import Mock
    from app.services.volume_rendering import gpu_render_process as gpu

    monkeypatch.setattr(gpu, "get_settings", lambda: SimpleNamespace(defer_desktop_vtk=True))
    client = gpu.GpuRenderProcessClient(max_shared_memory_bytes=64 * 1024 * 1024)
    links = []

    def pipe(*, duplex):
        assert duplex
        parent, child, worker = Mock(), Mock(), Mock()
        parent.poll.return_value = True
        parent.recv.return_value = {"kind": "ready", "diagnostics": {"vtk": "test"}}
        worker.pid = 42
        worker.is_alive.return_value = True
        def finish(*args, **kwargs):
            worker.is_alive.return_value = False
        worker.terminate.side_effect = finish
        parent.send.side_effect = lambda msg: finish() if msg["command"] == "shutdown" else None
        links.append((parent, child, worker))
        return parent, child

    client._context = SimpleNamespace(Pipe=pipe, Process=lambda **kwargs: links[-1][2])
    try:
        yield client, links
    finally:
        client.close()


def test_concurrent_first_frames_start_once_and_close_does_not_restart(deferred_gpu, monkeypatch):
    from app.services.volume_rendering import startup
    client, links = deferred_gpu
    reports = []
    monkeypatch.setattr(startup, "report_vtk_diagnostics", lambda data, **kw: reports.append(data))
    client.drop_session("unopened")
    assert not links
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(lambda _: client.start(), range(8))) == [{"vtk": "test"}] * 8
    assert reports == [{"vtk": "test"}]
    assert len(links) == 1
    parent, child, worker = links[0]
    worker.start.assert_called_once()
    child.close.assert_called_once()
    client.close()
    parent.close.assert_called_once()
    worker.join.assert_called_once()
    client.drop_session("retired")
    with pytest.raises(RuntimeError, match="closed"):
        client.start()
    assert len(links) == 1


@pytest.mark.parametrize("failure", ["spawn", "eof", "not-ready", "timeout", "shutdown"])
def test_failed_worker_is_reaped_and_next_frame_can_retry(deferred_gpu, monkeypatch, failure):
    from app.services.volume_rendering import gpu_render_process as gpu
    client, links = deferred_gpu
    create = client._context.Process

    def setup(**kwargs):
        worker = create(**kwargs)
        if len(links) == 1:
            parent = links[0][0]
            if failure == "spawn":
                worker.pid = None
                worker.start.side_effect = OSError("launch failed")
            elif failure == "eof":
                parent.recv.side_effect = EOFError()
            elif failure == "not-ready":
                parent.recv.return_value = {"kind": "error"}
            elif failure == "timeout":
                parent.poll.return_value = False
                monkeypatch.setattr(gpu, "perf_counter", iter([0.0, 999.0, 1000.0]).__next__)
            else:
                def wait_for_close(seconds):
                    client._closed.wait(seconds)
                    return False

                parent.poll.side_effect = wait_for_close
        return worker

    client._context.Process = setup
    if failure == "shutdown":
        ready = Event()
        make = client._context.Process
        def starting(**kwargs):
            worker = make(**kwargs)
            worker.start.side_effect = ready.set
            return worker
        client._context.Process = starting
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(client.start)
            assert ready.wait(2)
            client.close()
            with pytest.raises(RuntimeError, match="closed"):
                pending.result(timeout=2)
    else:
        expected = {"spawn": OSError, "eof": EOFError, "not-ready": RuntimeError, "timeout": TimeoutError}
        with pytest.raises(expected[failure]):
            client.start()
    parent, child, worker = links[0]
    assert parent.close.called and child.close.called
    assert worker.join.called is (failure != "spawn")
    assert client.diagnostics is None
    if failure != "shutdown":
        assert client.start() == {"vtk": "test"}
        assert len(links) == 2


def test_deferred_local_diagnostics_retries_and_reports_only_once(monkeypatch):
    from app.services.volume_rendering import startup

    attempts = []
    def initialize():
        attempts.append(True)
        if len(attempts) == 1:
            raise OSError("unavailable")
    monkeypatch.setattr(startup, "_local_ready", False)
    monkeypatch.setattr(startup, "initialize_rendering", initialize)
    startup.ensure_local_diagnostics()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda _: startup.ensure_local_diagnostics(), range(5)))
    assert len(attempts) == 2


def test_closing_a_busy_3d_session_does_not_hold_the_event_loop(monkeypatch):
    from app.api.routes import view

    main = get_ident()
    release = Event()
    entered = Event()
    def close(*args, **kwargs):
        assert get_ident() != main
        entered.set()
        assert release.wait(3)
        return "done"
    monkeypatch.setattr(view, "get_settings", lambda: SimpleNamespace(defer_desktop_vtk=True))
    from app.models.viewer import ViewRecord

    # A changed registration prevents further rendering but must not prevent
    # the owner from releasing the old GPU session off the event loop.
    record = ViewRecord(view_id="gpu", series_id="ct", view_type="3D", workspace_id="test",
                        source_revision=1, pin_source=True)
    monkeypatch.setitem(view.view_registry._view_by_id, record.view_id, record)
    monkeypatch.setattr(view.view_socket_hub, "close_view", lambda *a: None)
    monkeypatch.setattr(view.viewer_service, "close_view_by_id", close)

    async def exercise():
        task = asyncio.create_task(view.close_view(SimpleNamespace(view_id="gpu"), workspace_id="test"))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
        finally:
            release.set()
        assert await task == "done"
    asyncio.run(exercise())
