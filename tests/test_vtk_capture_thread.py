"""Synchronous ASGI requests may reach VTK from an AnyIO worker on macOS."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event, current_thread, main_thread
from types import SimpleNamespace

import anyio
import httpx
import pytest

from app.main import fastapi_app
from app.services.viewer_service import viewer_service
from app.services.volume_rendering import vtk_threading
from app.services.volume_rendering.vtk_surface_renderer import VtkSurfaceRenderer
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer


@pytest.mark.parametrize("factory", [VtkVolumeRenderer, VtkSurfaceRenderer])
def test_only_vtk_is_dispatched_from_sync_exports_to_the_main_loop(monkeypatch, factory):
    monkeypatch.setattr(vtk_threading, "vtk_requires_main_thread", lambda: True)
    renderer = factory(use_process=False)
    assert renderer._executor is None
    reached = Event()
    finish = Event()
    threads = []

    def callback(kind):
        def perform(*args):
            threads.append((kind, current_thread() is main_thread()))
            return b"synthetic"
        return perform

    monkeypatch.setattr(renderer, "_render_in_executor", callback("render"))
    monkeypatch.setattr(renderer, "_apply_trackball_camera_delta_in_executor", callback("rotate"))
    monkeypatch.setattr(renderer, "_drop_session_in_executor", callback("release"))

    def export(view_id, fmt, **kwargs):
        assert current_thread() is not main_thread()
        assert renderer.render(None) == b"synthetic"
        assert renderer.apply_trackball_camera_delta(None, delta_x_pixels=1, delta_y_pixels=2) == b"synthetic"
        renderer.drop_session(view_id)
        # The event loop must be able to run while packing is in progress.
        reached.set()
        assert finish.wait(4)
        return SimpleNamespace(file_bytes=b"data", file_name="sc.dcm", media_type="application/dicom", extra_headers={})

    monkeypatch.setattr(viewer_service, "export_view_by_id", export)

    async def check():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=fastapi_app), base_url="http://127.0.0.1"
        ) as http:
            task = asyncio.create_task(http.post(
                "/api/v1/view/export", json={"viewId": "case", "exportFormat": "dicom"},
            ))
            try:
                async with asyncio.timeout(3):
                    while not reached.is_set() and not task.done():
                        await asyncio.sleep(.005)
                    assert (await http.get("/health")).status_code == 200
            finally:
                finish.set()
            response = await task
            assert response.status_code == 200 and response.content == b"data"

    asyncio.run(check())
    assert threads == [("render", True), ("rotate", True), ("release", True)]


def test_native_render_without_main_loop_never_touches_vtk(monkeypatch):
    monkeypatch.setattr(vtk_threading, "vtk_requires_main_thread", lambda: True)
    renderer = VtkVolumeRenderer(use_process=False)
    calls = []
    monkeypatch.setattr(renderer, "_render_in_executor", lambda *_: calls.append(current_thread()))
    with ThreadPoolExecutor(max_workers=1) as worker:
        with pytest.raises(RuntimeError):
            worker.submit(renderer.render, None).result(timeout=3)
    assert not calls
    renderer.render(None)
    assert calls == [main_thread()]


def test_worker_owned_event_loop_cannot_enter_native_vtk(monkeypatch):
    monkeypatch.setattr(vtk_threading, "vtk_requires_main_thread", lambda: True)
    calls = []

    async def check():
        await anyio.to_thread.run_sync(vtk_threading.call_local_vtk, calls.append, "called")

    with ThreadPoolExecutor(max_workers=1) as worker:
        with pytest.raises(RuntimeError, match="main-thread event loop"):
            worker.submit(asyncio.run, check()).result(timeout=3)
    assert not calls


def test_startup_probe_never_creates_a_cocoa_window_off_main(monkeypatch):
    from app.services.volume_rendering import diagnostics, gpu_render_process, startup

    probes = []
    monkeypatch.setattr(vtk_threading, "vtk_requires_main_thread", lambda: True)
    monkeypatch.setattr(gpu_render_process, "start_gpu_render_process_if_enabled", lambda: None)
    monkeypatch.setattr(diagnostics, "collect_vtk_render_diagnostics", lambda: probes.append(current_thread()) or {})

    # A server hosted on a non-main event loop has no Cocoa context. Fail
    # before touching VTK so the lifespan can report it and still serve 2D.
    with ThreadPoolExecutor(max_workers=1) as worker:
        with pytest.raises(RuntimeError):
            worker.submit(startup.initialize_rendering).result(timeout=3)
    assert not probes

    # A worker owned by the main event loop can dispatch the same probe there.
    async def check():
        await anyio.to_thread.run_sync(startup.initialize_rendering)

    asyncio.run(check())
    startup.initialize_rendering()
    assert probes == [main_thread(), main_thread()]
