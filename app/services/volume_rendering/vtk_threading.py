from __future__ import annotations

import sys
from collections.abc import Callable
from threading import current_thread, main_thread

from anyio import from_thread

from app.core.config import get_settings


THREE_D_VIEW_TYPE = "3D"


def vtk_requires_main_thread() -> bool:
    return sys.platform == "darwin"


def should_bypass_vtk_worker_thread() -> bool:
    return vtk_requires_main_thread()


def call_local_vtk[T](operation: Callable[..., T], *args: object) -> T:
    """Run only the Cocoa-dependent work on the host's main thread.

    FastAPI invokes synchronous exports and workspace teardown in AnyIO
    workers. Hand back to their owning event loop before taking any VTK
    session lock. The render subprocess and socket path are already on main.
    """
    if not vtk_requires_main_thread() or current_thread() is main_thread():
        return operation(*args)

    def dispatch() -> T:
        if current_thread() is not main_thread():
            raise RuntimeError("In-process macOS VTK requires a main-thread event loop")
        return operation(*args)

    return from_thread.run_sync(dispatch)


def should_run_3d_view_on_main_thread(view_type: str | None) -> bool:
    return (
        vtk_requires_main_thread()
        and not get_settings().vtk_render_process_enabled
        and view_type == THREE_D_VIEW_TYPE
    )
