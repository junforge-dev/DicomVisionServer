"""Report actual VTK diagnostics without importing VTK in a process-only host."""

from threading import Lock

from app.core.logging import get_logger

logger = get_logger(__name__)
_local_lock = Lock()
_local_ready = False


def report_vtk_diagnostics(diagnostics: dict[str, object], *, process_mode: bool) -> None:
    logger.info(
        (
            "VTK render diagnostics process_mode=%s vtk=%s python=%s platform=%s "
            "opengl_vendor=%s opengl_renderer=%s opengl_version=%s mapper_mode=%s software_renderer=%s error=%s"
        ),
        process_mode,
        diagnostics.get("vtk"),
        diagnostics.get("python"),
        diagnostics.get("platform"),
        diagnostics.get("opengl_vendor"),
        diagnostics.get("opengl_renderer"),
        diagnostics.get("opengl_version"),
        diagnostics.get("mapper_mode"),
        diagnostics.get("software_renderer"),
        diagnostics.get("error"),
    )
    logger.debug("VTK OpenGL capabilities:\n%s", diagnostics.get("capabilities", ""))


def initialize_rendering() -> None:
    from app.services.volume_rendering.diagnostics import collect_vtk_render_diagnostics
    from app.services.volume_rendering.gpu_render_process import start_gpu_render_process_if_enabled
    from app.services.volume_rendering.vtk_threading import call_local_vtk

    diagnostics = start_gpu_render_process_if_enabled()
    if diagnostics is not None:
        report_vtk_diagnostics(diagnostics, process_mode=True)
    else:
        # The startup probe itself opens a Cocoa context, even when offscreen.
        report_vtk_diagnostics(call_local_vtk(collect_vtk_render_diagnostics), process_mode=False)


def ensure_local_diagnostics() -> None:
    """Probe a deferred in-process renderer once, outside the event loop."""
    global _local_ready
    with _local_lock:
        if not _local_ready:
            try:
                initialize_rendering()
            except Exception as exc:
                logger.error("failed to initialize VTK render diagnostics error_type=%s", type(exc).__name__)
            else:
                _local_ready = True
