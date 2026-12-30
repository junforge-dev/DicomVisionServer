"""Draw exactly once with vtkWindowToImageFilter's capture camera."""

from time import perf_counter

import numpy as np
from PIL import Image
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkRenderingCore import vtkRenderWindow, vtkWindowToImageFilter


def render_rgb(
    window: vtkRenderWindow, capture: vtkWindowToImageFilter
) -> tuple[Image.Image, float, float]:
    """Return the current RGB frame and the drawing and readback times in ms."""
    # The filter draws with its own camera setup. An explicit Render() before
    # Update() draws twice. Capturing that first draw instead can change the
    # pixels on EGL. Use the filter's draw and time its end without keeping a
    # callback (or the most recent image) alive on a reusable VTK session.
    drawn_at = None

    def record_draw(_window, _event):
        nonlocal drawn_at
        drawn_at = perf_counter()

    tag = window.AddObserver("EndEvent", record_draw)
    try:
        started_at = perf_counter()
        capture.Modified()
        capture.Update()
    finally:
        window.RemoveObserver(tag)
    if drawn_at is None:
        raise RuntimeError("VTK did not render the requested frame")

    image_data = capture.GetOutput()
    width, height, _ = image_data.GetDimensions()
    pixels = vtk_to_numpy(image_data.GetPointData().GetScalars()).reshape(height, width, 3)
    image = Image.fromarray(np.flipud(pixels))
    return image, (drawn_at - started_at) * 1000.0, (perf_counter() - drawn_at) * 1000.0


def voxel_projection(renderer, actor, spacing_xyz: tuple[float, float, float]) -> tuple[float, ...]:
    """Map input (column, row, slice, 1) to the rendered bitmap, before dividing by w.

    VTK uses bottom-left display coordinates and a perspective divide. Use the
    actual viewport aspect (including integer supersampling) and actor transform,
    also for oblique acquisitions and surfaces fitted to a mesh rather than the grid.
    """
    def array(matrix):
        return np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])

    camera = renderer.GetActiveCamera()
    world_to_clip = array(camera.GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), -1.0, 1.0))
    # Both image pipelines use zero model origin. Actor placement carries the patient transform.
    xyzw = world_to_clip @ array(actor.GetMatrix()) @ np.diag((*spacing_xyz, 1.0))
    normalized = np.stack(((xyzw[3] + xyzw[0]) * 0.5, (xyzw[3] - xyzw[1]) * 0.5, xyzw[3]))
    if not np.isfinite(normalized).all() or np.linalg.matrix_rank(normalized) != 3:
        raise ValueError("Invalid VTK camera projection")
    return tuple(float(value) for value in normalized.ravel())
