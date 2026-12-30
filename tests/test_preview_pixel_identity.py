"""Do not present stale quantitative planes when source addresses are recycled."""
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from app.models.viewer import ViewRecord
from app.services.render_layers.layered_renderer import layered_renderer
from app.services.render_layers.render_context import RenderContext
from app.services.viewer import mpr
from app.services.viewer_service import ViewerService
from app.services.viewport_transformer import AffineTransform


def _context(pixels):
    view = ViewRecord(view_id="test", series_id="series", view_type="Stack", width=8, height=8)
    view.window_width, view.window_center = 255., 127.5
    return RenderContext(view=view, source_pixels=pixels, cached=SimpleNamespace(dataset=None),
                         image_transform=AffineTransform(np.eye(3)), pixel_min=0, pixel_max=255)


@pytest.mark.parametrize("same_buffer", [False, True])
@pytest.mark.parametrize("kind", ["Stack", "AX"])
def test_fast_preview_rechecks_pixels_before_attaching_current_frame_metadata(monkeypatch, same_buffer, kind):
    service = ViewerService()
    # Reproduce allocator reuse without depending on the OS or garbage collector.
    monkeypatch.setattr(mpr, "id", lambda _array: 77, raising=False)
    pixels = np.full((8, 8), 42., np.float32)
    context = _context(pixels)
    context.view.view_type = kind
    preview = service._render_cached_fast_base_image(context)
    assert preview.getpixel((4, 4)) == 42
    if not same_buffer:
        previous = weakref.ref(pixels)
        del context, pixels
        assert previous() is None
        pixels = np.empty((8, 8), dtype=np.float32)
        context = _context(pixels)
        context.view.view_type = kind
    pixels.fill(173.)
    pixels[4, 3] = np.nan
    preview = service._render_cached_fast_base_image(context)
    final = layered_renderer.render(context)
    assert final.getpixel((4, 4)) == 173
    np.testing.assert_array_equal(np.asarray(preview), np.asarray(final))


def test_cached_scalar_does_not_reuse_display_or_cross_workspace():
    service = ViewerService()
    context = _context(np.full((8, 8), 42., np.float32))
    context.view.workspace_id = "ws-one"
    assert service._render_fast_preview(context).getpixel((4, 4)) == 42
    context.view.pseudocolor_preset = "bwinverse"
    assert service._render_fast_preview(context).getpixel((4, 4)) == (213, 213, 213)
    assert len(service._fast_base_pixels_cache) == 1
    context.view.workspace_id = "ws-two"
    assert service._render_fast_preview(context).getpixel((4, 4)) == (213, 213, 213)
    assert len(service._fast_base_pixels_cache) == 2


def test_transformed_pixel_cache_is_bounded_in_bytes(monkeypatch):
    service = ViewerService()
    context = _context(np.zeros((8, 8), np.float32))
    monkeypatch.setattr(mpr, "FAST_BASE_PIXELS_CACHE_MAX_BYTES", 2 * 8 * 8 * 4)
    for i in range(4):
        context.source_pixels.fill(i)
        assert service._render_fast_preview(context).getpixel((4, 4)) == i
    assert len(service._fast_base_pixels_cache) == 2
    context.view.height = 24
    service._render_fast_preview(context)
    assert len(service._fast_base_pixels_cache) == 2
    assert sum(v.nbytes for v in service._fast_base_pixels_cache.values()) == 512
