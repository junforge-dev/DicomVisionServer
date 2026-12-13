import numpy as np
from isotome_core.dicom_loader import DicomLoader
from isotome_core.model import WindowLevel

from app.services.mr_display import active_voi_function

from app.services.pseudocolor import DEFAULT_PSEUDOCOLOR_PRESET, apply_pseudocolor
from app.services.render_layers.render_context import RenderContext


class BaseImageLayer:
    name = "base_image"

    @staticmethod
    def window_bounds(context: RenderContext) -> tuple[float, float]:
        pixels = context.source_pixels
        if pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
            return (0.0, 255.0)
        ww = context.view.window_width or (context.cached.window_width if context.cached is not None else None)
        wl = context.view.window_center if context.view.window_center is not None else (context.cached.window_center if context.cached is not None else None)
        if ww is not None and ww > 0 and wl is not None:
            return (float(wl - ww / 2.0), float(wl + ww / 2.0))
        return (float(context.pixel_min), float(context.pixel_max))

    @staticmethod
    def is_monochrome1(context: RenderContext) -> bool:
        dataset = context.cached.dataset if context.cached is not None else None
        return str(getattr(dataset, "PhotometricInterpretation", "") or "").upper() == "MONOCHROME1"

    @classmethod
    def scalar_padding(cls, context: RenderContext) -> float:
        if context.voi_lut is not None:
            # Neither LUT endpoint is guaranteed to be black.
            return np.nan
        lower, upper = cls.window_bounds(context)
        inverted = cls.is_monochrome1(context)
        dataset = context.cached.dataset if context.cached is not None else None
        if active_voi_function(dataset, context.view.window_width, context.view.window_center) == "SIGMOID":
            # The endpoints of a sigmoid window are visible shades of gray.
            return (upper + 32 * (upper - lower)) if inverted else (lower - 32 * (upper - lower))
        return upper if inverted else lower

    def render_pixels(self, context: RenderContext, pixels: np.ndarray | None = None) -> np.ndarray:
        pixels = context.source_pixels if pixels is None else pixels
        if pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
            color_pixels = pixels[..., :3]
            if color_pixels.dtype == np.uint8:
                return color_pixels
            return np.clip(color_pixels, 0, 255).astype(np.uint8)

        if context.voi_lut is not None:
            gray = context.voi_lut.apply(pixels, self.is_monochrome1(context))
            return (gray if context.view.pseudocolor_preset == DEFAULT_PSEUDOCOLOR_PRESET
                    else apply_pseudocolor(gray, context.view.pseudocolor_preset))

        lower, upper = self.window_bounds(context)

        scale = upper - lower
        if scale <= 0:
            return np.zeros(pixels.shape, dtype=np.uint8)

        dataset = context.cached.dataset if context.cached is not None else None
        center = (upper + lower) / 2
        function = active_voi_function(dataset, scale, center)
        if function != "LINEAR_EXACT":
            grayscale = DicomLoader.apply_window(pixels, WindowLevel(center, scale), self.is_monochrome1(context),
                                                 minimum_width=scale, voi_lut_function=function)
            return (grayscale if context.view.pseudocolor_preset == DEFAULT_PSEUDOCOLOR_PRESET
                    else apply_pseudocolor(grayscale, context.view.pseudocolor_preset))

        normalized = np.asarray(pixels, dtype=np.float32).copy()
        normalized[~np.isfinite(normalized)] = upper if self.is_monochrome1(context) else lower
        np.clip(normalized, lower, upper, out=normalized)
        normalized -= lower
        normalized *= 255.0 / scale
        grayscale = normalized.astype(np.uint8, copy=False)
        # Presentation inversion belongs after quantitative windowing.  Cached
        # values therefore remain valid for hover, ROI and segmentation.
        if self.is_monochrome1(context):
            grayscale = np.subtract(255, grayscale, dtype=np.uint8)
        if context.view.pseudocolor_preset == DEFAULT_PSEUDOCOLOR_PRESET:
            return grayscale
        return apply_pseudocolor(grayscale, context.view.pseudocolor_preset)
