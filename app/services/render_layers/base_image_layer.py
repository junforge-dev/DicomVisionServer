import numpy as np

from app.services.viewport_transformer import mask_missing_pet_color

from app.services.mr_display import apply_scalar_window, scalar_resample_dtype
from app.services.pseudocolor import DEFAULT_PSEUDOCOLOR_PRESET, apply_pseudocolor
from app.services.render_layers.render_context import RenderContext


class BaseImageLayer:
    name = "base_image"

    @staticmethod
    def window_parameters(context: RenderContext) -> tuple[float, float]:
        pixels = context.source_pixels
        if pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
            return 255., 127.5
        ww, wl = context.view.window_width, context.view.window_center
        if context.cached is not None:
            ww = ww or context.cached.window_width
            wl = wl if wl is not None else context.cached.window_center
        if ww is not None and ww > 0 and wl is not None:
            # Reconstructing these from window endpoints can lose a fractional
            # source width and incorrectly disable its declared VOI function.
            return float(ww), float(wl)
        lo, hi = float(context.pixel_min), float(context.pixel_max)
        return hi - lo, (hi + lo) / 2

    @classmethod
    def window_bounds(cls, context: RenderContext) -> tuple[float, float]:
        width, center = cls.window_parameters(context)
        return center - width / 2, center + width / 2

    @classmethod
    def scalar_dtype(cls, context: RenderContext, order: int):
        return scalar_resample_dtype(context.source_pixels, order, *cls.window_parameters(context))

    @staticmethod
    def is_monochrome1(context: RenderContext) -> bool:
        dataset = context.cached.dataset if context.cached is not None else None
        return str(getattr(dataset, "PhotometricInterpretation", "") or "").upper() == "MONOCHROME1"

    @staticmethod
    def scalar_padding(context: RenderContext) -> float:
        # A finite endpoint can be visible for a sigmoid, LUT or narrow VOI.
        # Non-finite samples map to gray zero for either source polarity.
        return np.nan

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

        width, center = self.window_parameters(context)
        if width <= 0:
            return np.zeros(pixels.shape, dtype=np.uint8)
        dataset = context.cached.dataset if context.cached is not None else None
        grayscale = apply_scalar_window(pixels, dataset, width, center, is_pet=context.is_pet)
        if context.view.pseudocolor_preset == DEFAULT_PSEUDOCOLOR_PRESET:
            return grayscale
        rgb = apply_pseudocolor(grayscale, context.view.pseudocolor_preset)
        if context.is_pet:
            mask_missing_pet_color(rgb, pixels, context.image_transform, context.source_pixels.shape)
        return rgb
