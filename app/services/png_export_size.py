"""Size the final ordinary PNG raster, after any requested overlays have been painted."""

import numpy as np
from PIL import Image


def qt_fit_square(size: tuple[int, int], edge: int) -> tuple[int, int]:
    width, height = size
    # QSize tests the integer width at the requested height first. In a
    # near-square landscape image that width can truncate to exactly edge.
    width_at_height = edge * width // height
    if width_at_height <= edge:
        return max(1, width_at_height), edge
    return edge, max(1, edge * height // width)


def resize_composed_png(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    if image.mode not in ("L", "RGB", "RGBA") or "transparency" in image.info:
        image = image.convert("RGBA" if "transparency" in image.info or "A" in image.getbands() else "RGB")
    if max(size) >= max(image.size):
        return image.resize(size, Image.Resampling.BILINEAR)

    # swscale AREA weights fractional source-pixel coverage (unlike Pillow BOX).
    # Average associated alpha so transparent pixels cannot tint adjacent markings.
    from av import VideoFrame
    from av.video.reformatter import Interpolation

    alpha = image.mode == "RGBA"
    source = image.convert("RGBa") if alpha else image
    pixel_format = {"RGBa": "rgba", "RGB": "rgb24", "L": "gray"}[source.mode]
    frame = VideoFrame.from_numpy_buffer(np.asarray(source), format=pixel_format)
    scaled = frame.reformat(*size, format=pixel_format, interpolation=Interpolation.AREA)
    pixels = scaled.to_ndarray()
    if alpha:
        return Image.frombytes("RGBa", size, pixels.tobytes()).convert("RGBA")
    return Image.fromarray(pixels)
