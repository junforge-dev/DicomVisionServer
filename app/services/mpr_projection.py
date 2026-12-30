"""Describe the image actually captured without adding text to its raster."""
from dataclasses import dataclass
from io import BytesIO

from PIL.PngImagePlugin import putchunk

from app.models.viewer import MprMipState
from app.schemas.view import MprMipConfig


_PANES = {"mpr-ax": "AX", "mpr-cor": "COR", "mpr-sag": "SAG"}
_PROJECTIONS = {"maximum": "MIP", "minimum": "MinIP", "average": "Average", "sum": "Sum"}


@dataclass(frozen=True)
class SlabCapture:
    title: str

    @property
    def description(self) -> str:
        return f"{self.title} slab projection. The pane identifies the central plane. No source depth is encoded."


def describe_slab(viewport: str, config: MprMipState | MprMipConfig | None) -> SlabCapture | None:
    """Only the selected pane's nominal thickness applies, including in oblique mode."""
    if config is None or not config.enabled:
        return None
    pane = _PANES.get(viewport)
    algorithm = _PROJECTIONS.get(config.algorithm)
    settings = config.viewports.get(viewport)
    if pane is None or algorithm is None or settings is None or settings.thickness <= 0:
        return None
    return SlabCapture(f"MPR {pane} {algorithm} {settings.thickness} mm")


def label_png(data: bytes, slab: SlabCapture | None) -> bytes:
    if slab is None:
        return data
    # The final PNG has already been encoded. Preserve its exact image chunks,
    # including those of a lossless frozen still or a large, resized canvas.
    if not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"):
        raise ValueError("Expected a PNG capture")
    output = BytesIO()
    output.write(data[:33])  # Signature and fixed-size IHDR, including CRC.
    putchunk(output, b"tEXt", b"Description\0", slab.description.encode("ascii"))
    output.write(memoryview(data)[33:])
    return output.getvalue()
