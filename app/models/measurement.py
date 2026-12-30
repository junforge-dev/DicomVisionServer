from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import numpy as np

    from app.schemas.view import PetSamplingBounds
    from app.services.viewport_transformer import AffineTransform


MeasurementToolType = Literal[
    "line",
    "rect",
    "ellipse",
    "angle",
    "curve",
    "freeform",
    "alignment-horizontal",
    "alignment-vertical",
]
MeasurementUnit = Literal["mm", "px"]
MeasurementAreaUnit = Literal["mm2", "px2"]
DrawingScope = Literal["image", "series"]
FreeformMode = Literal["polygon", "smooth"]


@dataclass(frozen=True)
class MeasurementPoint:
    x: float
    y: float


@dataclass(frozen=True)
class MeasurementSliceContext:
    kind: Literal["stack", "mpr", "fusion"]
    slice_index: int
    sop_instance_uid: str | None = None
    # A registered plane need not coincide with any one source SOP. Distinguish
    # neighbouring CT planes which round to the same PET index.
    fusion_grid: tuple[object, ...] | None = None
    fusion_axial_index: int | None = None
    # The moving PET extent changes the border around CT, not its source grid.
    fusion_ct_padding_xy: tuple[int, int] = field(default=(0, 0), compare=False)
    # Private provenance. Do not expose identifiers in the drawing response.
    source_version: str | None = field(default=None, repr=False, compare=False)
    instance_digest: bytes | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, eq=False)
class FusionDrawingFrame:
    """The last complete displayed scalar plane. Never retain a parent volume."""

    frame_id: str
    pixels: np.ndarray
    transform: AffineTransform
    spacing_xy: tuple[float, float] | None
    context: MeasurementSliceContext
    label: str
    unit: str | None
    pet_sampling_bounds: PetSamplingBounds | None = None
    ct_pixels: np.ndarray | None = None
    ct_unit: str | None = None
    requires_frame_id: bool = False

    def __deepcopy__(self, memo):
        # Snapshots share the immutable plane until the next render replaces it.
        return self

    def matches(self, context: MeasurementSliceContext, scope: str) -> bool:
        return (self.context.fusion_grid == context.fusion_grid if scope == "series"
                else self.context == context)


@dataclass(frozen=True)
class MeasurementMetrics:
    unit: MeasurementUnit
    area_unit: MeasurementAreaUnit
    length: float | None = None
    width: float | None = None
    height: float | None = None
    area: float | None = None
    angle_degrees: float | None = None
    mean: float | None = None
    standard_deviation: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    sample_count: int | None = None
    perimeter: float | None = None


@dataclass(frozen=True)
class MeasurementRecord:
    measurement_id: str
    tool_type: MeasurementToolType
    points: tuple[MeasurementPoint, ...]
    slice_context: MeasurementSliceContext
    metrics: MeasurementMetrics
    label_anchor: MeasurementPoint
    world_points: tuple[tuple[float, float, float], ...] = field(default_factory=tuple)
    label_lines: tuple[str, ...] = field(default_factory=tuple)
    scope: DrawingScope = "image"
    freeform_mode: FreeformMode = "polygon"
