from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from app.services.measurement_geometry import freeform_pixel_boundary

from app.models.measurement import (
    MeasurementAreaUnit,
    MeasurementMetrics,
    MeasurementPoint,
    MeasurementToolType,
    MeasurementUnit,
)

MIN_ALIGNMENT_REFERENCE_LENGTH_MM = 20.0


@dataclass(frozen=True)
class _PixelStats:
    sample_count: int
    mean: float | None
    standard_deviation: float | None
    minimum: float | None
    maximum: float | None


def clamp_point_to_image(point: MeasurementPoint, image_width: int, image_height: int) -> MeasurementPoint:
    max_x = max(float(image_width - 1), 0.0)
    max_y = max(float(image_height - 1), 0.0)
    return MeasurementPoint(
        x=max(0.0, min(max_x, float(point.x))),
        y=max(0.0, min(max_y, float(point.y))),
    )


def build_measurement_metrics(
    tool_type: MeasurementToolType,
    points: tuple[MeasurementPoint, ...],
    source_pixels: np.ndarray,
    spacing_xy: tuple[float, float] | None,
    *,
    intensity_unit: str | None = None,
    freeform_mode: str = "polygon",
) -> tuple[MeasurementMetrics, tuple[str, ...]]:
    if tool_type == "line":
        return _build_line_metrics(points[:2], spacing_xy)
    if tool_type == "alignment-horizontal":
        return _build_alignment_angle_metrics(points[:2], spacing_xy, reference_axis="horizontal")
    if tool_type == "alignment-vertical":
        return _build_alignment_angle_metrics(points[:2], spacing_xy, reference_axis="vertical")
    if tool_type == "rect":
        return _build_rect_metrics(points[:2], source_pixels, spacing_xy, intensity_unit=intensity_unit)
    if tool_type == "ellipse":
        return _build_ellipse_metrics(points[:2], source_pixels, spacing_xy, intensity_unit=intensity_unit)
    if tool_type == "angle":
        return _build_angle_metrics(points[:3], spacing_xy)
    if tool_type == "curve":
        return _build_curve_metrics(points, spacing_xy)
    if tool_type == "freeform":
        boundary = freeform_pixel_boundary(tuple((p.x,p.y) for p in points), freeform_mode)
        metrics, labels = _build_freeform_metrics(tuple(MeasurementPoint(*p) for p in boundary),
                                                source_pixels, spacing_xy, intensity_unit=intensity_unit)
        return metrics, (*labels, f"N {metrics.sample_count}") if metrics.sample_count is not None else labels
    raise ValueError(f"Unsupported measurement tool type: {tool_type}")


def _build_line_metrics(
    points: tuple[MeasurementPoint, ...],
    spacing_xy: tuple[float, float] | None,
) -> tuple[MeasurementMetrics, tuple[str, ...]]:
    start, end = points
    dx = float(end.x - start.x)
    dy = float(end.y - start.y)
    if spacing_xy is not None:
        length = math.hypot(dx * spacing_xy[0], dy * spacing_xy[1])
        metrics = MeasurementMetrics(unit="mm", area_unit="mm2", length=length)
        return (metrics, (f"{length:.1f} mm",))
    length = math.hypot(dx, dy)
    metrics = MeasurementMetrics(unit="px", area_unit="px2", length=length)
    return (metrics, (f"{length:.1f} px",))


def _build_alignment_angle_metrics(
    points: tuple[MeasurementPoint, ...],
    spacing_xy: tuple[float, float] | None,
    *,
    reference_axis: str,
) -> tuple[MeasurementMetrics, tuple[str, ...]]:
    """Measure an undirected line's physical deviation from the current plane axes.

    Image points are expressed in the source 2D DICOM image basis.
    Scaling the vector before calculating the angle is essential: anisotropic DICOM
    pixel spacing otherwise changes the reported physical inclination.
    """

    if not has_valid_physical_spacing(spacing_xy):
        raise ValueError("Alignment measurement requires valid physical pixel spacing")

    start, end = points
    dx = float(end.x - start.x)
    dy = float(end.y - start.y)
    dx *= spacing_xy[0]
    dy *= spacing_xy[1]

    length = math.hypot(dx, dy)
    if length < MIN_ALIGNMENT_REFERENCE_LENGTH_MM:
        metrics = MeasurementMetrics(unit="mm", area_unit="mm2", length=length)
        return (
            metrics,
            (f"Reference line < {MIN_ALIGNMENT_REFERENCE_LENGTH_MM:.0f} mm", f"{length:.1f} mm"),
        )
    if reference_axis == "horizontal":
        deviation_degrees = _normalize_undirected_degrees(math.degrees(math.atan2(dy, dx)))
    elif reference_axis == "vertical":
        deviation_degrees = _normalize_undirected_degrees(math.degrees(math.atan2(dx, dy)))
    else:  # pragma: no cover - protected by the tool type dispatch above
        raise ValueError(f"Unsupported alignment reference axis: {reference_axis}")

    metrics = MeasurementMetrics(
        unit="mm",
        area_unit="mm2",
        length=length,
        angle_degrees=deviation_degrees,
    )
    axis_label = "H" if reference_axis == "horizontal" else "V"
    length_label = f"{length:.1f} mm"
    return (metrics, (f"Δ{axis_label} {abs(deviation_degrees):.1f}°", length_label))


def _normalize_undirected_degrees(angle_degrees: float) -> float:
    """Normalize a line angle into [-90, 90), making reversed endpoints equivalent."""

    return (angle_degrees + 90.0) % 180.0 - 90.0


def has_valid_physical_spacing(spacing_xy: tuple[float, float] | None) -> bool:
    if spacing_xy is None or len(spacing_xy) != 2:
        return False
    try:
        spacing_x, spacing_y = (float(spacing_xy[0]), float(spacing_xy[1]))
    except (TypeError, ValueError):
        return False
    return all(math.isfinite(value) and value > 0.0 for value in (spacing_x, spacing_y))


def _build_rect_metrics(
    points: tuple[MeasurementPoint, ...],
    source_pixels: np.ndarray,
    spacing_xy: tuple[float, float] | None,
    *,
    intensity_unit: str | None = None,
) -> tuple[MeasurementMetrics, tuple[str, ...]]:
    left, top, right, bottom = _resolve_bounds_for_points(points)
    clipped_left, clipped_top, clipped_right, clipped_bottom = _clip_bounds_to_image(left, top, right, bottom, source_pixels)
    roi = source_pixels[clipped_top : clipped_bottom + 1, clipped_left : clipped_right + 1]
    stats = _sample_pixel_stats(roi)
    pixel_width = max(0, right - left)
    pixel_height = max(0, bottom - top)
    if spacing_xy is not None:
        width = pixel_width * spacing_xy[0]
        height = pixel_height * spacing_xy[1]
        area = width * height
        metrics = MeasurementMetrics(
            unit="mm",
            area_unit="mm2",
            width=width,
            height=height,
            area=area,
            mean=stats.mean,
            standard_deviation=stats.standard_deviation,
            minimum=stats.minimum,
            maximum=stats.maximum,
            sample_count=stats.sample_count,
        )
        return (
            metrics,
            _build_roi_label_lines(
                width=width,
                height=height,
                area=area,
                length_unit="mm",
                area_unit="mm2",
                mean=stats.mean,
                minimum=stats.minimum,
                maximum=stats.maximum,
                standard_deviation=stats.standard_deviation,
                intensity_unit=intensity_unit,
            ),
        )

    area = float(pixel_width * pixel_height)
    metrics = MeasurementMetrics(
        unit="px",
        area_unit="px2",
        width=float(pixel_width),
        height=float(pixel_height),
        area=area,
        mean=stats.mean,
        standard_deviation=stats.standard_deviation,
        minimum=stats.minimum,
        maximum=stats.maximum,
        sample_count=stats.sample_count,
    )
    return (
        metrics,
        _build_roi_label_lines(
            width=float(pixel_width),
            height=float(pixel_height),
            area=area,
            length_unit="px",
            area_unit="px2",
            mean=stats.mean,
            minimum=stats.minimum,
            maximum=stats.maximum,
            standard_deviation=stats.standard_deviation,
            intensity_unit=intensity_unit,
        ),
    )


def _build_ellipse_metrics(
    points: tuple[MeasurementPoint, ...],
    source_pixels: np.ndarray,
    spacing_xy: tuple[float, float] | None,
    *,
    intensity_unit: str | None = None,
) -> tuple[MeasurementMetrics, tuple[str, ...]]:
    left, top, right, bottom = _resolve_bounds_for_points(points)
    clipped_left, clipped_top, clipped_right, clipped_bottom = _clip_bounds_to_image(left, top, right, bottom, source_pixels)
    roi = source_pixels[clipped_top : clipped_bottom + 1, clipped_left : clipped_right + 1]
    if roi.size:
        yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
        radius_x = (right - left) / 2.0
        radius_y = (bottom - top) / 2.0
        center_x = (left + right) / 2.0
        center_y = (top + bottom) / 2.0
        source_x = xx + float(clipped_left)
        source_y = yy + float(clipped_top)
        mask = ((source_x - center_x) / radius_x) ** 2 + ((source_y - center_y) / radius_y) ** 2 <= 1.0 + 1e-12
        masked = roi[mask]
    else:
        masked = np.asarray([], dtype=np.float32)

    stats = _sample_pixel_stats(masked)
    pixel_width = max(0.0, float(right - left))
    pixel_height = max(0.0, float(bottom - top))
    if spacing_xy is not None:
        width = pixel_width * spacing_xy[0]
        height = pixel_height * spacing_xy[1]
        area = math.pi * (width / 2.0) * (height / 2.0)
        metrics = MeasurementMetrics(
            unit="mm",
            area_unit="mm2",
            width=width,
            height=height,
            area=area,
            mean=stats.mean,
            standard_deviation=stats.standard_deviation,
            minimum=stats.minimum,
            maximum=stats.maximum,
            sample_count=stats.sample_count,
        )
        return (
            metrics,
            _build_roi_label_lines(
                width=width,
                height=height,
                area=area,
                length_unit="mm",
                area_unit="mm2",
                mean=stats.mean,
                minimum=stats.minimum,
                maximum=stats.maximum,
                standard_deviation=stats.standard_deviation,
                intensity_unit=intensity_unit,
            ),
        )

    area = math.pi * (pixel_width / 2.0) * (pixel_height / 2.0)
    metrics = MeasurementMetrics(
        unit="px",
        area_unit="px2",
        width=pixel_width,
        height=pixel_height,
        area=area,
        mean=stats.mean,
        standard_deviation=stats.standard_deviation,
        minimum=stats.minimum,
        maximum=stats.maximum,
        sample_count=stats.sample_count,
    )
    return (
        metrics,
        _build_roi_label_lines(
            width=pixel_width,
            height=pixel_height,
            area=area,
            length_unit="px",
            area_unit="px2",
            mean=stats.mean,
            minimum=stats.minimum,
            maximum=stats.maximum,
            standard_deviation=stats.standard_deviation,
            intensity_unit=intensity_unit,
        ),
    )


def _build_angle_metrics(
    points: tuple[MeasurementPoint, ...],
    spacing_xy: tuple[float, float] | None,
) -> tuple[MeasurementMetrics, tuple[str, ...]]:
    start, vertex, end = points
    vector_a = np.asarray([start.x - vertex.x, start.y - vertex.y], dtype=np.float64)
    vector_b = np.asarray([end.x - vertex.x, end.y - vertex.y], dtype=np.float64)
    if spacing_xy is not None:
        physical_scale = np.asarray([spacing_xy[0], spacing_xy[1]], dtype=np.float64)
        vector_a *= physical_scale
        vector_b *= physical_scale
    length_a = float(np.linalg.norm(vector_a))
    length_b = float(np.linalg.norm(vector_b))
    if length_a <= 1e-6 or length_b <= 1e-6:
        angle = 0.0
    else:
        cosine = float(np.dot(vector_a, vector_b) / (length_a * length_b))
        angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    metrics = MeasurementMetrics(unit="px", area_unit="px2", angle_degrees=angle)
    return (metrics, (f"{angle:.1f}\u00b0",))


def _build_curve_metrics(
    points: tuple[MeasurementPoint, ...],
    spacing_xy: tuple[float, float] | None,
) -> tuple[MeasurementMetrics, tuple[str, ...]]:
    from app.services.measurement_geometry import open_curve_pixel_path

    path = open_curve_pixel_path(tuple((p.x,p.y) for p in points))
    if len(path) < 2:
        unit = "mm" if spacing_xy else "px"
        return MeasurementMetrics(unit=unit, area_unit=unit+"2"), ("Invalid curve path",)
    sx, sy = spacing_xy or (1.,1.)
    length = math.fsum(math.hypot((b[0]-a[0])*sx,(b[1]-a[1])*sy) for a,b in zip(path,path[1:]))

    if spacing_xy is not None:
        metrics = MeasurementMetrics(unit="mm", area_unit="mm2", length=length)
        return (metrics, (f"{length:.1f} mm",))
    metrics = MeasurementMetrics(unit="px", area_unit="px2", length=length)
    return (metrics, (f"{length:.1f} px",))


def _build_freeform_metrics(
    points: tuple[MeasurementPoint, ...],
    source_pixels: np.ndarray,
    spacing_xy: tuple[float, float] | None,
    *,
    intensity_unit: str | None = None,
) -> tuple[MeasurementMetrics, tuple[str, ...]]:
    calibrated = has_valid_physical_spacing(spacing_xy)
    unit, area_unit = ("mm", "mm2") if calibrated else ("px", "px2")
    if not points:
        return MeasurementMetrics(unit=unit, area_unit=area_unit), ("Invalid ROI contour",)
    left, top, right, bottom = _resolve_bounds_for_points(points)
    clipped_left, clipped_top, clipped_right, clipped_bottom = _clip_bounds_to_image(left, top, right, bottom, source_pixels)
    roi = source_pixels[clipped_top : clipped_bottom + 1, clipped_left : clipped_right + 1]
    mask = _build_polygon_mask(points, left=clipped_left, top=clipped_top, shape=roi.shape) if roi.size else np.asarray([], dtype=bool)
    masked = roi[mask] if roi.size and mask.size else np.asarray([], dtype=np.float32)

    stats = _sample_pixel_stats(masked)
    pixel_width = max(0.0, float(right - left))
    pixel_height = max(0.0, float(bottom - top))
    ox, oy = points[0].x, points[0].y
    sx, sy = spacing_xy if calibrated else (1.0, 1.0)
    following = (*points[1:], points[0])
    pixel_area = abs(math.fsum((a.x-ox)*(b.y-oy) - (b.x-ox)*(a.y-oy)
                               for a,b in zip(points, following))) / 2.0
    perimeter = math.fsum(math.hypot((b.x-a.x)*sx, (b.y-a.y)*sy) for a,b in zip(points, following))
    width, height, area = pixel_width*sx, pixel_height*sy, pixel_area*sx*sy
    metrics = MeasurementMetrics(
        unit=unit,
        area_unit=area_unit,
        width=width,
        height=height,
        area=area,
        perimeter=perimeter,
        sample_count=stats.sample_count,
        mean=stats.mean,
        standard_deviation=stats.standard_deviation,
        minimum=stats.minimum,
        maximum=stats.maximum,
    )
    return (
        metrics,
        _build_roi_label_lines(
            width=width,
            height=height,
            area=area,
            length_unit=unit,
            area_unit=area_unit,
            mean=stats.mean,
            minimum=stats.minimum,
            maximum=stats.maximum,
            standard_deviation=stats.standard_deviation,
            intensity_unit=intensity_unit,
        ) + (f"Perimeter {perimeter:.1f} {unit}",),
    )


def _resolve_bounds_for_points(points: tuple[MeasurementPoint, ...]) -> tuple[float, float, float, float]:
    xs = [point.x for point in points]
    ys = [point.y for point in points]
    return (min(xs), min(ys), max(xs), max(ys))


def _clip_bounds_to_image(
    left: float,
    top: float,
    right: float,
    bottom: float,
    source_pixels: np.ndarray,
) -> tuple[int, int, int, int]:
    height, width = source_pixels.shape[:2]
    if height <= 0 or width <= 0 or right <= left or bottom <= top:
        return (0, 0, -1, -1)
    return (
        max(0, math.ceil(left - 1e-9)),
        max(0, math.ceil(top - 1e-9)),
        max(-1, min(width - 1, math.floor(right + 1e-9))),
        max(-1, min(height - 1, math.floor(bottom + 1e-9))),
    )


def _sample_pixel_stats(values: np.ndarray) -> _PixelStats:
    values = values[np.isfinite(values)]
    if not values.size:
        return _PixelStats(sample_count=0, mean=None, standard_deviation=None, minimum=None, maximum=None)

    return _PixelStats(
        sample_count=int(values.size),
        mean=float(np.mean(values, dtype=np.float64)),
        standard_deviation=float(np.std(values, dtype=np.float64)),
        minimum=float(np.min(values)),
        maximum=float(np.max(values)),
    )


def _build_polygon_mask(
    points: tuple[MeasurementPoint, ...],
    *,
    left: int,
    top: int,
    shape: tuple[int, ...],
) -> np.ndarray:
    height, width = shape[:2]
    if height <= 0 or width <= 0:
        return np.asarray([], dtype=bool)

    inside = np.zeros((height, width), dtype=bool)
    x, y = np.array([(p.x,p.y) for p in points]).T
    nx, ny = np.roll(x,-1), np.roll(y,-1)
    for row in range(height):
        level = row + top
        crosses = (y > level) != (ny > level)
        hits = np.sort(x[crosses] + (level-y[crosses])*(nx[crosses]-x[crosses])/(ny[crosses]-y[crosses]))
        on_row = np.abs(y-level) <= 1e-9
        horizontal = on_row & (np.abs(ny-level) <= 1e-9)
        # Half-open crossings fill the interior. Horizontal edges and local extrema also own their boundary pixels.
        for a,b in zip(hits[::2], hits[1::2]):
            lo, hi = max(left, math.ceil(a-1e-9)), min(left+width-1, math.floor(b+1e-9))
            if lo <= hi:
                inside[row,lo-left:hi-left+1] = True
        for a,b in zip(x[horizontal], nx[horizontal]):
            lo, hi = max(left, math.ceil(min(a,b)-1e-9)), min(left+width-1, math.floor(max(a,b)+1e-9))
            if lo <= hi:
                inside[row,lo-left:hi-left+1] = True
        for a in x[on_row]:
            col = round(a)
            if abs(col-a) <= 1e-9 and left <= col < left+width:
                inside[row,col-left] = True
    return inside


def _build_roi_label_lines(
    *,
    width: float,
    height: float,
    area: float,
    length_unit: str,
    area_unit: str,
    mean: float | None,
    minimum: float | None,
    maximum: float | None,
    standard_deviation: float | None,
    intensity_unit: str | None = None,
) -> tuple[str, ...]:
    return (
        f"Size {width:.1f} * {height:.1f} {length_unit}",
        f"Area {area:.1f} {area_unit}",
        _format_stat_label("Mean", mean, intensity_unit),
        _format_stat_label("Min", minimum, intensity_unit),
        _format_stat_label("Max", maximum, intensity_unit),
        _format_stat_label("SD", standard_deviation, intensity_unit),
    )


def _format_stat_label(name: str, value: float | None, unit: str | None = None) -> str:
    suffix = f" {unit}" if unit else ""
    return f"{name} {value:.3g}{suffix}" if value is not None else f"{name} -"
