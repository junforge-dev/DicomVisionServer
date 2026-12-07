import math

import numpy as np
import pytest

from app.models.measurement import MeasurementPoint, MeasurementToolType
from app.services.measurement_utils import build_measurement_metrics


@pytest.mark.parametrize("tool", ["rect", "ellipse", "freeform"])
def test_roi_uses_drawn_geometry_and_inclusive_pixel_centers(tool):
    y, x = np.mgrid[:5, :5]
    pixels = (10*y+x).astype(np.float32)
    pixels[1, 1] = np.nan
    triangle = tool == "freeform"
    points = [(0, 0), (2, 0), (0, 2)] if triangle else [(.49, .49), (2.51, 2.51)]
    metrics, _ = build_measurement_metrics(tool, tuple(MeasurementPoint(x,y) for x,y in points), pixels, (.5, 2))
    selected = [0, 1, 2, 10, 20] if triangle else [12, 21, 22]
    assert metrics.area == pytest.approx(2 if triangle else 2.02**2 * (math.pi/4 if tool == "ellipse" else 1))
    assert metrics.mean == pytest.approx(np.mean(selected))
    assert metrics.standard_deviation == pytest.approx(np.std(selected))
    assert (metrics.minimum, metrics.maximum) == (min(selected), max(selected))


def test_rgb_ellipse_masks_pixels_before_computing_channel_statistics():
    pixels = np.arange(27).reshape(3, 3, 3)
    metrics, _ = build_measurement_metrics("ellipse", (MeasurementPoint(0,0), MeasurementPoint(2,2)), pixels, None)
    selected = pixels[[0,1,1,1,2],[1,0,1,2,1]].ravel()
    assert metrics.mean == np.mean(selected)
    assert metrics.standard_deviation == pytest.approx(np.std(selected))


@pytest.mark.parametrize("tool_type", ["rect", "ellipse", "freeform"])
@pytest.mark.parametrize("valid", [True, False], ids=["mixed", "all-invalid"])
def test_roi_statistics_exclude_invalid_samples(tool_type, valid):
    pixels = np.full((5, 5), np.nan, dtype=np.float32)
    pixels[2, 1] = np.inf
    pixels[2, 3] = -np.inf
    if valid:
        pixels[2, 2] = .1
    points = (MeasurementPoint(x=0, y=0), MeasurementPoint(x=4, y=4))
    if tool_type == "freeform":
        points = (points[0], MeasurementPoint(x=4, y=0), points[1], MeasurementPoint(x=0, y=4))
    metrics, _ = build_measurement_metrics(tool_type, points, pixels, None)
    if valid:
        assert metrics.mean == metrics.minimum == metrics.maximum == pytest.approx(.1)
        assert metrics.standard_deviation == 0
    else:
        assert (metrics.mean, metrics.minimum, metrics.maximum, metrics.standard_deviation) == (None,) * 4


@pytest.mark.parametrize(("mode","area","count","mean","perimeter"), [
    ("polygon", 192., 417, 123.06954436450839, 68.84441020371192),
    ("smooth", 302.38633455784293, 598, 122.6638795986622, 72.12958878155803),
])
def test_freeform_source_boundary_matches_voxplane(mode, area, count, mean, perimeter):
    y,x = np.indices((64,64))
    points = tuple(MeasurementPoint(a,b) for a,b in [(16,16),(48,40),(16,40)])
    metrics, labels = build_measurement_metrics("freeform", points, x+3*y, (.5,1), freeform_mode=mode)
    assert metrics.area == pytest.approx(area, abs=1e-8)
    assert metrics.perimeter == pytest.approx(perimeter, rel=1e-13)
    assert metrics.mean == pytest.approx(mean, abs=1e-8)
    assert metrics.sample_count == count
    assert labels[-1] == f"N {count}"


def test_crossing_freeform_with_nonzero_signed_area_is_not_quantified():
    points = tuple(MeasurementPoint(x,y) for x,y in ((0,0),(3,2),(0,2),(2,0)))
    metrics, labels = build_measurement_metrics("freeform", points, np.ones((4,4)), None)
    assert labels == ("Invalid ROI contour",)
    assert metrics.mean is None and metrics.area is None
    assert metrics.perimeter is None


@pytest.mark.parametrize("mode", ["smooth", "polygon"])
@pytest.mark.parametrize("spacing,unit", [((.5, 2), "mm"), (None, "px"), ((0, 2), "px"), ((1, np.nan), "px")])
def test_freeform_perimeter_uses_closed_rendered_boundary_even_without_pixels(mode, spacing, unit):
    from app.services.measurement_geometry import freeform_pixel_boundary
    vertices = ((16,16), (48,40), (16,40))
    outline = np.array(freeform_pixel_boundary(vertices, mode))
    steps = np.roll(outline, -1, axis=0) - outline
    expected = np.linalg.norm(steps * (spacing if unit == "mm" else (1,1)), axis=1).sum()
    points = tuple(MeasurementPoint(*p) for p in (*vertices, vertices[0]))
    metrics, labels = build_measurement_metrics("freeform", points, np.zeros((1,1)), spacing, freeform_mode=mode)
    assert metrics.perimeter == pytest.approx(expected, abs=1e-10)
    assert metrics.unit == unit and f"Perimeter {expected:.1f} {unit}" in labels
    assert metrics.sample_count == 0


def test_explicitly_closed_polygon_with_duplicate_sample_is_quantified():
    points = tuple(MeasurementPoint(x,y) for x,y in ((0,0),(0,2),(0,2),(2,0),(0,0)))
    metrics, _ = build_measurement_metrics("freeform", points, np.ones((4,4)), None)
    assert metrics.mean == 1 and metrics.area == 2


def test_rect_measurement_metrics_tolerate_points_outside_image() -> None:
    source_pixels = np.arange(25, dtype=np.float32).reshape(5, 5)

    metrics, label_lines = build_measurement_metrics(
        "rect",
        (
            MeasurementPoint(x=-2.0, y=-1.0),
            MeasurementPoint(x=2.0, y=2.0),
        ),
        source_pixels,
        None,
    )

    assert metrics.width == 4.0
    assert metrics.height == 3.0
    assert metrics.mean == float(np.mean(source_pixels[0:3, 0:3]))
    assert label_lines[0] == "Size 4.0 * 3.0 px"


def test_freeform_measurement_metrics_tolerate_polygon_outside_image() -> None:
    source_pixels = np.ones((5, 5), dtype=np.float32)

    metrics, _ = build_measurement_metrics(
        "freeform",
        (
            MeasurementPoint(x=-2.0, y=-2.0),
            MeasurementPoint(x=3.0, y=0.0),
            MeasurementPoint(x=2.0, y=3.0),
        ),
        source_pixels,
        None,
    )

    assert metrics.width == 5.0
    assert metrics.height == 5.0
    assert metrics.area is not None
    assert metrics.area > 0


def test_line_measurement_uses_anisotropic_dicom_pixel_spacing() -> None:
    metrics, label_lines = build_measurement_metrics(
        "line",
        (
            MeasurementPoint(x=2.0, y=3.0),
            MeasurementPoint(x=10.0, y=7.0),
        ),
        np.zeros((16, 16), dtype=np.float32),
        (0.5, 2.0),
    )

    assert metrics.unit == "mm"
    assert metrics.length == pytest.approx(math.sqrt((8 * 0.5) ** 2 + (4 * 2.0) ** 2))
    assert label_lines == ("8.9 mm",)


@pytest.mark.parametrize(
    ("tool_type", "expected_angle", "expected_label"),
    [
        ("alignment-horizontal", math.degrees(math.atan2(2.0, 4.0)), "ΔH 26.6°"),
        ("alignment-vertical", math.degrees(math.atan2(4.0, 2.0)), "ΔV 63.4°"),
    ],
)
def test_alignment_angle_uses_dicom_physical_spacing_for_horizontal_and_vertical_references(
    tool_type: MeasurementToolType,
    expected_angle: float,
    expected_label: str,
) -> None:
    metrics, label_lines = build_measurement_metrics(
        tool_type,
        (
            MeasurementPoint(x=0.0, y=0.0),
            MeasurementPoint(x=40.0, y=5.0),
        ),
        np.zeros((64, 64), dtype=np.float32),
        (0.5, 2.0),
    )

    assert metrics.unit == "mm"
    assert metrics.length == pytest.approx(math.hypot(20.0, 10.0))
    assert metrics.angle_degrees == pytest.approx(expected_angle)
    assert label_lines == (expected_label, "22.4 mm")


def test_alignment_angle_is_unchanged_when_the_reference_line_endpoints_are_reversed() -> None:
    forward_metrics, _ = build_measurement_metrics(
        "alignment-horizontal",
        (MeasurementPoint(x=0.0, y=0.0), MeasurementPoint(x=40.0, y=5.0)),
        np.zeros((64, 64), dtype=np.float32),
        (0.5, 2.0),
    )
    reversed_metrics, _ = build_measurement_metrics(
        "alignment-horizontal",
        (MeasurementPoint(x=40.0, y=5.0), MeasurementPoint(x=0.0, y=0.0)),
        np.zeros((64, 64), dtype=np.float32),
        (0.5, 2.0),
    )

    assert reversed_metrics.angle_degrees == pytest.approx(forward_metrics.angle_degrees)


def test_alignment_angle_rejects_missing_or_invalid_physical_spacing() -> None:
    points = (MeasurementPoint(x=0.0, y=0.0), MeasurementPoint(x=8.0, y=1.0))
    pixels = np.zeros((16, 16), dtype=np.float32)

    with pytest.raises(ValueError, match="valid physical pixel spacing"):
        build_measurement_metrics("alignment-horizontal", points, pixels, None)
    with pytest.raises(ValueError, match="valid physical pixel spacing"):
        build_measurement_metrics("alignment-horizontal", points, pixels, (float("nan"), 0.5))


def test_alignment_angle_does_not_report_an_unstable_result_for_a_short_reference_line() -> None:
    metrics, label_lines = build_measurement_metrics(
        "alignment-horizontal",
        (MeasurementPoint(x=0.0, y=0.0), MeasurementPoint(x=8.0, y=1.0)),
        np.zeros((16, 16), dtype=np.float32),
        (0.5, 2.0),
    )

    assert metrics.length == pytest.approx(math.hypot(4.0, 2.0))
    assert metrics.angle_degrees is None
    assert label_lines == ("Reference line < 20 mm", "4.5 mm")


def test_rect_measurement_reports_physical_size_area_and_source_value_statistics() -> None:
    source_pixels = np.arange(100, dtype=np.float32).reshape(10, 10)

    metrics, label_lines = build_measurement_metrics(
        "rect",
        (
            MeasurementPoint(x=1.0, y=2.0),
            MeasurementPoint(x=6.0, y=6.0),
        ),
        source_pixels,
        (0.8, 1.5),
    )

    expected_roi = source_pixels[2:7, 1:7]
    assert metrics.unit == "mm"
    assert metrics.area_unit == "mm2"
    assert metrics.width == pytest.approx(4.0)
    assert metrics.height == pytest.approx(6.0)
    assert metrics.area == pytest.approx(24.0)
    assert metrics.mean == pytest.approx(float(np.mean(expected_roi)))
    assert metrics.standard_deviation == pytest.approx(float(np.std(expected_roi)))
    assert metrics.minimum == pytest.approx(float(np.min(expected_roi)))
    assert metrics.maximum == pytest.approx(float(np.max(expected_roi)))
    assert label_lines[:2] == ("Size 4.0 * 6.0 mm", "Area 24.0 mm2")


def test_ellipse_measurement_uses_physical_axes_for_area() -> None:
    metrics, _ = build_measurement_metrics(
        "ellipse",
        (
            MeasurementPoint(x=2.0, y=3.0),
            MeasurementPoint(x=10.0, y=9.0),
        ),
        np.ones((16, 16), dtype=np.float32),
        (0.5, 2.0),
    )

    assert metrics.width == pytest.approx(4.0)
    assert metrics.height == pytest.approx(12.0)
    assert metrics.area == pytest.approx(math.pi * 2.0 * 6.0)
    assert metrics.mean == pytest.approx(1.0)


def test_angle_and_curve_measurements_have_known_geometric_truth() -> None:
    angle_metrics, _ = build_measurement_metrics(
        "angle",
        (
            MeasurementPoint(x=1.0, y=0.0),
            MeasurementPoint(x=0.0, y=0.0),
            MeasurementPoint(x=0.0, y=1.0),
        ),
        np.zeros((4, 4), dtype=np.float32),
        (0.5, 2.0),
    )
    curve_metrics, _ = build_measurement_metrics(
        "curve",
        (
            MeasurementPoint(x=0.0, y=0.0),
            MeasurementPoint(x=6.0, y=0.0),
            MeasurementPoint(x=6.0, y=4.0),
        ),
        np.zeros((8, 8), dtype=np.float32),
        (0.5, 2.0),
    )

    assert angle_metrics.angle_degrees == pytest.approx(90.0)
    assert curve_metrics.unit == "mm"
    assert curve_metrics.length == pytest.approx(11.390183865615008)


@pytest.mark.parametrize("spacing, expected", [((.5, 2), 107.62312278965402), (None, 70.68274010339813)])
def test_curve_length_follows_the_displayed_spline(spacing, expected):
    points = tuple(MeasurementPoint(x,y) for x,y in ((0,0),(12,18),(26,4),(45,24)))
    metrics, _ = build_measurement_metrics("curve", points, np.zeros((1,1)), spacing)
    assert metrics.length == pytest.approx(expected, abs=1e-8)
    assert metrics.unit == ("mm" if spacing else "px")


def test_open_curve_tightens_overshoot_but_never_quantifies_crossing_controls():
    def length(coords):
        return build_measurement_metrics("curve",tuple(MeasurementPoint(x,y) for x,y in coords),
                                         np.zeros((1,1)),(.4,.9))[0].length
    assert length([(0,0),(10,0),(10,10),(9.9,.1),(0,10)]) == pytest.approx(31.842519666729718)
    assert length([(0,0),(10,10),(0,10),(10,0)]) is None


def test_angle_measurement_uses_anisotropic_dicom_pixel_spacing() -> None:
    metrics, label_lines = build_measurement_metrics(
        "angle",
        (
            MeasurementPoint(x=2.0, y=0.0),
            MeasurementPoint(x=0.0, y=0.0),
            MeasurementPoint(x=2.0, y=2.0),
        ),
        np.zeros((4, 4), dtype=np.float32),
        (0.5, 2.0),
    )

    expected_angle = math.degrees(math.acos(1.0 / math.sqrt(17.0)))
    assert metrics.angle_degrees == pytest.approx(expected_angle)
    assert label_lines == (f"{expected_angle:.1f}\N{DEGREE SIGN}",)


def test_freeform_area_counts_enclosed_pixels_in_physical_square_millimetres() -> None:
    metrics, _ = build_measurement_metrics(
        "freeform",
        (
            MeasurementPoint(x=1.0, y=1.0),
            MeasurementPoint(x=5.0, y=1.0),
            MeasurementPoint(x=5.0, y=5.0),
            MeasurementPoint(x=1.0, y=5.0),
        ),
        np.full((8, 8), 42.0, dtype=np.float32),
        (0.5, 2.0),
    )

    assert metrics.width == pytest.approx(2.0)
    assert metrics.height == pytest.approx(8.0)
    assert metrics.area == pytest.approx(16.0)
    assert metrics.mean == pytest.approx(42.0)
