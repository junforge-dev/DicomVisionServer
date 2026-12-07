from __future__ import annotations

from typing import TypeAlias
from functools import lru_cache
import math


Point2D: TypeAlias = tuple[float, float]

DEFAULT_SMOOTH_SAMPLES_PER_SEGMENT = 12


def build_smooth_path_points(
    points: tuple[Point2D, ...],
    *,
    close_path: bool = False,
    samples_per_segment: int = DEFAULT_SMOOTH_SAMPLES_PER_SEGMENT,
) -> tuple[Point2D, ...]:
    if len(points) < 2:
        return tuple(points)

    if not close_path:
        tension, path = _open_curve_plan(tuple(points))
        if not path or len(points) == 2 or samples_per_segment == 128:
            return path
    else:
        tension = 1.
    return _sample(points, close_path, max(1,int(samples_per_segment)), tension)


def _sample(points, close_path, sample_count, tension):
    sampled: list[Point2D] = [points[0]]
    segment_count = len(points) if close_path and len(points) > 2 else len(points) - 1

    for index in range(segment_count):
        start = points[index]
        end = points[(index + 1) % len(points)]
        previous = (
            points[(index - 1 + len(points)) % len(points)]
            if close_path and len(points) > 2
            else points[index - 1] if index else (2*start[0]-end[0], 2*start[1]-end[1])
        )
        next_point = (
            points[(index + 2) % len(points)]
            if close_path and len(points) > 2
            else points[index + 2] if index + 2 < len(points) else (2*end[0]-start[0], 2*end[1]-start[1])
        )
        control_point1 = (
            start[0] + tension*(end[0] - previous[0]) / 6.0,
            start[1] + tension*(end[1] - previous[1]) / 6.0,
        )
        control_point2 = (
            end[0] - tension*(next_point[0] - start[0]) / 6.0,
            end[1] - tension*(next_point[1] - start[1]) / 6.0,
        )

        for step in range(1, sample_count):
            sampled.append(_cubic_bezier_point(start, control_point1, control_point2, end, step / sample_count))
        sampled.append(end)

    return tuple(sampled)


def open_curve_pixel_path(points: tuple[Point2D, ...]) -> tuple[Point2D, ...]:
    return _open_curve_plan(points)[1]


def _mid(a, b):
    return ((a[0]+b[0])/2, (a[1]+b[1])/2)


def _distance_to_chord_squared(p, a, d):
    dx, dy = d[0]-a[0], d[1]-a[1]
    length = dx*dx+dy*dy
    t = min(1., max(0., ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/length)) if length else 0.
    return (p[0]-a[0]-t*dx)**2 + (p[1]-a[1]-t*dy)**2


@lru_cache(maxsize=16)
def freeform_pixel_boundary(vertices: tuple[Point2D, ...], mode: str = "polygon") -> tuple[Point2D, ...]:
    """Open vertex list of a closed boundary. Flatten at 0.001 source pixels, never in screen space."""
    if mode == "smooth" and len(vertices) > 4096:
        return ()
    points = tuple(p for i,p in enumerate(vertices) if not i or p != vertices[i-1])
    if len(points) > 1 and points[0] == points[-1]:
        points = points[:-1]
    if not is_simple_path(points, closed=True):
        return ()
    if mode == "polygon":
        return points
    area2 = math.fsum(a[0]*b[1]-a[1]*b[0] for a,b in zip(points,(*points[1:],points[0])))
    if mode != "smooth" or abs(area2) <= 2e-6:
        return ()
    n = len(points)
    for tension in (1.,.5,.25,.125,.0625,.03125,.015625):
        sampled = []
        for i, a in enumerate(points):
            prev, d, after = points[i-1], points[(i+1)%n], points[(i+2)%n]
            b = tuple(a[k]+tension*(d[k]-prev[k])/6 for k in (0,1))
            c = tuple(d[k]-tension*(after[k]-a[k])/6 for k in (0,1))
            stack = [(a,b,c,d,0)]
            while stack:
                a,b,c,d,depth = stack.pop()
                if max(_distance_to_chord_squared(b,a,d), _distance_to_chord_squared(c,a,d)) <= 1e-6:
                    if len(sampled) >= 4096:
                        return ()
                    sampled.append(a)
                elif depth == 16:
                    return ()
                else:
                    ab,bc,cd = _mid(a,b), _mid(b,c), _mid(c,d)
                    abc,bcd = _mid(ab,bc), _mid(bc,cd)
                    mid = _mid(abc,bcd)
                    stack.extend(((mid,bcd,cd,d,depth+1),(a,ab,abc,mid,depth+1)))
        if is_simple_path(sampled, closed=True):
            return tuple(sampled)
    return points


@lru_cache(maxsize=8)
def _open_curve_plan(points):
    if len(points) > 4096 or not is_simple_path(points, closed=False):
        return 0., ()
    if len(points) == 2:
        return 1., points
    steps = min(128,4096 // (len(points)-1))
    for tension in (1.,.5,.25,.125,.0625,.03125,.015625):
        samples = _sample(points,False,steps,tension)
        if is_simple_path(samples, closed=False):
            return tension, samples
    return 0., points


def is_simple_path(points, *, closed):
    n = len(points)
    if not (3 if closed else 2) <= n <= 16384 or not all(math.isfinite(x) and math.isfinite(y) for x,y in points):
        return False
    def side(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

    edges = []
    for i in range(n if closed else n-1):
        p, a, b = points[i-1], points[i], points[(i+1)%n]
        if a == b or ((closed or i) and abs(side(p,a,b)) <= 1e-12 and
                (a[0]-p[0])*(b[0]-a[0]) + (a[1]-p[1])*(b[1]-a[1]) < 0):
            return False
        edges.append((min(a[0],b[0]),max(a[0],b[0]),min(a[1],b[1]),max(a[1],b[1]),i,a,b))
    active = []
    epsilon = 1e-12 if closed else 0.
    for left,right,top,bottom,i,a,b in sorted(edges,key=lambda edge:edge[0]):
        active = [edge for edge in active if edge[0] >= left - 1e-9]
        for _,y0,y1,j,c,d in active:
            if abs(j-i)==1 or (closed and abs(j-i)==n-1) or y1<top-1e-9 or bottom<y0-1e-9:
                continue
            if side(a,b,c)*side(a,b,d)<=epsilon and side(c,d,a)*side(c,d,b)<=epsilon:
                return False
        active.append((right,top,bottom,i,a,b))
    return True


def _cubic_bezier_point(
    start: Point2D,
    control_point1: Point2D,
    control_point2: Point2D,
    end: Point2D,
    t: float,
) -> Point2D:
    mt = 1.0 - t
    mt2 = mt * mt
    t2 = t * t
    return (
        mt2 * mt * start[0] + 3.0 * mt2 * t * control_point1[0] + 3.0 * mt * t2 * control_point2[0] + t2 * t * end[0],
        mt2 * mt * start[1] + 3.0 * mt2 * t * control_point1[1] + 3.0 * mt * t2 * control_point2[1] + t2 * t * end[1],
    )
