"""Spatial geometry: points, polygon zones and boundary-aware membership.

Conventions
-----------
* Points are image pixels ``(x, y)`` in the original frame, origin top-left.
* A zone is a simple (non-self-intersecting) polygon with at least three
  vertices and non-zero area.
* Membership uses the even-odd rule. Points exactly on an edge are treated as
  inside.
* ``hysteresis_px`` implements a spatial Schmitt trigger: entering requires the
  point to be inside the polygon, leaving requires it to be outside by more than
  the margin. This prevents one-pixel jitter from flickering zone membership.

These zones are operator-configured policy areas. They are **not** automatic
yellow-line recognition and carry no legal meaning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "GeometryError",
    "Point",
    "ZoneType",
    "PolygonZone",
    "polygon_area",
    "is_simple_polygon",
    "point_in_polygon",
    "distance_to_polygon_boundary",
]


class GeometryError(ValueError):
    """Raised for invalid geometry (too few points, self-intersection, ...)."""


class ZoneType(str, Enum):
    """Operator-configured policy category of a zone."""

    NO_STOPPING = "NO_STOPPING"
    NO_PARKING = "NO_PARKING"
    MONITOR_ONLY = "MONITOR_ONLY"


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.x) and math.isfinite(self.y)):
            raise GeometryError(f"point coordinates must be finite, got ({self.x}, {self.y})")

    def distance_to(self, other: Point) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


def polygon_area(points: tuple[Point, ...] | list[Point]) -> float:
    """Absolute shoelace area of a polygon."""
    if len(points) < 3:
        return 0.0
    total = 0.0
    for index in range(len(points)):
        current = points[index]
        following = points[(index + 1) % len(points)]
        total += current.x * following.y - following.x * current.y
    return abs(total) / 2.0


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def _on_segment(a: Point, b: Point, p: Point) -> bool:
    return (
        min(a.x, b.x) - 1e-12 <= p.x <= max(a.x, b.x) + 1e-12
        and min(a.y, b.y) - 1e-12 <= p.y <= max(a.y, b.y) + 1e-12
        and abs(_orientation(a, b, p)) <= 1e-9
    )


def _segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)
    if (o1 > 0) != (o2 > 0) or (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) <= 1e-9 and _on_segment(a, b, c):
        return True
    if abs(o2) <= 1e-9 and _on_segment(a, b, d):
        return True
    if abs(o3) <= 1e-9 and _on_segment(c, d, a):
        return True
    return bool(abs(o4) <= 1e-9 and _on_segment(c, d, b))


def is_simple_polygon(points: tuple[Point, ...] | list[Point]) -> bool:
    """True when no two non-adjacent edges intersect."""
    count = len(points)
    if count < 3:
        return False
    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        for j in range(i + 1, count):
            if j == i or (j + 1) % count == i or (i + 1) % count == j:
                continue
            c, d = points[j], points[(j + 1) % count]
            if _segments_intersect(a, b, c, d):
                return False
    return True


def point_in_polygon(point: Point, polygon: tuple[Point, ...] | list[Point]) -> bool:
    """Even-odd ray casting; boundary counts as inside."""
    count = len(polygon)
    if count < 3:
        return False
    inside = False
    for i in range(count):
        a = polygon[i]
        b = polygon[(i + 1) % count]
        if _on_segment(a, b, point):
            return True
        if (a.y > point.y) != (b.y > point.y):
            x_cross = a.x + (point.y - a.y) * (b.x - a.x) / (b.y - a.y)
            if point.x < x_cross:
                inside = not inside
    return inside


def distance_to_polygon_boundary(point: Point, polygon: tuple[Point, ...] | list[Point]) -> float:
    """Shortest Euclidean distance from ``point`` to any polygon edge."""
    if len(polygon) < 2:
        return math.inf
    best = math.inf
    for i in range(len(polygon)):
        a = polygon[i]
        b = polygon[(i + 1) % len(polygon)]
        dx, dy = b.x - a.x, b.y - a.y
        length_sq = dx * dx + dy * dy
        if length_sq <= 1e-12:
            best = min(best, point.distance_to(a))
            continue
        t = ((point.x - a.x) * dx + (point.y - a.y) * dy) / length_sq
        t = max(0.0, min(1.0, t))
        best = min(best, point.distance_to(Point(a.x + t * dx, a.y + t * dy)))
    return best


@dataclass(frozen=True, slots=True)
class PolygonZone:
    """A configured restricted-area polygon for one source."""

    zone_id: str
    name: str
    source_id: str
    points: tuple[Point, ...]
    zone_type: ZoneType = ZoneType.NO_STOPPING
    version: str = "1"
    hysteresis_px: float = 6.0
    resolution: tuple[int, int] | None = None
    #: Optional traffic-flow direction in image/world axes (e.g. (1, 0) or (0, -1)).
    #: Used only for lane-aligned headway estimation and queue reasoning.
    flow_direction: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not self.zone_id:
            raise GeometryError("zone_id must not be empty")
        if not self.source_id:
            raise GeometryError("source_id must not be empty")
        if len(self.points) < 3:
            raise GeometryError(
                f"zone '{self.zone_id}' needs at least 3 vertices, got {len(self.points)}"
            )
        if polygon_area(self.points) <= 1e-6:
            raise GeometryError(f"zone '{self.zone_id}' has zero area")
        if not is_simple_polygon(self.points):
            raise GeometryError(f"zone '{self.zone_id}' is self-intersecting")
        if self.hysteresis_px < 0:
            raise GeometryError("hysteresis_px must be >= 0")
        if self.resolution is not None:
            width, height = self.resolution
            if width <= 0 or height <= 0:
                raise GeometryError(
                    f"zone '{self.zone_id}' has invalid resolution {self.resolution}"
                )
        if self.flow_direction is not None:
            if len(self.flow_direction) != 2 or not all(
                math.isfinite(float(v)) for v in self.flow_direction
            ):
                raise GeometryError("flow_direction must be two finite numbers")
            if math.hypot(*self.flow_direction) <= 1e-9:
                raise GeometryError("flow_direction must be non-zero")

    # -- derived geometry --------------------------------------------------
    @property
    def area(self) -> float:
        return polygon_area(self.points)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        return (min(xs), min(ys), max(xs), max(ys))

    def contains(self, point: Point) -> bool:
        """Strict containment test (boundary counts as inside)."""
        return point_in_polygon(point, self.points)

    def signed_distance(self, point: Point) -> float:
        """Positive inside, negative outside, magnitude = distance to boundary."""
        distance = distance_to_polygon_boundary(point, self.points)
        return distance if self.contains(point) else -distance

    def contains_with_hysteresis(
        self, point: Point, was_inside: bool, margin_px: float | None = None
    ) -> bool:
        """Boundary-aware membership with a Schmitt trigger.

        Entering requires plain containment. Leaving requires the point to be
        outside by more than ``margin_px`` (defaults to ``hysteresis_px``). The
        margin therefore only delays exits, never invents entries.
        """
        margin = self.hysteresis_px if margin_px is None else margin_px
        signed = self.signed_distance(point)
        if was_inside:
            return signed > -abs(margin)
        return signed >= 0.0

    def resolution_matches(self, width: int, height: int) -> bool:
        return self.resolution is None or self.resolution == (width, height)
