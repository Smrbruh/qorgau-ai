"""Neighbour collection and queue evidence for traffic-context reasoning.

A stopped vehicle is not automatically a violation: it may be waiting behind other
vehicles, in a queue, at a light, or for a legal reason. This module gathers the
evidence needed to say *something* about the neighbourhood, and nothing more.

Rules encoded here:

* A queue requires several stationary neighbours at short headway, not just one
  nearby box.
* Headway is measured along the configured flow direction when available; plain
  Euclidean distance is used otherwise and flagged as less reliable.
* Missing neighbours are **not** evidence of an empty road: ``available=False``
  is returned and the context layer must report ``CONTEXT_UNKNOWN``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

from .geometry import Point

__all__ = ["Neighbor", "QueueEvidence", "collect_neighbors", "analyse_queue"]


@dataclass(frozen=True, slots=True)
class Neighbor:
    """Observation of another track used for context reasoning."""

    track_id: int
    point: Point
    speed: float
    stationary: bool
    direction: tuple[float, float] | None = None

    @property
    def position(self) -> Point:
        return self.point


@dataclass(frozen=True, slots=True)
class QueueEvidence:
    """Evidence about the neighbourhood of one stationary subject."""

    available: bool
    neighbor_count: int
    stationary_neighbors: int
    moving_neighbors: int
    min_headway: float | None
    median_headway: float | None
    aligned_neighbors: int
    unit: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "available": self.available,
            "neighbors": self.neighbor_count,
            "stationary_neighbors": self.stationary_neighbors,
            "moving_neighbors": self.moving_neighbors,
            "min_headway": None if self.min_headway is None else round(self.min_headway, 3),
            "median_headway": None
            if self.median_headway is None
            else round(self.median_headway, 3),
            "aligned_neighbors": self.aligned_neighbors,
            "unit": self.unit,
            "reason": self.reason,
        }


def _headway(
    subject: Point,
    neighbor: Point,
    direction: tuple[float, float] | None,
    aligned: bool,
) -> float:
    dx = neighbor.x - subject.x
    dy = neighbor.y - subject.y
    if direction is None or not aligned:
        return math.hypot(dx, dy)
    norm = math.hypot(*direction)
    if norm <= 1e-9:
        return math.hypot(dx, dy)
    # Longitudinal component along the flow direction (sign ignored).
    return abs((dx * direction[0] + dy * direction[1]) / norm)


def collect_neighbors(
    subject: Point,
    neighbors: Iterable[Neighbor],
    radius: float,
    direction: tuple[float, float] | None = None,
    *,
    exclude_track_id: int | None = None,
) -> list[tuple[Neighbor, float, bool]]:
    """Return ``(neighbor, headway, aligned)`` tuples inside ``radius``.

    ``aligned`` is True when the neighbour lies in the forward/backward cone of
    the configured flow direction (|angle| <= 45 degrees), or always True when no
    direction is configured (then headway is Euclidean and less reliable).
    """
    gathered: list[tuple[Neighbor, float, bool]] = []
    if radius <= 0:
        return gathered
    norm = None if direction is None else math.hypot(*direction)
    for neighbor in neighbors:
        if neighbor.track_id == exclude_track_id:
            continue
        distance = math.hypot(neighbor.point.x - subject.x, neighbor.point.y - subject.y)
        if distance > radius:
            continue
        aligned = True
        if direction is not None and norm and norm > 1e-9:
            dx = neighbor.point.x - subject.x
            dy = neighbor.point.y - subject.y
            if distance > 1e-9:
                cosine = (dx * direction[0] + dy * direction[1]) / (distance * norm)
                # Ahead or behind both count: queue members can be in front of or
                # behind the subject along the flow axis.
                aligned = abs(cosine) >= 0.707  # within ~45 degrees of the flow axis
        gathered.append((neighbor, _headway(subject, neighbor.point, direction, aligned), aligned))
    return gathered


class NeighborIndex:
    """Frame-local radius grid in the same coordinates as the motion estimator."""

    grid_min_tracks = 32

    def __init__(self, neighbors: Iterable[Neighbor]) -> None:
        self._observations = neighbors
        self._grids: dict[float, dict[tuple[int, int], list[Neighbor]]] = {}

    @cached_property
    def neighbors(self) -> list[Neighbor]:
        return list(self._observations)

    def collect(
        self, subject: Point, track_id: int, radius: float, direction: tuple[float, float] | None
    ) -> list[tuple[Neighbor, float, bool]]:
        records = self.neighbors
        nearby: Iterable[Neighbor] = records
        if len(records) >= self.grid_min_tracks and math.isfinite(radius) and radius > 0:
            grid = self._grids.get(radius)
            if grid is None:
                grid = {}
                for neighbor in records:
                    key = (
                        math.floor(neighbor.point.x / radius),
                        math.floor(neighbor.point.y / radius),
                    )
                    grid.setdefault(key, []).append(neighbor)
                self._grids[radius] = grid
            x_low, x_high = (math.floor((subject.x + d) / radius) for d in (-radius, radius))
            y_low, y_high = (math.floor((subject.y + d) / radius) for d in (-radius, radius))
            nearby = (
                neighbor
                for x in range(x_low, x_high + 1)
                for y in range(y_low, y_high + 1)
                for neighbor in grid.get((x, y), ())
            )
        return collect_neighbors(
            subject,
            nearby,
            radius,
            direction,
            exclude_track_id=track_id,
        )


def analyse_queue(
    gathered: list[tuple[Neighbor, float, bool]],
    *,
    headway_threshold: float,
    unit: str,
    min_neighbors: int,
    neighbour_available: bool = True,
) -> QueueEvidence:
    """Summarise queue evidence from collected neighbours."""
    if not neighbour_available:
        return QueueEvidence(
            available=False,
            neighbor_count=0,
            stationary_neighbors=0,
            moving_neighbors=0,
            min_headway=None,
            median_headway=None,
            aligned_neighbors=0,
            unit=unit,
            reason="no_neighbour_observations",
        )
    counts = len(gathered)
    stationary = [item for item in gathered if item[0].stationary and item[2]]
    moving = [item for item in gathered if not item[0].stationary and item[2]]
    aligned = [item for item in gathered if item[2]]
    headways = sorted(item[1] for item in gathered)
    close_stationary = [item for item in stationary if item[1] <= headway_threshold]
    median_headway = headways[len(headways) // 2] if headways else None
    min_headway = headways[0] if headways else None
    if not gathered:
        reason = "no_neighbors_within_radius"
    elif len(close_stationary) >= min_neighbors:
        reason = "multiple_stationary_neighbors_at_short_headway"
    elif stationary and len(stationary) < min_neighbors:
        reason = "too_few_stationary_neighbors"
    elif moving:
        reason = "neighbors_moving"
    else:
        reason = "inconclusive"
    return QueueEvidence(
        available=True,
        neighbor_count=counts,
        stationary_neighbors=len(stationary),
        moving_neighbors=len(moving),
        min_headway=min_headway,
        median_headway=median_headway,
        aligned_neighbors=len(aligned),
        unit=unit,
        reason=reason,
    )
