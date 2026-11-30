"""Occlusion and track-fragmentation handling.

Two separate concerns:

1. **Gap accounting** for an existing candidate episode. A short gap keeps the
   episode alive but never extends *observed* stationary duration; a long gap
   terminates it conservatively as interrupted.
2. **Fragment association** (optional, disabled by default). When a track
   disappears and another appears nearby shortly after, the engine may continue
   the same episode — but only when the association is unambiguous. Ambiguity is
   never resolved by guessing, and no appearance/biometric features are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .geometry import Point

__all__ = ["GapClass", "GapAssessment", "classify_gap", "FragmentCandidate", "match_fragment"]


class GapClass(str, Enum):
    NONE = "none"
    SHORT = "short"
    LONG = "long"


@dataclass(frozen=True)
class GapAssessment:
    missing_s: float
    classification: GapClass
    continue_episode: bool
    reason: str


def classify_gap(missing_s: float, max_gap_s: float, close_gap_s: float) -> GapAssessment:
    """Classify an observation gap against policy tolerances."""
    if missing_s <= 0:
        return GapAssessment(0.0, GapClass.NONE, True, "no_gap")
    if missing_s <= max_gap_s:
        return GapAssessment(missing_s, GapClass.SHORT, True, "short_gap_tolerated")
    if missing_s <= close_gap_s:
        return GapAssessment(missing_s, GapClass.LONG, False, "long_gap_uncertain")
    return GapAssessment(missing_s, GapClass.LONG, False, "gap_exceeds_close_tolerance")


@dataclass(frozen=True)
class FragmentCandidate:
    track_id: int
    point: Point
    timestamp_s: float
    vehicle_class: str


def match_fragment(
    point: Point,
    timestamp_s: float,
    candidates: list[FragmentCandidate],
    *,
    max_gap_s: float,
    max_distance: float,
    vehicle_class: str,
) -> FragmentCandidate | None:
    """Return the unique plausible fragment continuation, or ``None``.

    Ambiguity (two or more plausible candidates) returns ``None``: the engine
    must not merge identities when it cannot prove the correspondence.
    """
    plausible = [
        candidate
        for candidate in candidates
        if candidate.timestamp_s > timestamp_s - max_gap_s
        and candidate.point.distance_to(point) <= max_distance
        and candidate.vehicle_class == vehicle_class
    ]
    if len(plausible) == 1:
        return plausible[0]
    return None
