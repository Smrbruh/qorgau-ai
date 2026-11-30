"""Explicit finite-state machine for a stopping episode.

States and transitions are defined here so they can be tested independently from
the engine. A candidate episode is always in exactly one state; transitions that
are not listed are programming errors.

::

    OUTSIDE_ZONE --> INSIDE_MOVING --> STOP_CANDIDATE --> STATIONARY
                            ^                |               |
                            |                v               v
                            +--------- INSIDE_MOVING   QUEUE_SUSPECTED
                                                             |
                                                             v
                                                      POTENTIAL_EVENT
                                                             |
                                                             v
                                                          CLOSED

    any state --> OBSERVATION_DEGRADED (gap / quality gate failure)
    any state --> CLOSED (zone exit, movement, expiry, stream end)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .context import ContextState
from .events import EventLifecycle, PotentialViolationEvent
from .geometry import PolygonZone
from .policies import IntelligencePolicy
from .quality import QualityAssessment
from .stationarity import StationarityEstimator

__all__ = ["EpisodeState", "ALLOWED_TRANSITIONS", "can_transition", "CandidateEpisode"]


class EpisodeState(str, Enum):
    OUTSIDE_ZONE = "OUTSIDE_ZONE"
    INSIDE_MOVING = "INSIDE_MOVING"
    STOP_CANDIDATE = "STOP_CANDIDATE"
    STATIONARY = "STATIONARY"
    QUEUE_SUSPECTED = "QUEUE_SUSPECTED"
    POTENTIAL_EVENT = "POTENTIAL_EVENT"
    OBSERVATION_DEGRADED = "OBSERVATION_DEGRADED"
    CLOSED = "CLOSED"


ALLOWED_TRANSITIONS: dict[EpisodeState, frozenset[EpisodeState]] = {
    EpisodeState.OUTSIDE_ZONE: frozenset({EpisodeState.INSIDE_MOVING, EpisodeState.CLOSED}),
    EpisodeState.INSIDE_MOVING: frozenset(
        {
            EpisodeState.STOP_CANDIDATE,
            EpisodeState.STATIONARY,
            EpisodeState.QUEUE_SUSPECTED,
            EpisodeState.POTENTIAL_EVENT,
            EpisodeState.OUTSIDE_ZONE,
            EpisodeState.OBSERVATION_DEGRADED,
            EpisodeState.CLOSED,
        }
    ),
    EpisodeState.STOP_CANDIDATE: frozenset(
        {
            EpisodeState.INSIDE_MOVING,
            EpisodeState.STATIONARY,
            EpisodeState.QUEUE_SUSPECTED,
            EpisodeState.OUTSIDE_ZONE,
            EpisodeState.OBSERVATION_DEGRADED,
            EpisodeState.CLOSED,
        }
    ),
    EpisodeState.STATIONARY: frozenset(
        {
            EpisodeState.INSIDE_MOVING,
            EpisodeState.STOP_CANDIDATE,
            EpisodeState.QUEUE_SUSPECTED,
            EpisodeState.POTENTIAL_EVENT,
            EpisodeState.OUTSIDE_ZONE,
            EpisodeState.OBSERVATION_DEGRADED,
            EpisodeState.CLOSED,
        }
    ),
    EpisodeState.QUEUE_SUSPECTED: frozenset(
        {
            EpisodeState.INSIDE_MOVING,
            EpisodeState.STATIONARY,
            EpisodeState.POTENTIAL_EVENT,
            EpisodeState.OUTSIDE_ZONE,
            EpisodeState.OBSERVATION_DEGRADED,
            EpisodeState.CLOSED,
        }
    ),
    EpisodeState.POTENTIAL_EVENT: frozenset(
        {
            EpisodeState.INSIDE_MOVING,
            EpisodeState.STATIONARY,
            EpisodeState.QUEUE_SUSPECTED,
            EpisodeState.OUTSIDE_ZONE,
            EpisodeState.OBSERVATION_DEGRADED,
            EpisodeState.CLOSED,
        }
    ),
    EpisodeState.OBSERVATION_DEGRADED: frozenset(
        {
            EpisodeState.INSIDE_MOVING,
            EpisodeState.STOP_CANDIDATE,
            EpisodeState.STATIONARY,
            EpisodeState.QUEUE_SUSPECTED,
            EpisodeState.POTENTIAL_EVENT,
            EpisodeState.OUTSIDE_ZONE,
            EpisodeState.CLOSED,
        }
    ),
    EpisodeState.CLOSED: frozenset(),
}


def can_transition(source: EpisodeState, target: EpisodeState) -> bool:
    return target in ALLOWED_TRANSITIONS[source]


@dataclass
class CandidateEpisode:
    """Mutable per-episode state owned by the engine."""

    source_id: str
    session_id: str
    track_id: int
    zone: PolygonZone
    policy: IntelligencePolicy
    calibrated: bool
    calibration_id: str | None
    stationarity: StationarityEstimator
    episode_index: int
    first_inside_s: float
    last_observed_s: float
    state: EpisodeState = EpisodeState.INSIDE_MOVING
    observations: int = 1
    context: ContextState = ContextState.CONTEXT_UNKNOWN
    context_confidence: float = 0.0
    context_reason: str = "not_evaluated"
    quality: QualityAssessment | None = None
    event: PotentialViolationEvent | None = None
    event_id: str | None = None
    last_signed_distance: float = 0.0
    transition_log: list[tuple[str, str, str]] = field(default_factory=list)
    termination_reason: str = ""

    @property
    def key(self) -> tuple[str, str, int, str]:
        return (self.source_id, self.session_id, self.track_id, self.zone.zone_id)

    @property
    def has_open_event(self) -> bool:
        return self.event is not None and self.event.lifecycle_status is EventLifecycle.OPEN

    def transition_to(self, target: EpisodeState, reason: str) -> bool:
        """Apply a transition if allowed; returns True when the state changed."""
        if target is self.state:
            return False
        if not can_transition(self.state, target):
            raise ValueError(
                f"illegal transition {self.state.value} -> {target.value} for "
                f"track {self.track_id} in zone '{self.zone.zone_id}': {reason}"
            )
        self.transition_log.append((self.state.value, target.value, reason))
        self.state = target
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "track_id": self.track_id,
            "zone_id": self.zone.zone_id,
            "observations": self.observations,
            "context": self.context.value,
            "event_id": self.event_id,
            "transitions": self.transition_log,
        }
