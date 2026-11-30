"""Traffic-context classification from queue evidence.

The context layer answers one question: is there evidence that this stopped
vehicle is part of a queue rather than an isolated stop? It never decides that a
stop is legal or illegal, and it returns ``CONTEXT_UNKNOWN`` when the evidence is
insufficient instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .policies import IntelligencePolicy
from .queue import QueueEvidence

__all__ = ["ContextState", "ContextAssessment", "TrafficContextAnalyzer"]


class ContextState(str, Enum):
    """Context around a stationary vehicle."""

    ISOLATED_STOP = "ISOLATED_STOP"
    QUEUE_LIKELY = "QUEUE_LIKELY"
    TRAFFIC_MOVING = "TRAFFIC_MOVING"
    CONTEXT_UNKNOWN = "CONTEXT_UNKNOWN"


@dataclass(frozen=True)
class ContextAssessment:
    state: ContextState
    confidence: float
    evidence: QueueEvidence
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
            "queue": self.evidence.to_dict(),
        }


class TrafficContextAnalyzer:
    """Deterministic, explainable context rules over queue evidence.

    ``calibrated`` selects the unit-specific headway threshold; the two units are
    never mixed. Without neighbours the result is ``CONTEXT_UNKNOWN``: a missing
    detection is not evidence that the road ahead is empty.
    """

    def assess(
        self, evidence: QueueEvidence, policy: IntelligencePolicy, *, calibrated: bool
    ) -> ContextAssessment:
        if not evidence.available:
            return ContextAssessment(ContextState.CONTEXT_UNKNOWN, 0.0, evidence, evidence.reason)
        thresholds = policy.thresholds(calibrated)
        stationary = evidence.stationary_neighbors
        moving = evidence.moving_neighbors
        headway = evidence.min_headway

        if stationary >= policy.queue_min_neighbors:
            if headway is not None and headway <= thresholds.queue_headway:
                confidence = min(1.0, 0.5 + 0.15 * stationary)
                return ContextAssessment(
                    ContextState.QUEUE_LIKELY,
                    confidence,
                    evidence,
                    "multiple_stationary_neighbors_at_short_headway",
                )
            return ContextAssessment(
                ContextState.CONTEXT_UNKNOWN,
                0.3,
                evidence,
                "stationary_neighbors_too_far_apart_for_queue",
            )
        if stationary >= 1 and moving == 0:
            return ContextAssessment(
                ContextState.CONTEXT_UNKNOWN,
                0.3,
                evidence,
                "too_few_stationary_neighbors",
            )
        if stationary == 0 and moving >= 1:
            return ContextAssessment(
                ContextState.ISOLATED_STOP,
                min(0.9, 0.4 + 0.1 * moving),
                evidence,
                "neighbors_moving_past_stopped_subject",
            )
        return ContextAssessment(
            ContextState.CONTEXT_UNKNOWN, 0.0, evidence, "mixed_or_inconclusive_evidence"
        )
