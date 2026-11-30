"""Potential violation event contract.

An event is a *potential* observation of a vehicle that appears to be stopping or
parked inside a configured restricted zone. It is never a legal verdict. Two
independent status fields are kept:

* ``lifecycle_status`` is owned by the engine (OPEN / CLOSED / INTERRUPTED);
* ``review_status`` starts at PENDING_REVIEW and can only be changed by an
  authorised human review operation. The engine never sets ACCEPTED/REJECTED.

Event ids are deterministic so offline replay of the same observations produces
the same ids, and unique across sessions/episodes because they include the source,
session, track, zone and episode start timestamp.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

__all__ = [
    "SCHEMA_VERSION",
    "EventLifecycle",
    "ReviewStatus",
    "PotentialViolationEvent",
    "make_event_id",
]


SCHEMA_VERSION = "1.0"


class EventLifecycle(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    INTERRUPTED = "INTERRUPTED"


class ReviewStatus(str, Enum):
    PENDING_REVIEW = "PENDING_REVIEW"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    INCONCLUSIVE = "INCONCLUSIVE"


def make_event_id(
    source_id: str, session_id: str, track_id: int, zone_id: str, start_s: float
) -> str:
    """Deterministic, collision-resistant id for one stopping episode."""
    payload = f"{source_id}|{session_id}|{track_id}|{zone_id}|{start_s:.6f}"
    return "evt_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class PotentialViolationEvent:
    """Typed, explainable potential event."""

    event_id: str
    source_id: str
    session_id: str
    zone_id: str
    zone_version: str
    track_id: int
    vehicle_class: str
    start_s: float
    last_observed_s: float
    observed_stationary_duration_s: float
    unobserved_duration_s: float
    elapsed_duration_s: float
    calibration_mode: str
    calibration_id: str | None
    motion_summary: Mapping[str, Any]
    contextual_state: str
    quality_summary: Mapping[str, Any]
    explanation: str
    evidence_references: tuple[str, ...] = ()
    lifecycle_status: EventLifecycle = EventLifecycle.OPEN
    review_status: ReviewStatus = ReviewStatus.PENDING_REVIEW
    termination_reason: str = ""
    end_s: float | None = None
    policy_id: str = "demo"
    policy_version: str = "1"
    schema_version: str = SCHEMA_VERSION
    revision: int = 1
    assessment: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for name in (
            "start_s",
            "last_observed_s",
            "observed_stationary_duration_s",
            "unobserved_duration_s",
            "elapsed_duration_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name in (
            "observed_stationary_duration_s",
            "unobserved_duration_s",
            "elapsed_duration_s",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be >= 0")
        if self.last_observed_s < self.start_s - 1e-6:
            raise ValueError("last_observed_s must be >= start_s")
        if self.end_s is not None and self.end_s < self.start_s - 1e-6:
            raise ValueError("end_s must be >= start_s")
        if self.observed_stationary_duration_s > self.elapsed_duration_s + 1e-6:
            raise ValueError("observed duration cannot exceed elapsed duration")
        if self.calibration_mode not in ("calibrated", "uncalibrated"):
            raise ValueError("calibration_mode must be calibrated or uncalibrated")
        if not self.zone_id or not self.source_id or not self.session_id:
            raise ValueError("event identity fields must not be empty")
        if self.review_status is not ReviewStatus.PENDING_REVIEW and not self.review_status:
            raise ValueError("invalid review status")

    # -- lifecycle ---------------------------------------------------------
    def with_update(self, **changes: Any) -> PotentialViolationEvent:
        """Return an updated copy with ``revision`` incremented."""
        changes.setdefault("revision", self.revision + 1)
        return replace(self, **changes)

    def close(
        self, *, timestamp_s: float, reason: str, interrupted: bool = False
    ) -> PotentialViolationEvent:
        return self.with_update(
            end_s=max(timestamp_s, self.start_s),
            lifecycle_status=EventLifecycle.INTERRUPTED if interrupted else EventLifecycle.CLOSED,
            termination_reason=reason,
        )

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "source_id": self.source_id,
            "session_id": self.session_id,
            "zone_id": self.zone_id,
            "zone_version": self.zone_version,
            "track_id": self.track_id,
            "vehicle_class": self.vehicle_class,
            "start_s": round(self.start_s, 6),
            "last_observed_s": round(self.last_observed_s, 6),
            "end_s": None if self.end_s is None else round(self.end_s, 6),
            "observed_stationary_duration_s": round(self.observed_stationary_duration_s, 3),
            "unobserved_duration_s": round(self.unobserved_duration_s, 3),
            "elapsed_duration_s": round(self.elapsed_duration_s, 3),
            "calibration_mode": self.calibration_mode,
            "calibration_id": self.calibration_id,
            "motion_summary": dict(self.motion_summary),
            "contextual_state": self.contextual_state,
            "quality_summary": dict(self.quality_summary),
            "explanation": self.explanation,
            "evidence_references": list(self.evidence_references),
            "lifecycle_status": self.lifecycle_status.value,
            "review_status": self.review_status.value,
            "termination_reason": self.termination_reason,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "revision": self.revision,
            "assessment": dict(self.assessment),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PotentialViolationEvent:
        return cls(
            event_id=str(payload["event_id"]),
            source_id=str(payload["source_id"]),
            session_id=str(payload["session_id"]),
            zone_id=str(payload["zone_id"]),
            zone_version=str(payload.get("zone_version", "1")),
            track_id=int(payload["track_id"]),
            vehicle_class=str(payload["vehicle_class"]),
            start_s=float(payload["start_s"]),
            last_observed_s=float(payload["last_observed_s"]),
            observed_stationary_duration_s=float(payload["observed_stationary_duration_s"]),
            unobserved_duration_s=float(payload["unobserved_duration_s"]),
            elapsed_duration_s=float(payload["elapsed_duration_s"]),
            calibration_mode=str(payload["calibration_mode"]),
            calibration_id=payload.get("calibration_id"),
            motion_summary=dict(payload.get("motion_summary", {})),
            contextual_state=str(payload.get("contextual_state", "CONTEXT_UNKNOWN")),
            quality_summary=dict(payload.get("quality_summary", {})),
            explanation=str(payload.get("explanation", "")),
            evidence_references=tuple(payload.get("evidence_references", ())),
            lifecycle_status=EventLifecycle(payload.get("lifecycle_status", "OPEN")),
            review_status=ReviewStatus(payload.get("review_status", "PENDING_REVIEW")),
            termination_reason=str(payload.get("termination_reason", "")),
            end_s=None if payload.get("end_s") is None else float(payload["end_s"]),
            policy_id=str(payload.get("policy_id", "demo")),
            policy_version=str(payload.get("policy_version", "1")),
            revision=int(payload.get("revision", 1)),
            assessment=dict(payload.get("assessment", {})),
        )
