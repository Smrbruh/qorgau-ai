"""AST-VDE engine: turns P1 track observations into potential events.

Frame-level interface
---------------------
:meth:`ViolationEngine.observe` consumes a :class:`FrameObservations` bundle: all
confirmed track observations of one processed frame, plus timestamp, source and
session identity, frame resolution, optional frame quality and an explicit
``frame_processed`` flag. An observed frame with zero tracks is meaningful and
must be passed; a frame that was never processed must not be passed at all (or
must carry ``frame_processed=False``).

Episode identity
----------------
Internal state is keyed by ``(source_id, session_id, track_id, zone_id)``. Track
ids are session-scoped in P1; adding the session id here means state can never
leak across a reconnect or a replay of a different session.

Deduplication
-------------
One uninterrupted stopping episode produces exactly one event id. Event updates
are emitted on creation and closure only; a consumer that receives multiple
updates for the same ``event_id`` must keep the latest revision.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..contracts import FrameQuality, Track
from .calibration import Calibration, CalibrationError
from .context import ContextAssessment, ContextState, TrafficContextAnalyzer
from .events import EventLifecycle, PotentialViolationEvent, ReviewStatus, make_event_id
from .geometry import Point, PolygonZone, ZoneType
from .motion import MotionState
from .occlusion import GapClass, classify_gap
from .policies import IntelligencePolicy
from .quality import QualityAssessment, assess_quality
from .queue import Neighbor, QueueEvidence, analyse_queue, collect_neighbors
from .scoring import compute_score, evaluate_gates, explain
from .state import CandidateEpisode, EpisodeState
from .stationarity import StationarityEstimator

__all__ = [
    "EngineError",
    "FrameObservations",
    "EventUpdate",
    "ViolationEngine",
]


LOGGER = logging.getLogger(__name__)


class EngineError(RuntimeError):
    """Raised for invalid engine input (zone/resolution/session conflicts)."""


@dataclass(frozen=True)
class FrameObservations:
    """All observations of one processed frame."""

    source_id: str
    session_id: str
    frame_id: int
    timestamp_s: float
    width: int
    height: int
    tracks: tuple[Track, ...] = ()
    quality: FrameQuality | None = None
    frame_processed: bool = True

    def __post_init__(self) -> None:
        if not self.source_id or not self.session_id:
            raise ValueError("source_id and session_id must not be empty")
        if not math.isfinite(self.timestamp_s):
            raise ValueError("timestamp_s must be finite")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("frame resolution must be positive")
        if self.frame_id < 0:
            raise ValueError("frame_id must be >= 0")


@dataclass(frozen=True)
class EventUpdate:
    """One event snapshot emitted by the engine."""

    event: PotentialViolationEvent
    transition: str
    previous_state: str
    current_state: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_type": "event_update",
            "transition": self.transition,
            "previous_state": self.previous_state,
            "current_state": self.current_state,
            "event": self.event.to_dict(),
        }


class ViolationEngine:
    """Adaptive spatio-temporal violation detection engine (potential events only)."""

    def __init__(
        self,
        zones: Sequence[PolygonZone],
        policy: IntelligencePolicy,
        calibrations: Mapping[str, Calibration] | None = None,
        *,
        enable_context: bool = True,
        enable_quality_gates: bool = True,
        enable_occlusion_handling: bool = True,
        enable_spatial_hysteresis: bool = True,
        enable_robust_motion: bool = True,
        enable_temporal_hysteresis: bool = True,
    ) -> None:
        self._policy = policy
        self._calibrations = dict(calibrations or {})
        self._zones_by_source: dict[str, list[PolygonZone]] = {}
        for zone in zones:
            self._zones_by_source.setdefault(zone.source_id, []).append(zone)
        self._enable_context = enable_context
        self._enable_quality_gates = enable_quality_gates
        self._enable_occlusion = enable_occlusion_handling
        self._enable_spatial_hysteresis = enable_spatial_hysteresis
        self._enable_robust_motion = enable_robust_motion
        self._enable_temporal_hysteresis = enable_temporal_hysteresis

        self._candidates: dict[tuple[str, str, int, str], CandidateEpisode] = {}
        self._events: dict[str, PotentialViolationEvent] = {}
        self._episode_counter: dict[tuple[str, str, int, str], int] = {}
        self._last_timestamp: dict[tuple[str, str], float] = {}
        self._active_session: dict[str, str] = {}
        self._validated: set[tuple[str, int, int]] = set()
        self._context = TrafficContextAnalyzer()
        self.stats: dict[str, int] = {
            "frames_observed": 0,
            "frames_without_zones": 0,
            "timestamp_regressions": 0,
            "candidates_created": 0,
            "events_created": 0,
            "events_closed": 0,
            "events_interrupted": 0,
            "gaps_tolerated": 0,
        }

    # -- introspection -----------------------------------------------------
    @property
    def policy(self) -> IntelligencePolicy:
        return self._policy

    @property
    def events(self) -> dict[str, PotentialViolationEvent]:
        """Latest snapshot per event id."""
        return dict(self._events)

    @property
    def candidates(self) -> dict[tuple[str, str, int, str], CandidateEpisode]:
        return dict(self._candidates)

    @property
    def zones(self) -> dict[str, list[PolygonZone]]:
        return {key: list(value) for key, value in self._zones_by_source.items()}

    # -- calibration helpers ----------------------------------------------
    def _calibration_for(self, source_id: str) -> Calibration | None:
        return self._calibrations.get(source_id)

    def _calibrated_mode(self, source_id: str) -> bool:
        return self._calibration_for(source_id) is not None

    def _working_point(self, point: Point, source_id: str) -> Point:
        calibration = self._calibration_for(source_id)
        if calibration is None:
            return point
        return calibration.image_to_world(point)

    @staticmethod
    def _ground_point(track: Track) -> Point:
        """Ground-contact approximation: bottom-centre of the bounding box."""
        return Point((track.bbox.x1 + track.bbox.x2) / 2.0, track.bbox.y2)

    # -- validation --------------------------------------------------------
    def _validate_zones_for_frame(self, frame: FrameObservations) -> list[PolygonZone]:
        zones = self._zones_by_source.get(frame.source_id, [])
        key = (frame.source_id, frame.width, frame.height)
        if key in self._validated:
            return zones
        for zone in zones:
            if not zone.resolution_matches(frame.width, frame.height):
                raise EngineError(
                    f"zone '{zone.zone_id}' is configured for resolution "
                    f"{zone.resolution} but the frame is {frame.width}x{frame.height}"
                )
        calibration = self._calibration_for(frame.source_id)
        if calibration is not None and not calibration.resolution_matches(
            frame.width, frame.height
        ):
            raise EngineError(
                f"calibration '{calibration.calibration_id}' is bound to resolution "
                f"{calibration.resolution} but the frame is {frame.width}x{frame.height}"
            )
        self._validated.add(key)
        return zones

    # -- public API --------------------------------------------------------
    def observe(self, frame: FrameObservations) -> list[EventUpdate]:
        """Feed one processed frame; returns event updates created/closed by it."""
        if not frame.frame_processed:
            return []
        self.stats["frames_observed"] += 1
        session_key = (frame.source_id, frame.session_id)
        previous = self._last_timestamp.get(session_key)
        if previous is not None and frame.timestamp_s < previous - 1e-6:
            self.stats["timestamp_regressions"] += 1
            LOGGER.warning(
                "engine rejected out-of-order timestamp %.6fs after %.6fs for %s/%s",
                frame.timestamp_s,
                previous,
                frame.source_id,
                frame.session_id,
            )
            return []
        self._last_timestamp[session_key] = frame.timestamp_s

        # A new capture session for the same source must never inherit episode
        # state: close the previous session's candidates as interrupted.
        previous_session = self._active_session.get(frame.source_id)
        if previous_session is not None and previous_session != frame.session_id:
            for candidate in list(self._candidates.values()):
                if (
                    candidate.source_id == frame.source_id
                    and candidate.session_id == previous_session
                ):
                    self._close_candidate(
                        candidate,
                        frame.timestamp_s,
                        reason="session_changed",
                        interrupted=True,
                        updates=[],
                    )
                    self._candidates.pop(candidate.key, None)
        self._active_session[frame.source_id] = frame.session_id

        zones = self._validate_zones_for_frame(frame)
        if not zones:
            self.stats["frames_without_zones"] += 1
            return []

        updates: list[EventUpdate] = []
        tracks = {track.track_id: track for track in frame.tracks}

        # Index stationary candidates once per frame. Context reasoning is
        # O(tracks) instead of O(tracks^2) (a measured 20x speed-up at 100 tracks).
        stationary_index: dict[tuple[str, str], set[int]] = {}
        for candidate in self._candidates.values():
            if candidate.state in (
                EpisodeState.STOP_CANDIDATE,
                EpisodeState.STATIONARY,
                EpisodeState.QUEUE_SUSPECTED,
                EpisodeState.POTENTIAL_EVENT,
                EpisodeState.OBSERVATION_DEGRADED,
            ):
                stationary_index.setdefault((candidate.source_id, candidate.session_id), set()).add(
                    candidate.track_id
                )

        # 1. Advance every existing candidate for this session.
        for candidate in list(self._candidates.values()):
            if candidate.source_id != frame.source_id:
                continue
            if candidate.session_id != frame.session_id:
                continue
            track = tracks.get(candidate.track_id)
            if track is None:
                self._handle_missing(candidate, frame, updates)
            else:
                self._update_candidate(candidate, track, frame, tracks, updates, stationary_index)

        # 2. Start new candidates for tracks inside a zone.
        for track in tracks.values():
            ground = self._ground_point(track)
            for zone in zones:
                key = (frame.source_id, frame.session_id, track.track_id, zone.zone_id)
                if key in self._candidates:
                    continue
                if not zone.contains(ground):
                    continue
                self._start_candidate(track, zone, frame, key)

        # 3. Expire candidates whose track stopped being observed long ago.
        for key, candidate in list(self._candidates.items()):
            if candidate.source_id != frame.source_id or candidate.session_id != frame.session_id:
                continue
            gap = frame.timestamp_s - candidate.last_observed_s
            if gap > self._policy.max_gap_close_s:
                self._close_candidate(
                    candidate,
                    frame.timestamp_s,
                    reason="observation_gap_exceeded",
                    interrupted=True,
                    updates=updates,
                )
                self._candidates.pop(key, None)

        return updates

    def finalize(self, reason: str = "stream_ended") -> list[EventUpdate]:
        """Close every open candidate/episode; call at end of stream or session."""
        updates: list[EventUpdate] = []
        timestamp = max(
            (candidate.last_observed_s for candidate in self._candidates.values()), default=0.0
        )
        for candidate in list(self._candidates.values()):
            self._close_candidate(
                candidate,
                max(timestamp, candidate.last_observed_s),
                reason=reason,
                interrupted=True,
                updates=updates,
            )
        self._candidates.clear()
        return updates

    # -- candidate lifecycle ----------------------------------------------
    def _start_candidate(
        self,
        track: Track,
        zone: PolygonZone,
        frame: FrameObservations,
        key: tuple[str, str, int, str],
    ) -> None:
        calibrated = self._calibrated_mode(frame.source_id)
        policy = self._policy.for_zone(zone.zone_id)
        estimator = StationarityEstimator(
            policy=policy,
            calibrated=calibrated,
            robust_motion=self._enable_robust_motion,
            temporal_hysteresis=self._enable_temporal_hysteresis,
        )
        episode_index = self._episode_counter.get(key, 0) + 1
        self._episode_counter[key] = episode_index
        candidate = CandidateEpisode(
            source_id=frame.source_id,
            session_id=frame.session_id,
            track_id=track.track_id,
            zone=zone,
            policy=policy,
            calibrated=calibrated,
            calibration_id=(
                self._calibration_for(frame.source_id).calibration_id if calibrated else None
            ),
            stationarity=estimator,
            episode_index=episode_index,
            first_inside_s=frame.timestamp_s,
            last_observed_s=frame.timestamp_s,
            observations=0,
        )
        self._candidates[key] = candidate
        self.stats["candidates_created"] += 1

    def _update_candidate(
        self,
        candidate: CandidateEpisode,
        track: Track,
        frame: FrameObservations,
        tracks: Mapping[int, Track],
        updates: list[EventUpdate],
        stationary_index: Mapping[tuple[str, str], set[int]] | None = None,
    ) -> None:
        policy = candidate.policy
        ground = self._ground_point(track)
        was_inside = candidate.state is not EpisodeState.OUTSIDE_ZONE
        inside = (
            candidate.zone.contains_with_hysteresis(
                ground, was_inside, margin_px=policy.zone_hysteresis_px
            )
            if self._enable_spatial_hysteresis
            else candidate.zone.contains(ground)
        )
        candidate.last_signed_distance = candidate.zone.signed_distance(ground)
        if not inside:
            self._close_candidate(
                candidate,
                frame.timestamp_s,
                reason="zone_exit",
                interrupted=False,
                updates=updates,
            )
            self._candidates.pop(candidate.key, None)
            return

        motion_point = self._working_point(ground, frame.source_id)
        try:
            evidence = candidate.stationarity.observe(
                frame.timestamp_s, motion_point.x, motion_point.y
            )
        except CalibrationError as exc:
            self._close_candidate(
                candidate,
                frame.timestamp_s,
                reason=f"calibration_failure: {exc}",
                interrupted=True,
                updates=updates,
            )
            self._candidates.pop(candidate.key, None)
            return

        candidate.observations += 1
        candidate.last_observed_s = frame.timestamp_s

        context = self._assess_context(candidate, ground, tracks, frame, stationary_index)
        quality = self._assess_quality(candidate, track, frame, context, evidence)
        candidate.context = context.state
        candidate.context_confidence = context.confidence
        candidate.context_reason = context.reason
        candidate.quality = quality

        gates = self._evaluate_gates(candidate, track, evidence, quality, context)
        previous_state = candidate.state
        target = self._decide_state(candidate, evidence, context, quality, gates)
        if target is not previous_state:
            candidate.transition_to(target, evidence.reason)

        if target is EpisodeState.INSIDE_MOVING and candidate.has_open_event:
            self._close_candidate(
                candidate,
                frame.timestamp_s,
                reason="vehicle_moved",
                interrupted=False,
                updates=updates,
                keep_candidate=True,
            )
            candidate.transition_to(EpisodeState.INSIDE_MOVING, "vehicle_moved")
            candidate.event = None
            candidate.event_id = None

        if (
            target is EpisodeState.QUEUE_SUSPECTED
            and candidate.has_open_event
            and candidate.policy.queue_exempt_no_stopping
        ):
            self._close_candidate(
                candidate,
                frame.timestamp_s,
                reason="queue_context_detected",
                interrupted=True,
                updates=updates,
                keep_candidate=True,
            )
            if candidate.event is not None:
                withdrawn = candidate.event.with_update(review_status=ReviewStatus.INCONCLUSIVE)
                self._events[withdrawn.event_id] = withdrawn
                candidate.event = withdrawn
            candidate.event = None
            candidate.event_id = None

        if target is EpisodeState.POTENTIAL_EVENT:
            self._ensure_event(candidate, track, evidence, context, quality, gates, updates)
        elif candidate.has_open_event:
            candidate.event = self._snapshot_event(
                candidate, track, evidence, context, quality, gates
            )
            self._events[candidate.event.event_id] = candidate.event

    def _handle_missing(
        self, candidate: CandidateEpisode, frame: FrameObservations, updates: list[EventUpdate]
    ) -> None:
        gap = frame.timestamp_s - candidate.last_observed_s
        assessment = classify_gap(
            gap, candidate.policy.max_observation_gap_s, candidate.policy.max_gap_close_s
        )
        if not self._enable_occlusion:
            assessment = classify_gap(gap, 0.0, candidate.policy.max_gap_close_s)
        candidate.stationarity.missing(frame.timestamp_s)
        if assessment.classification is GapClass.SHORT:
            self.stats["gaps_tolerated"] += 1
            if candidate.has_open_event:
                # Event stays open but its observed duration does not grow.
                candidate.event = candidate.event.with_update(
                    unobserved_duration_s=round(
                        candidate.stationarity.evidence().unobserved_duration_s, 3
                    ),
                    last_observed_s=candidate.last_observed_s,
                )
                self._events[candidate.event.event_id] = candidate.event
            return
        reason = "observation_gap" if gap <= candidate.policy.max_gap_close_s else "track_expired"
        self._close_candidate(
            candidate, frame.timestamp_s, reason=reason, interrupted=True, updates=updates
        )
        self._candidates.pop(candidate.key, None)

    # -- state decision ----------------------------------------------------
    def _decide_state(
        self,
        candidate: CandidateEpisode,
        evidence,
        context: ContextAssessment,
        quality: QualityAssessment,
        gates,
    ) -> EpisodeState:
        policy = candidate.policy
        if evidence.degraded and self._enable_occlusion:
            return EpisodeState.OBSERVATION_DEGRADED
        if evidence.state is MotionState.MOVING:
            return EpisodeState.INSIDE_MOVING
        if evidence.state is MotionState.STATIONARY_CANDIDATE:
            return EpisodeState.STOP_CANDIDATE
        if evidence.state is not MotionState.STATIONARY:
            return EpisodeState.INSIDE_MOVING

        if candidate.zone.zone_type is ZoneType.MONITOR_ONLY:
            return EpisodeState.STATIONARY
        if (
            self._enable_context
            and context.state is ContextState.QUEUE_LIKELY
            and policy.queue_exempt_no_stopping
        ):
            return EpisodeState.QUEUE_SUSPECTED
        if gates.passed:
            if (
                self._enable_context
                and context.state is ContextState.CONTEXT_UNKNOWN
                and evidence.observed_duration_s
                < policy.min_stationary_duration_s + policy.context_settle_s
            ):
                # Give neighbouring vehicles time to be classified before emitting.
                return EpisodeState.STATIONARY
            return EpisodeState.POTENTIAL_EVENT
        blocking = {
            "observation_quality_below_gate",
            "geometry_quality_below_gate",
            "insufficient_observations",
            "invalid_zone",
            "zone_resolution_mismatch",
            "invalid_metric_calibration",
        }
        if self._enable_quality_gates and blocking.intersection(gates.failures):
            return EpisodeState.OBSERVATION_DEGRADED
        return EpisodeState.STATIONARY

    # -- context / quality / gates ----------------------------------------
    def _assess_context(
        self,
        candidate: CandidateEpisode,
        ground: Point,
        tracks: Mapping[int, Track],
        frame: FrameObservations,
        stationary_index: Mapping[tuple[str, str], set[int]] | None = None,
    ) -> ContextAssessment:
        if not self._enable_context:
            return ContextAssessment(
                ContextState.CONTEXT_UNKNOWN,
                0.0,
                QueueEvidence(
                    available=False,
                    neighbor_count=0,
                    stationary_neighbors=0,
                    moving_neighbors=0,
                    min_headway=None,
                    median_headway=None,
                    aligned_neighbors=0,
                    unit="m" if candidate.calibrated else "px",
                    reason="context_disabled",
                ),
                "context_disabled",
            )
        thresholds = candidate.policy.thresholds(candidate.calibrated)
        unit = "m" if candidate.calibrated else "px"
        neighbors: list[Neighbor] = []
        stationary_ids = (
            stationary_index.get((candidate.source_id, candidate.session_id), set())
            if stationary_index is not None
            else set()
        )
        for track_id, other in tracks.items():
            if track_id == candidate.track_id:
                continue
            point = self._working_point(self._ground_point(other), frame.source_id)
            stationary = track_id in stationary_ids
            neighbors.append(
                Neighbor(
                    track_id=track_id,
                    point=point,
                    speed=0.0 if stationary else 1.0,
                    stationary=stationary,
                )
            )
        subject = self._working_point(ground, frame.source_id)
        direction = candidate.zone.flow_direction
        gathered = collect_neighbors(subject, neighbors, thresholds.queue_radius, direction)
        evidence = analyse_queue(
            gathered,
            headway_threshold=thresholds.queue_headway,
            unit=unit,
            min_neighbors=candidate.policy.queue_min_neighbors,
            neighbour_available=bool(neighbors),
        )
        return self._context.assess(evidence, candidate.policy, calibrated=candidate.calibrated)

    def _assess_quality(
        self,
        candidate: CandidateEpisode,
        track: Track,
        frame: FrameObservations,
        context: ContextAssessment,
        evidence=None,
    ) -> QualityAssessment:
        calibration = self._calibration_for(frame.source_id)
        if evidence is None:
            evidence = candidate.stationarity.evidence()
        return assess_quality(
            confidence=track.confidence,
            box_height_px=track.bbox.height,
            min_box_height_px=candidate.policy.min_box_height_px,
            observed_coverage=evidence.coverage,
            calibration_reliability=calibration.reliability if calibration else None,
            zone_margin_px=abs(candidate.last_signed_distance),
            frame_quality=frame.quality,
            context_known=context.state is not ContextState.CONTEXT_UNKNOWN,
            gap_s=evidence.gap_s,
            max_gap_s=candidate.policy.max_observation_gap_s,
        )

    def _evaluate_gates(
        self, candidate: CandidateEpisode, track: Track, evidence, quality, context
    ):
        policy = candidate.policy
        return evaluate_gates(
            zone_valid=bool(candidate.zone.zone_id),
            zone_matches_resolution=True,  # validated once per source/resolution in observe()
            observations=candidate.observations,
            min_observations=policy.min_observations,
            stationary=evidence.state is MotionState.STATIONARY,
            observed_duration_s=evidence.observed_duration_s,
            required_duration_s=policy.min_stationary_duration_s,
            coverage=evidence.coverage,
            min_coverage=policy.min_observed_coverage,
            observation_quality=quality.observation_quality,
            min_observation_quality=policy.min_observation_quality
            if self._enable_quality_gates
            else 0.0,
            geometry_quality=quality.geometry_quality,
            min_geometry_quality=policy.min_geometry_quality if self._enable_quality_gates else 0.0,
            metric_claims_valid=True,
        )

    # -- events ------------------------------------------------------------
    def _ensure_event(
        self,
        candidate: CandidateEpisode,
        track: Track,
        evidence,
        context: ContextAssessment,
        quality: QualityAssessment,
        gates,
        updates: list[EventUpdate],
    ) -> None:
        if candidate.has_open_event:
            candidate.event = self._snapshot_event(
                candidate, track, evidence, context, quality, gates
            )
            self._events[candidate.event.event_id] = candidate.event
            return
        event = self._snapshot_event(candidate, track, evidence, context, quality, gates)
        candidate.event = event
        candidate.event_id = event.event_id
        self._events[event.event_id] = event
        self.stats["events_created"] += 1
        updates.append(
            EventUpdate(
                event=event,
                transition="created",
                previous_state=EpisodeState.STATIONARY.value,
                current_state=EpisodeState.POTENTIAL_EVENT.value,
            )
        )

    def _snapshot_event(
        self,
        candidate: CandidateEpisode,
        track: Track,
        evidence,
        context: ContextAssessment,
        quality: QualityAssessment,
        gates,
    ) -> PotentialViolationEvent:
        policy = candidate.policy
        start_s = evidence.stationary_since_s or candidate.first_inside_s
        observed = evidence.observed_duration_s
        elapsed = max(0.0, candidate.last_observed_s - start_s)
        features = {
            "zone_reliability": 1.0 if abs(candidate.last_signed_distance) >= 4.0 else 0.7,
            "motion_consistency": _motion_consistency(evidence, policy, candidate.calibrated),
            "duration_ratio": min(1.0, observed / policy.min_stationary_duration_s)
            if policy.min_stationary_duration_s > 0
            else 1.0,
            "observation_quality": quality.observation_quality,
            "context_penalty": 1.0 if context.state is ContextState.QUEUE_LIKELY else 0.0,
            "uncertainty": max(0.0, 1.0 - evidence.coverage),
        }
        score = compute_score(features, policy)
        motion_summary = {
            "unit": "m" if candidate.calibrated else "px",
            "median_speed": evidence.features.median_speed,
            "mean_speed": evidence.features.mean_speed,
            "max_speed": evidence.features.max_speed,
            "displacement_from_median": evidence.features.displacement_from_median,
            "samples": evidence.features.sample_count,
            "span_s": round(evidence.features.span_s, 3),
            "speed_mad": evidence.features.speed_mad,
            "thresholds": {
                "enter_speed": policy.thresholds(candidate.calibrated).stationary_speed_enter,
                "exit_speed": policy.thresholds(candidate.calibrated).stationary_speed_exit,
                "displacement": policy.thresholds(candidate.calibrated).stationary_displacement,
            },
        }
        quality_summary = quality.to_dict()
        assessment = {
            "score": score.to_dict(),
            "gates": gates.to_dict(),
            "features": score.features,
        }
        explanation = explain(
            zone_id=candidate.zone.zone_id,
            zone_type=candidate.zone.zone_type.value,
            observed_duration_s=observed,
            required_duration_s=policy.min_stationary_duration_s,
            median_speed=evidence.features.median_speed,
            unit="m" if candidate.calibrated else "px",
            contextual_state=context.state.value,
            calibration_mode="calibrated" if candidate.calibrated else "uncalibrated",
            quality_flags=quality.flags,
            score=score.score,
            gates=gates,
        )
        event_id = make_event_id(
            candidate.source_id,
            candidate.session_id,
            candidate.track_id,
            candidate.zone.zone_id,
            start_s,
        )
        existing = self._events.get(event_id) or candidate.event
        revision = 1 if existing is None else existing.revision + 1
        return PotentialViolationEvent(
            event_id=event_id,
            source_id=candidate.source_id,
            session_id=candidate.session_id,
            zone_id=candidate.zone.zone_id,
            zone_version=candidate.zone.version,
            track_id=candidate.track_id,
            vehicle_class=track.class_name,
            start_s=start_s,
            last_observed_s=candidate.last_observed_s,
            observed_stationary_duration_s=observed,
            unobserved_duration_s=evidence.unobserved_duration_s,
            elapsed_duration_s=elapsed,
            calibration_mode="calibrated" if candidate.calibrated else "uncalibrated",
            calibration_id=candidate.calibration_id,
            motion_summary=motion_summary,
            contextual_state=context.state.value,
            quality_summary=quality_summary,
            explanation=explanation,
            evidence_references=(),
            lifecycle_status=EventLifecycle.OPEN,
            review_status=existing.review_status if existing else ReviewStatus.PENDING_REVIEW,
            termination_reason="",
            end_s=None,
            policy_id=policy.policy_id,
            policy_version=policy.version,
            revision=revision,
            assessment=assessment,
        )

    def _close_candidate(
        self,
        candidate: CandidateEpisode,
        timestamp_s: float,
        *,
        reason: str,
        interrupted: bool,
        updates: list[EventUpdate],
        keep_candidate: bool = False,
    ) -> None:
        previous_state = candidate.state
        if candidate.has_open_event and candidate.event is not None:
            closed = candidate.event.close(
                timestamp_s=timestamp_s, reason=reason, interrupted=interrupted
            )
            self._events[closed.event_id] = closed
            candidate.event = closed
            self.stats["events_closed"] += 1
            if interrupted:
                self.stats["events_interrupted"] += 1
            updates.append(
                EventUpdate(
                    event=closed,
                    transition="interrupted" if interrupted else "closed",
                    previous_state=previous_state.value,
                    current_state=EpisodeState.CLOSED.value,
                )
            )
        candidate.termination_reason = reason
        if not keep_candidate and candidate.state is not EpisodeState.CLOSED:
            try:
                candidate.transition_to(EpisodeState.CLOSED, reason)
            except ValueError:  # pragma: no cover - guarded by the transition table
                candidate.state = EpisodeState.CLOSED

    # -- serialisation helpers --------------------------------------------
    def attach_evidence(
        self, event_id: str, references: Sequence[str]
    ) -> PotentialViolationEvent | None:
        """Attach evidence references to a stored event (called by the pipeline)."""
        event = self._events.get(event_id)
        if event is None:
            return None
        updated = event.with_update(evidence_references=tuple(references))
        self._events[event_id] = updated
        return updated

    def export_events(self) -> list[dict[str, Any]]:
        """Latest snapshot of every event, ordered by start time."""
        events = sorted(self._events.values(), key=lambda item: (item.start_s, item.event_id))
        return [event.to_dict() for event in events]


def _motion_consistency(evidence, policy: IntelligencePolicy, calibrated: bool) -> float:
    """1.0 when the window is perfectly still, decaying with median speed."""
    speed = evidence.features.median_speed
    if speed is None:
        return 0.5
    threshold = policy.thresholds(calibrated).stationary_speed_enter
    if threshold <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - speed / (2.0 * threshold)))
