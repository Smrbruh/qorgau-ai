"""Stationary-state estimation with temporal hysteresis and explicit gap accounting.

Distinctions that matter for honest events:

* **Observed stationary duration** only accumulates between two *observed*
  stationary samples. A missing observation never extends it.
* **Unobserved duration** accumulates during gaps and is reported separately.
* **Elapsed duration** is wall/video time from the first observation of the
  episode.

Entry and exit use different thresholds (Schmitt trigger), so a vehicle hovering
around one threshold cannot flicker between moving and stationary. A gap longer
than the policy tolerance degrades the estimate and freezes the stationary timer;
a gap longer than the close tolerance is the engine's job to terminate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .motion import MotionFeatures, MotionState, ObservationWindow
from .policies import IntelligencePolicy

__all__ = ["StationarityEvidence", "StationarityEstimator"]


@dataclass(frozen=True)
class StationarityEvidence:
    """Current stationarity estimate plus the accounting behind it."""

    state: MotionState
    features: MotionFeatures
    observed_duration_s: float
    unobserved_duration_s: float
    elapsed_s: float
    coverage: float
    stationary_since_s: float | None
    candidate_since_s: float | None
    degraded: bool
    gap_s: float
    reason: str

    @property
    def total_duration_s(self) -> float:
        return self.observed_duration_s + self.unobserved_duration_s

    @property
    def is_stationary(self) -> bool:
        return self.state is MotionState.STATIONARY

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "observed_duration_s": round(self.observed_duration_s, 3),
            "unobserved_duration_s": round(self.unobserved_duration_s, 3),
            "elapsed_s": round(self.elapsed_s, 3),
            "coverage": round(self.coverage, 3),
            "degraded": self.degraded,
            "gap_s": round(self.gap_s, 3),
            "reason": self.reason,
            "features": self.features.to_dict(),
        }


@dataclass
class StationarityEstimator:
    """Per-candidate hysteresis state machine over an :class:`ObservationWindow`."""

    policy: IntelligencePolicy
    calibrated: bool
    robust_motion: bool = True
    temporal_hysteresis: bool = True
    window: ObservationWindow = field(init=False)
    unit: str = field(init=False)

    def __post_init__(self) -> None:
        self.unit = "m" if self.calibrated else "px"
        self.window = ObservationWindow(
            self.policy.motion_window_s, self.policy.motion_max_samples, unit=self.unit
        )
        self._state = MotionState.UNKNOWN
        self._first_ts: float | None = None
        self._last_seen_ts: float | None = None
        self._candidate_since: float | None = None
        self._stationary_since: float | None = None
        self._observed_duration = 0.0
        self._unobserved_duration = 0.0
        self._degraded = False
        self._gap = 0.0
        self._reason = "no_observations"
        self._previous_stationary_sample = False

    # -- introspection -----------------------------------------------------
    @property
    def state(self) -> MotionState:
        return self._state

    @property
    def thresholds(self):
        return self.policy.thresholds(self.calibrated)

    def evidence(self) -> StationarityEvidence:
        features = self.window.features()
        elapsed = (
            0.0
            if self._first_ts is None or self._last_seen_ts is None
            else max(0.0, self._last_seen_ts - self._first_ts)
        )
        coverage = self._observed_duration / elapsed if elapsed > 0 else 0.0
        return StationarityEvidence(
            state=self._state,
            features=features,
            observed_duration_s=self._observed_duration,
            unobserved_duration_s=self._unobserved_duration,
            elapsed_s=elapsed,
            coverage=min(1.0, coverage),
            stationary_since_s=self._stationary_since,
            candidate_since_s=self._candidate_since,
            degraded=self._degraded,
            gap_s=self._gap,
            reason=self._reason,
        )

    # -- updates -----------------------------------------------------------
    def observe(self, timestamp_s: float, x: float, y: float) -> StationarityEvidence:
        """Add an observed position and advance the hysteresis state."""
        return self._observe(timestamp_s, x, y)

    def _observe(
        self, timestamp_s: float, x: float, y: float, *, resume: bool = False
    ) -> StationarityEvidence:
        if not math.isfinite(timestamp_s):
            raise ValueError("timestamp must be finite")
        if self._first_ts is None:
            self._first_ts = timestamp_s
        previous_ts = self._last_seen_ts
        accepted = self.window.add(timestamp_s, x, y)
        if not accepted:
            self._reason = "non_monotonic_sample_rejected"
            return self.evidence()
        if previous_ts is not None:
            dt = timestamp_s - previous_ts
            if dt > self.policy.max_observation_gap_s and not resume:
                # Treated as a gap, not as observed stationarity.
                self._unobserved_duration += dt
                self._degraded = True
                self._gap = dt
                self._candidate_since = None
                self._stationary_since = None
                self._observed_duration = 0.0
                self._state = MotionState.UNKNOWN
                self._reason = "observation_gap_reset"
                self._previous_stationary_sample = False
                self._last_seen_ts = timestamp_s
                return self.evidence()
            self._gap = 0.0
        self._last_seen_ts = timestamp_s
        features = self.window.features()
        thresholds = self.thresholds
        # Ablation switches: naive mode uses mean speed and first/last displacement;
        # disabling temporal hysteresis removes the exit deadband and the candidate delay.
        speed = (
            features.half_drift_speed
            if self.robust_motion and features.half_drift_speed is not None
            else features.net_speed
            if self.robust_motion
            else features.mean_speed
        )
        _ = features.displacement_from_median  # kept for debug/explanation output
        exit_speed = (
            thresholds.stationary_speed_exit
            if self.temporal_hysteresis
            else thresholds.stationary_speed_enter
        )
        candidate_after = self.policy.candidate_after_s if self.temporal_hysteresis else 0.0
        # A full motion window is required. Otherwise a slow-moving vehicle looks
        # stationary during the first second of observation (cold-start bias).
        enough = (
            features.sample_count >= self.policy.motion_min_samples
            and features.span_s >= self.policy.motion_window_s * 0.8
        )

        # Motion evidence uses half-window median drift (jitter-immune). Recent
        # speed is kept only as a diagnostic: over 0.3 s, ordinary box jitter can
        # exceed any sane threshold and would otherwise flip the state machine.
        moving = speed is not None and speed >= exit_speed
        stationary = enough and speed is not None and speed <= thresholds.stationary_speed_enter

        if moving:
            self._state = MotionState.MOVING
            self._candidate_since = None
            self._stationary_since = None
            self._observed_duration = 0.0
            self._degraded = False
            self._reason = "motion_above_exit_threshold"
            self._previous_stationary_sample = False
        elif stationary:
            if self._state in (MotionState.UNKNOWN, MotionState.MOVING):
                self._state = MotionState.STATIONARY_CANDIDATE
                self._candidate_since = timestamp_s
                self._observed_duration = 0.0
                # Coverage is scoped to the stationarity episode, not to the whole
                # time the vehicle spent inside the zone. Otherwise a second stop
                # after a long moving phase can never satisfy the coverage gate.
                self._first_ts = timestamp_s
                self._unobserved_duration = 0.0
                self._reason = "stationary_below_enter_threshold"
            if self._candidate_since is None:
                self._candidate_since = timestamp_s
            if previous_ts is not None and self._previous_stationary_sample:
                self._observed_duration += timestamp_s - previous_ts
            self._previous_stationary_sample = True
            if (
                self._state is MotionState.STATIONARY_CANDIDATE
                and timestamp_s - self._candidate_since >= candidate_after
            ):
                self._state = MotionState.STATIONARY
                self._stationary_since = self._candidate_since
                self._reason = "stationary_candidate_persisted"
        else:
            # Inside the hysteresis deadband: keep the previous state, but do not
            # accumulate stationary duration unless the sample still qualifies.
            if self._state is MotionState.UNKNOWN:
                self._state = MotionState.MOVING
            self._previous_stationary_sample = False
            if speed is None or features.sample_count < self.policy.motion_min_samples:
                self._reason = "insufficient_samples"
            else:
                self._reason = "motion_in_hysteresis_band"
        self._degraded = False
        return self.evidence()

    def missing(self, timestamp_s: float) -> StationarityEvidence:
        """Account for a frame in which the track was not observed."""
        if not math.isfinite(timestamp_s):
            raise ValueError("timestamp must be finite")
        if self._last_seen_ts is None:
            self._reason = "missing_before_first_observation"
            return self.evidence()
        gap = max(0.0, timestamp_s - self._last_seen_ts)
        self._unobserved_duration += gap
        self._gap = gap
        self._observed_duration = max(0.0, self._observed_duration)
        self._previous_stationary_sample = False
        if gap > self.policy.max_observation_gap_s:
            self._degraded = True
            self._reason = "observation_gap"
            self._last_seen_ts = timestamp_s
            self._candidate_since = None
            self._stationary_since = None
            self._state = MotionState.UNKNOWN
        return self.evidence()


class GapAwareStationarity(StationarityEstimator):
    """Experimental gap accounting using observed endpoints only."""

    _missing_until: float | None = None
    bridge_limit_s = 2.25

    def missing(self, timestamp_s: float) -> StationarityEvidence:
        if self._last_seen_ts is None:
            return super().missing(timestamp_s)
        accounted_until = self._last_seen_ts if self._missing_until is None else self._missing_until
        self._unobserved_duration += max(0.0, timestamp_s - accounted_until)
        self._missing_until = timestamp_s
        self._previous_stationary_sample = False
        self._gap = max(0.0, timestamp_s - self._last_seen_ts)
        self._degraded = True
        self._reason = "actual_observation_missing"
        return self.evidence()

    def observe(self, timestamp_s: float, x: float, y: float) -> StationarityEvidence:
        if self._missing_until is not None and self._last_seen_ts is not None:
            gap = timestamp_s - self._last_seen_ts
            if gap <= 0:
                return super().observe(timestamp_s, x, y)
            self._unobserved_duration += max(0.0, timestamp_s - self._missing_until)
            self._missing_until = None
            previous = self.window.samples[-1]
            if (
                gap <= self.bridge_limit_s
                and math.hypot(x - previous.x, y - previous.y)
                <= self.thresholds.stationary_displacement
            ):
                return self._observe(timestamp_s, x, y, resume=True)
            self.window.clear()
            self._state = MotionState.UNKNOWN
            self._first_ts = timestamp_s
            self._last_seen_ts = None
            self._candidate_since = None
            self._stationary_since = None
            self._observed_duration = self._unobserved_duration = 0.0
            self._gap = 0.0
        return super().observe(timestamp_s, x, y)
