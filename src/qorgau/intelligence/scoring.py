"""Explainable event assessment: mandatory gates first, score second.

The decision to emit a potential event is made by explicit **mandatory gates**
(zone validity, observations, stationary evidence, observed duration, quality,
calibration sanity). Only after all applicable gates pass is an interpretable
score computed::

    S = w_z*Z + w_s*M + w_t*D + w_q*Q - w_c*C - w_u*U

with all features in ``[0, 1]``:

* ``Z`` zone/geometry reliability,
* ``M`` motion consistency (1 = perfectly stationary),
* ``D`` observed duration normalised by the policy minimum,
* ``Q`` observation quality,
* ``C`` queue/context penalty,
* ``U`` uncertainty (1 - temporal coverage).

The score is used for prioritisation and explanation only. It never overrides a
failed gate, and it is never described as a probability of a violation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .policies import IntelligencePolicy

__all__ = ["GateResult", "ScoreResult", "evaluate_gates", "compute_score", "explain"]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {"passed": self.passed, "failures": list(self.failures)}


@dataclass(frozen=True)
class ScoreResult:
    score: float
    features: Mapping[str, float]
    weights: Mapping[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "score": round(self.score, 4),
            "features": {key: round(value, 4) for key, value in self.features.items()},
            "weights": {key: round(value, 4) for key, value in self.weights.items()},
            "note": "explainability score, not a probability and not a legal verdict",
        }


def evaluate_gates(
    *,
    zone_valid: bool,
    zone_matches_resolution: bool,
    observations: int,
    min_observations: int,
    stationary: bool,
    observed_duration_s: float,
    required_duration_s: float,
    coverage: float,
    min_coverage: float,
    observation_quality: float,
    min_observation_quality: float,
    geometry_quality: float,
    min_geometry_quality: float,
    metric_claims_valid: bool,
) -> GateResult:
    """Evaluate the mandatory conditions for emitting a potential event."""
    failures = []
    if not zone_valid:
        failures.append("invalid_zone")
    if not zone_matches_resolution:
        failures.append("zone_resolution_mismatch")
    if observations < min_observations:
        failures.append("insufficient_observations")
    if not stationary:
        failures.append("not_stationary")
    if observed_duration_s + 1e-9 < required_duration_s:
        failures.append("observed_duration_below_minimum")
    if coverage + 1e-9 < min_coverage:
        failures.append("insufficient_temporal_coverage")
    if observation_quality + 1e-9 < min_observation_quality:
        failures.append("observation_quality_below_gate")
    if geometry_quality + 1e-9 < min_geometry_quality:
        failures.append("geometry_quality_below_gate")
    if not metric_claims_valid:
        failures.append("invalid_metric_calibration")
    return GateResult(passed=not failures, failures=tuple(failures))


def compute_score(
    features: Mapping[str, float],
    policy: IntelligencePolicy,
) -> ScoreResult:
    """Weighted explainability score from normalised features."""
    weights = policy.score_weights
    zone = _clamp(features.get("zone_reliability", 0.0))
    motion = _clamp(features.get("motion_consistency", 0.0))
    duration = _clamp(features.get("duration_ratio", 0.0))
    quality = _clamp(features.get("observation_quality", 0.0))
    context = _clamp(features.get("context_penalty", 0.0))
    uncertainty = _clamp(features.get("uncertainty", 1.0))
    score = (
        weights.zone * zone
        + weights.motion * motion
        + weights.duration * duration
        + weights.quality * quality
        - weights.context * context
        - weights.uncertainty * uncertainty
    )
    return ScoreResult(
        score=_clamp(score),
        features={
            "zone_reliability": zone,
            "motion_consistency": motion,
            "duration_ratio": duration,
            "observation_quality": quality,
            "context_penalty": context,
            "uncertainty": uncertainty,
        },
        weights={
            "zone": weights.zone,
            "motion": weights.motion,
            "duration": weights.duration,
            "quality": weights.quality,
            "context": weights.context,
            "uncertainty": weights.uncertainty,
        },
    )


def explain(
    *,
    zone_id: str,
    zone_type: str,
    observed_duration_s: float,
    required_duration_s: float,
    median_speed: float | None,
    unit: str,
    contextual_state: str,
    calibration_mode: str,
    quality_flags: tuple[str, ...],
    score: float,
    gates: GateResult,
) -> str:
    """Human-readable, non-legal explanation of why an event was emitted."""
    speed_text = (
        "speed unavailable" if median_speed is None else f"median speed {median_speed:.2f} {unit}/s"
    )
    calibration_text = (
        "metric calibration applied"
        if calibration_mode == "calibrated"
        else "no metric calibration (image-space proxies only)"
    )
    flags = ", ".join(quality_flags) if quality_flags else "none"
    gates_text = (
        "all mandatory gates passed"
        if gates.passed
        else ("FAILED gates: " + ", ".join(gates.failures))
    )
    return (
        f"Vehicle observed stationary for {observed_duration_s:.1f}s of {required_duration_s:.1f}s "
        f"required in zone '{zone_id}' ({zone_type}); {speed_text}; context {contextual_state}; "
        f"{calibration_text}; quality flags: {flags}; score {score:.2f}; {gates_text}. "
        "Potential event for human review only; not a legal finding."
    )


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))
