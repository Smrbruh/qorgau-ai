"""Validated intelligence policy.

The policy controls the AST-VDE engine: motion/stationarity thresholds, gap
tolerance, queue reasoning, quality gates, hysteresis and the explainability
score weights. Values are *engineering demonstration defaults*, not legal
thresholds; the customer's definition of a prohibited stop (requirement D-06) is
still open. Every event carries the policy id/version so a decision can be
reproduced.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml

from ..config import PROJECT_ROOT, resolve_project_path

__all__ = [
    "PolicyError",
    "MotionThresholds",
    "ScoreWeights",
    "IntelligencePolicy",
    "DEFAULT_POLICY",
    "load_policy",
    "policy_from_mapping",
    "DEMO_POLICY",
]

DISCLAIMER = (
    "Demonstration thresholds, not legal requirements. The customer's legal definition of a "
    "prohibited stop (requirement D-06) is unresolved; every event is a potential event that "
    "requires human review."
)


class PolicyError(ValueError):
    """Raised when an intelligence policy is invalid."""


@dataclass(frozen=True)
class MotionThresholds:
    """Unit-specific motion thresholds.

    ``metric`` instances use metres and metres/second; ``uncalibrated`` instances
    use image pixels and pixels/second. The engine selects the variant from the
    calibration mode and never mixes them.
    """

    stationary_speed_enter: float
    stationary_speed_exit: float
    stationary_displacement: float
    queue_radius: float
    queue_headway: float

    def __post_init__(self) -> None:
        for item in fields(self):
            value = float(getattr(self, item.name))
            if value <= 0:
                raise PolicyError(f"{item.name} must be > 0, got {value}")
        if self.stationary_speed_enter >= self.stationary_speed_exit:
            raise PolicyError("stationary_speed_enter must be < stationary_speed_exit (hysteresis)")
        if self.queue_headway > self.queue_radius:
            raise PolicyError("queue_headway must be <= queue_radius")


@dataclass(frozen=True)
class ScoreWeights:
    """Weights of the explainability score (not the decision itself)."""

    zone: float = 0.30
    motion: float = 0.30
    duration: float = 0.20
    quality: float = 0.10
    context: float = 0.25
    uncertainty: float = 0.15

    def __post_init__(self) -> None:
        for item in fields(self):
            value = float(getattr(self, item.name))
            if not 0.0 <= value <= 1.0:
                raise PolicyError(f"score weight {item.name} must be in [0, 1], got {value}")


@dataclass(frozen=True)
class IntelligencePolicy:
    """Complete, validated engine policy."""

    policy_id: str = "demo"
    version: str = "1"
    disclaimer: str = DISCLAIMER

    # motion / stationarity
    motion_window_s: float = 2.0
    motion_max_samples: int = 60
    motion_min_samples: int = 3
    candidate_after_s: float = 0.5
    min_stationary_duration_s: float = 5.0
    max_observation_gap_s: float = 1.5
    max_gap_close_s: float = 4.0
    min_observed_coverage: float = 0.5
    min_observations: int = 5
    # Extra stationary time required before emitting when the context is still
    # unknown, so neighbouring vehicles have time to be classified.
    context_settle_s: float = 1.0

    # quality gates
    min_box_height_px: float = 18.0
    min_observation_quality: float = 0.35
    min_geometry_quality: float = 0.30

    # spatial / context
    zone_hysteresis_px: float = 6.0
    queue_min_neighbors: int = 2
    queue_exempt_no_stopping: bool = True
    enable_fragment_association: bool = False
    fragment_max_gap_s: float = 2.0
    fragment_max_distance: float = 60.0

    metric: MotionThresholds = field(
        default_factory=lambda: MotionThresholds(
            stationary_speed_enter=0.25,
            stationary_speed_exit=0.50,
            stationary_displacement=0.50,
            queue_radius=12.0,
            queue_headway=9.0,
        )
    )
    uncalibrated: MotionThresholds = field(
        default_factory=lambda: MotionThresholds(
            stationary_speed_enter=15.0,
            stationary_speed_exit=25.0,
            stationary_displacement=10.0,
            queue_radius=150.0,
            queue_headway=70.0,
        )
    )
    score_weights: ScoreWeights = field(default_factory=ScoreWeights)
    zone_overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.policy_id:
            raise PolicyError("policy_id must not be empty")
        if self.motion_window_s <= 0:
            raise PolicyError("motion_window_s must be > 0")
        if self.motion_max_samples < 2:
            raise PolicyError("motion_max_samples must be >= 2")
        if not 2 <= self.motion_min_samples <= self.motion_max_samples:
            raise PolicyError("motion_min_samples must be in [2, motion_max_samples]")
        if self.candidate_after_s < 0:
            raise PolicyError("candidate_after_s must be >= 0")
        if self.min_stationary_duration_s < 0:
            raise PolicyError("min_stationary_duration_s must be >= 0")
        if self.max_observation_gap_s <= 0:
            raise PolicyError("max_observation_gap_s must be > 0")
        if self.max_gap_close_s <= self.max_observation_gap_s:
            raise PolicyError("max_gap_close_s must be > max_observation_gap_s")
        if not 0.0 < self.min_observed_coverage <= 1.0:
            raise PolicyError("min_observed_coverage must be in (0, 1]")
        if self.min_observations < 2:
            raise PolicyError("min_observations must be >= 2")
        if self.context_settle_s < 0:
            raise PolicyError("context_settle_s must be >= 0")
        if not 0.0 <= self.min_observation_quality <= 1.0:
            raise PolicyError("min_observation_quality must be in [0, 1]")
        if not 0.0 <= self.min_geometry_quality <= 1.0:
            raise PolicyError("min_geometry_quality must be in [0, 1]")
        if self.min_box_height_px <= 0:
            raise PolicyError("min_box_height_px must be > 0")
        if self.zone_hysteresis_px < 0:
            raise PolicyError("zone_hysteresis_px must be >= 0")
        if self.queue_min_neighbors < 1:
            raise PolicyError("queue_min_neighbors must be >= 1")
        for zone_id, override in self.zone_overrides.items():
            if not isinstance(override, Mapping):
                raise PolicyError(f"zone override '{zone_id}' must be a mapping")

    # -- helpers ----------------------------------------------------------
    def thresholds(self, calibrated: bool) -> MotionThresholds:
        return self.metric if calibrated else self.uncalibrated

    def with_overrides(self, overrides: Mapping[str, Any]) -> IntelligencePolicy:
        """Return a copy with validated scalar/threshold overrides applied."""
        allowed = {item.name for item in fields(IntelligencePolicy)} - {"zone_overrides"}
        unknown = set(overrides) - allowed
        if unknown:
            raise PolicyError(f"unknown policy override(s): {', '.join(sorted(unknown))}")
        replacements: dict[str, Any] = {}
        for key, value in overrides.items():
            if key in ("metric", "uncalibrated", "score_weights"):
                base = getattr(self, key)
                if not isinstance(value, Mapping):
                    raise PolicyError(f"{key} override must be a mapping")
                replacements[key] = replace(base, **dict(value))
            else:
                replacements[key] = value
        return replace(self, **replacements)

    def for_zone(self, zone_id: str) -> IntelligencePolicy:
        override = self.zone_overrides.get(zone_id)
        return self if not override else self.with_overrides(override)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for item in fields(IntelligencePolicy):
            if item.name in ("metric", "uncalibrated", "score_weights", "zone_overrides"):
                continue
            payload[item.name] = getattr(self, item.name)
        payload["metric"] = {f.name: getattr(self.metric, f.name) for f in fields(MotionThresholds)}
        payload["uncalibrated"] = {
            f.name: getattr(self.uncalibrated, f.name) for f in fields(MotionThresholds)
        }
        payload["score_weights"] = {
            f.name: getattr(self.score_weights, f.name) for f in fields(ScoreWeights)
        }
        payload["zone_overrides"] = {key: dict(value) for key, value in self.zone_overrides.items()}
        return payload


DEFAULT_POLICY = IntelligencePolicy(policy_id="default")

#: Shorter, explicitly non-legal demonstration policy used by the synthetic
#: evaluation and the demo configuration. Real deployment thresholds must come
#: from the customer (requirement D-06).
DEMO_POLICY = IntelligencePolicy(
    policy_id="demo",
    version="1",
    motion_window_s=1.5,
    candidate_after_s=0.3,
    min_stationary_duration_s=3.0,
    context_settle_s=0.5,
)


def _require_mapping(data: Any, context: str) -> Mapping[str, Any]:
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise PolicyError(f"{context} must be a mapping")
    return data


def policy_from_mapping(data: Mapping[str, Any]) -> IntelligencePolicy:
    """Build and validate a policy from a YAML/JSON mapping."""
    known = {item.name for item in fields(IntelligencePolicy)} | {"scoring"}
    unknown = set(data) - known
    if unknown:
        raise PolicyError(f"unknown policy key(s): {', '.join(sorted(unknown))}")

    thresholds_fields = {f.name for f in fields(MotionThresholds)}
    weight_fields = {f.name for f in fields(ScoreWeights)}

    def build_thresholds(section: Mapping[str, Any], name: str) -> MotionThresholds:
        unknown_keys = set(section) - thresholds_fields
        if unknown_keys:
            raise PolicyError(f"unknown {name} threshold(s): {', '.join(sorted(unknown_keys))}")
        defaults = getattr(DEFAULT_POLICY, name)
        values = {f.name: getattr(defaults, f.name) for f in fields(MotionThresholds)}
        values.update({key: float(value) for key, value in section.items()})
        return MotionThresholds(**values)

    metric = build_thresholds(_require_mapping(data.get("metric"), "metric"), "metric")
    uncalibrated = build_thresholds(
        _require_mapping(data.get("uncalibrated"), "uncalibrated"), "uncalibrated"
    )

    scoring = _require_mapping(data.get("scoring"), "scoring")
    weights_data = _require_mapping(scoring.get("weights"), "scoring.weights")
    unknown_weights = set(weights_data) - weight_fields
    if unknown_weights:
        raise PolicyError(f"unknown score weight(s): {', '.join(sorted(unknown_weights))}")
    weights = replace(DEFAULT_POLICY.score_weights, **dict(weights_data))

    scalar_fields = {
        item.name
        for item in fields(IntelligencePolicy)
        if item.name not in ("metric", "uncalibrated", "score_weights", "zone_overrides")
    }
    scalars = {key: value for key, value in data.items() if key in scalar_fields}
    zone_overrides = _require_mapping(data.get("zone_overrides"), "zone_overrides")

    return IntelligencePolicy(
        **scalars,
        metric=metric,
        uncalibrated=uncalibrated,
        score_weights=weights,
        zone_overrides={key: dict(value) for key, value in zone_overrides.items()},
    )


def load_policy(path: str | Path | None = None) -> IntelligencePolicy:
    """Load a policy from YAML; ``None`` returns the demonstration defaults."""
    if path is None:
        return DEFAULT_POLICY
    policy_path = Path(path)
    if not policy_path.is_absolute() and not policy_path.exists():
        policy_path = resolve_project_path(policy_path)
    if not policy_path.is_file():
        raise PolicyError(f"policy file not found: {policy_path}")
    try:
        data = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise PolicyError(f"invalid YAML in {policy_path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise PolicyError(f"policy root in {policy_path} must be a mapping")
    policy = policy_from_mapping(data)
    # Ensure every zone override is applied at least once (fail fast on typos).
    for zone_id in policy.zone_overrides:
        policy.for_zone(zone_id)
    return policy


def policy_default_path() -> Path:
    return PROJECT_ROOT / "configs" / "intelligence.default.yaml"
