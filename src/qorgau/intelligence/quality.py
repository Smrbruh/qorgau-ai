"""Quality-aware assessment for intelligence outputs.

All scores here are **heuristic engineering indicators in [0, 1]**. They are not
probabilities, not calibrated confidences, and certainly not probabilities of
guilt. They exist so that a reviewer can see *why* an event is weak, and so the
engine can refuse to assert stationarity when observations are insufficient.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import FrameQuality, QualityFlag

__all__ = ["QualityAssessment", "assess_quality"]


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class QualityAssessment:
    geometry_quality: float
    observation_quality: float
    temporal_coverage: float
    context_quality: float
    overall: float
    flags: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "geometry_quality",
            "observation_quality",
            "temporal_coverage",
            "context_quality",
            "overall",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")

    def to_dict(self) -> dict[str, object]:
        return {
            "geometry_quality": round(self.geometry_quality, 3),
            "observation_quality": round(self.observation_quality, 3),
            "temporal_coverage": round(self.temporal_coverage, 3),
            "context_quality": round(self.context_quality, 3),
            "overall": round(self.overall, 3),
            "flags": list(self.flags),
            "note": "heuristic indicators, not probabilities",
        }


def assess_quality(
    *,
    confidence: float,
    box_height_px: float,
    min_box_height_px: float = 18.0,
    observed_coverage: float,
    calibration_reliability: float | None,
    zone_margin_px: float,
    frame_quality: FrameQuality | None,
    context_known: bool,
    gap_s: float,
    max_gap_s: float,
) -> QualityAssessment:
    """Combine available quality signals into heuristic scores.

    ``calibration_reliability is None`` means uncalibrated mode: geometry quality
    is capped at 0.5 because image-space proxies cannot be verified in metres.
    """
    flags: list[str] = []
    observation = (
        0.55 * _clamp(confidence / 0.6)
        + 0.30 * _clamp(box_height_px / 60.0)
        + 0.15 * _clamp(1.0 - gap_s / max_gap_s)
        if max_gap_s > 0
        else 0.55
    )
    if confidence < 0.35:
        flags.append("low_confidence")
    if box_height_px < 24:
        flags.append("small_box")
    if box_height_px < min_box_height_px:
        # Ground contact from a tiny box is too uncertain for a potential event.
        observation *= 0.5
        flags.append("box_below_minimum")
    if gap_s > 0:
        flags.append("observation_gap")

    if calibration_reliability is None:
        geometry = 0.45
        flags.append("uncalibrated")
    else:
        geometry = 0.5 + 0.5 * _clamp(calibration_reliability)
    if zone_margin_px < 4.0:
        geometry *= 0.8
        flags.append("near_zone_boundary")

    if frame_quality is not None and frame_quality.flag is not QualityFlag.NORMAL:
        flags.append(f"frame_{frame_quality.flag.value}")
        observation *= 0.8

    context = 1.0 if context_known else 0.4
    if not context_known:
        flags.append("context_unknown")

    coverage = _clamp(observed_coverage)
    overall = _clamp(0.35 * geometry + 0.35 * observation + 0.20 * coverage + 0.10 * context)
    return QualityAssessment(
        geometry_quality=_clamp(geometry),
        observation_quality=_clamp(observation),
        temporal_coverage=coverage,
        context_quality=context,
        overall=overall,
        flags=tuple(sorted(set(flags))),
    )
