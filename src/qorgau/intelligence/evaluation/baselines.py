"""Baseline detectors for the evaluation harness (B0-B2).

These are deliberately simple reference implementations used only for comparison.
B0/B1/B2 do not use robust motion, hysteresis, context, quality or occlusion
handling. B3/B4 are engine configurations (see :mod:`harness`).

They are not product code and are never used by the CLI.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ...contracts import Track
from ..engine import FrameObservations
from ..geometry import Point, PolygonZone
from ..policies import IntelligencePolicy
from .scenarios import ScenarioSpec

__all__ = ["Prediction", "run_baseline", "run_baseline_frames"]


@dataclass(frozen=True)
class Prediction:
    track_id: int
    zone_id: str
    start_s: float
    end_s: float | None
    method: str


def _ground(track: Track) -> Point:
    return Point((track.bbox.x1 + track.bbox.x2) / 2.0, track.bbox.y2)


def run_baseline(spec: ScenarioSpec, policy: IntelligencePolicy, level: str) -> list[Prediction]:
    """Run B0 (presence), B1 (presence+duration) or B2 (motion+duration)."""
    return run_baseline_frames(_frames(spec), spec.zones, policy, level)


def run_baseline_frames(
    frames: Iterable[FrameObservations],
    zones: Sequence[PolygonZone],
    policy: IntelligencePolicy,
    level: str,
) -> list[Prediction]:
    """Run the same baseline on an externally supplied observation stream."""
    if level not in {"B0", "B1", "B2"}:
        raise ValueError(f"unknown baseline '{level}'")
    predictions: dict[tuple[int, str], Prediction] = {}
    state: dict[tuple[int, str], dict] = {}
    min_duration = policy.min_stationary_duration_s
    thresholds = policy.thresholds(False)

    for frame in frames:
        for zone in zones:
            present: set[int] = set()
            for track in frame.tracks:
                point = _ground(track)
                if not zone.contains(point):
                    continue
                present.add(track.track_id)
                key = (track.track_id, zone.zone_id)
                info = state.setdefault(
                    key,
                    {
                        "inside_since": frame.timestamp_s,
                        "stationary_since": None,
                        "last_point": point,
                        "last_timestamp": None,
                    },
                )
                stationary = level == "B2" and _is_still(
                    info, point, frame.timestamp_s, thresholds.stationary_displacement
                )
                if level == "B2":
                    if stationary and info["stationary_since"] is None:
                        info["stationary_since"] = frame.timestamp_s
                    elif not stationary:
                        info["stationary_since"] = None
                info["last_point"] = point
                info["last_timestamp"] = frame.timestamp_s
                origin = info["stationary_since"] if level == "B2" else info["inside_since"]
                required = 0.0 if level == "B0" else min_duration
                if (
                    origin is not None
                    and frame.timestamp_s - origin >= required
                    and key not in predictions
                ):
                    predictions[key] = Prediction(
                        track_id=track.track_id,
                        zone_id=zone.zone_id,
                        start_s=origin,
                        end_s=None,
                        method=level,
                    )
            for key in list(state):
                if key[1] != zone.zone_id or key[0] in present:
                    continue
                prediction = predictions.get(key)
                if prediction is not None and prediction.end_s is None:
                    predictions[key] = Prediction(
                        track_id=prediction.track_id,
                        zone_id=prediction.zone_id,
                        start_s=prediction.start_s,
                        end_s=frame.timestamp_s,
                        method=prediction.method,
                    )
                state.pop(key, None)
    return list(predictions.values())


def _frames(spec: ScenarioSpec):
    from .harness import scenario_frames

    return scenario_frames(spec)


def _is_still(info: dict, point: Point, timestamp_s: float, threshold: float) -> bool:
    last_point = info["last_point"]
    last_timestamp = info["last_timestamp"]
    if last_timestamp is None:
        return False
    dt = timestamp_s - last_timestamp
    if dt <= 0:
        return False
    distance = ((point.x - last_point.x) ** 2 + (point.y - last_point.y) ** 2) ** 0.5
    return distance <= threshold
