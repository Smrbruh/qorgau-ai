"""Reproducible evaluation harness: scenario generation, matching, metrics, ablation.

All results produced here are **synthetic**. They measure algorithm behaviour on
controlled observation streams with known expected outcomes. They are not
real-world accuracy, and no real-world precision/recall is claimed anywhere in
this project without annotated footage.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ..engine import FrameObservations, ViolationEngine
from ..events import PotentialViolationEvent
from ..policies import DEMO_POLICY, IntelligencePolicy
from .baselines import Prediction, run_baseline
from .scenarios import ScenarioSpec, generate_frames

__all__ = [
    "scenario_frames",
    "run_engine_scenario",
    "engine_predictions",
    "evaluate_predictions",
    "run_suite",
    "ablation_suite",
    "stress_test",
    "ENGINE_VARIANTS",
]


def scenario_frames(spec: ScenarioSpec) -> list[FrameObservations]:
    """Generate frames with harness-level edge cases (bad timestamps, session break)."""
    frames: list[FrameObservations] = []
    session = spec.session_id
    for index, frame in enumerate(generate_frames(spec)):
        if spec.session_break_s is not None and frame.timestamp_s >= spec.session_break_s:
            session = f"{spec.session_id}-b"
        if spec.inject_bad_timestamp and index == 30:
            frame = replace(frame, timestamp_s=frame.timestamp_s - 5.0)
        if session != frame.session_id:
            frame = replace(frame, session_id=session)
        frames.append(frame)
    return frames


def run_engine_scenario(
    spec: ScenarioSpec,
    policy: IntelligencePolicy,
    *,
    variant: str = "B4",
) -> tuple[list[PotentialViolationEvent], ViolationEngine, float]:
    """Run one scenario through an engine variant; returns events, engine, seconds."""
    flags = ENGINE_VARIANTS[variant]
    calibrations = {spec.calibration.source_id: spec.calibration} if spec.calibration else {}
    engine = ViolationEngine(
        list(spec.zones),
        policy,
        calibrations=calibrations,
        enable_context=flags["context"],
        enable_quality_gates=flags["quality"],
        enable_occlusion_handling=flags["occlusion"],
        enable_spatial_hysteresis=flags["spatial"],
        enable_robust_motion=flags["robust_motion"],
        enable_temporal_hysteresis=flags["temporal"],
    )
    started = time.perf_counter()
    for frame in scenario_frames(spec):
        engine.observe(frame)
    engine.finalize("scenario_end")
    elapsed = time.perf_counter() - started
    return sorted(engine.events.values(), key=lambda e: (e.start_s, e.event_id)), engine, elapsed


ENGINE_VARIANTS: dict[str, dict[str, bool]] = {
    # B3: robust motion + hysteresis, no context/quality handling.
    "B3": {
        "context": False,
        "quality": False,
        "occlusion": True,
        "spatial": True,
        "robust_motion": True,
        "temporal": True,
    },
    # B4: full AST-VDE.
    "B4": {
        "context": True,
        "quality": True,
        "occlusion": True,
        "spatial": True,
        "robust_motion": True,
        "temporal": True,
    },
}


def engine_predictions(events: Sequence[PotentialViolationEvent], method: str) -> list[Prediction]:
    """Convert engine events to predictions.

    Events the engine withdrew because a queue was recognised are marked
    INCONCLUSIVE and are not counted as pending-review predictions.
    """
    from ..events import ReviewStatus

    return [
        Prediction(
            track_id=event.track_id,
            zone_id=event.zone_id,
            start_s=event.start_s,
            end_s=event.end_s,
            method=method,
        )
        for event in events
        if event.review_status is ReviewStatus.PENDING_REVIEW
    ]


@dataclass
class MatchResult:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    duplicates: int = 0
    fragmentation: int = 0
    onset_errors: list[float] | None = None

    @property
    def precision(self) -> float:
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    def to_dict(self) -> dict[str, object]:
        errors = self.onset_errors or []
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "duplicate_predictions": self.duplicates,
            "fragmentation_extra_events": self.fragmentation,
            "mean_onset_error_s": round(statistics.fmean(errors), 3) if errors else None,
        }


def evaluate_predictions(
    specs: Sequence[ScenarioSpec], predictions: dict[str, list[Prediction]]
) -> dict[str, object]:
    """Event-level matching against known expected outcomes."""
    total = MatchResult(onset_errors=[])
    per_scenario: dict[str, object] = {}
    specs = [spec for spec in specs if not spec.evaluation_skip]
    for spec in specs:
        if spec.evaluation_skip:
            continue
        result = MatchResult(onset_errors=[])
        expected_positive = [item for item in spec.expected if item.expect_event]
        candidates = list(predictions.get(spec.name, []))
        used: set[int] = set()
        for expected in expected_positive:
            matches = [
                (index, candidate)
                for index, candidate in enumerate(candidates)
                if index not in used
                and candidate.track_id == expected.track_id
                and candidate.zone_id == expected.zone_id
                and abs(candidate.start_s - expected.approx_start_s) <= expected.tolerance_s
            ]
            if not matches:
                result.fn += 1
                continue
            index, candidate = min(
                matches, key=lambda item: abs(item[1].start_s - expected.approx_start_s)
            )
            used.add(index)
            result.tp += 1
            result.onset_errors.append(abs(candidate.start_s - expected.approx_start_s))
            overlapping = [
                other
                for other in candidates
                if other.track_id == expected.track_id
                and other.zone_id == expected.zone_id
                and abs(other.start_s - candidate.start_s) <= 1.0
            ]
            if len(overlapping) > 1:
                result.duplicates += len(overlapping) - 1
            same_episode = [
                other
                for other in candidates
                if other.track_id == expected.track_id
                and other.zone_id == expected.zone_id
                and other is not candidate
                and abs(other.start_s - expected.approx_start_s) <= expected.tolerance_s
            ]
            result.fragmentation += len(same_episode)
        for index, _candidate in enumerate(candidates):
            if index not in used:
                result.fp += 1
        total.tp += result.tp
        total.fp += result.fp
        total.fn += result.fn
        total.duplicates += result.duplicates
        total.fragmentation += result.fragmentation
        total.onset_errors.extend(result.onset_errors)
        per_scenario[spec.name] = {
            "kind": spec.kind,
            "expected": [
                {
                    "track_id": item.track_id,
                    "zone_id": item.zone_id,
                    "expect_event": item.expect_event,
                }
                for item in spec.expected
            ],
            "predictions": [
                {
                    "track_id": item.track_id,
                    "zone_id": item.zone_id,
                    "start_s": round(item.start_s, 3),
                    "end_s": None if item.end_s is None else round(item.end_s, 3),
                }
                for item in candidates
            ],
            **result.to_dict(),
        }
    return {
        "aggregate": total.to_dict(),
        "per_scenario": per_scenario,
        "label": "SYNTHETIC",
        "note": (
            "Synthetic event-level evaluation against known expected outcomes. "
            "Not real-world accuracy."
        ),
    }


def run_suite(
    specs: Sequence[ScenarioSpec],
    policy: IntelligencePolicy | None = None,
    *,
    method: str = "B4",
) -> tuple[dict[str, object], dict[str, list[Prediction]], dict[str, float]]:
    """Run one method (B0-B4) over a scenario suite."""
    policy = policy or DEMO_POLICY
    predictions: dict[str, list[Prediction]] = {}
    timings: dict[str, float] = {}
    for spec in specs:
        if method in {"B0", "B1", "B2"}:
            predictions[spec.name] = run_baseline(spec, policy, method)
            timings[spec.name] = 0.0
        else:
            events, _engine, elapsed = run_engine_scenario(spec, policy, variant=method)
            predictions[spec.name] = engine_predictions(events, method)
            timings[spec.name] = elapsed
    return evaluate_predictions(specs, predictions), predictions, timings


def ablation_suite(
    specs: Sequence[ScenarioSpec], policy: IntelligencePolicy | None = None
) -> dict[str, object]:
    """Remove one engine component at a time and compare against the full engine."""
    policy = policy or DEMO_POLICY
    variants: dict[str, dict[str, bool]] = {
        "full": dict(ENGINE_VARIANTS["B4"]),
        "without_context": {**ENGINE_VARIANTS["B4"], "context": False},
        "without_quality_gates": {**ENGINE_VARIANTS["B4"], "quality": False},
        "without_occlusion_handling": {**ENGINE_VARIANTS["B4"], "occlusion": False},
        "without_spatial_hysteresis": {**ENGINE_VARIANTS["B4"], "spatial": False},
        "without_temporal_hysteresis": {**ENGINE_VARIANTS["B4"], "temporal": False},
        "without_robust_motion": {**ENGINE_VARIANTS["B4"], "robust_motion": False},
    }
    results: dict[str, object] = {"label": "SYNTHETIC"}
    for name, flags in variants.items():
        predictions: dict[str, list[Prediction]] = {}
        for spec in specs:
            events = _run_with_flags(spec, policy, flags)
            predictions[spec.name] = engine_predictions(events, name)
        results[name] = evaluate_predictions(specs, predictions)["aggregate"]
    return results


def _run_with_flags(
    spec: ScenarioSpec, policy: IntelligencePolicy, flags: dict[str, bool]
) -> list[PotentialViolationEvent]:
    calibrations = {spec.calibration.source_id: spec.calibration} if spec.calibration else {}
    engine = ViolationEngine(
        list(spec.zones),
        policy,
        calibrations=calibrations,
        enable_context=flags["context"],
        enable_quality_gates=flags["quality"],
        enable_occlusion_handling=flags["occlusion"],
        enable_spatial_hysteresis=flags["spatial"],
        enable_robust_motion=flags["robust_motion"],
        enable_temporal_hysteresis=flags["temporal"],
    )
    for frame in scenario_frames(spec):
        engine.observe(frame)
    engine.finalize("ablation_end")
    return sorted(engine.events.values(), key=lambda e: (e.start_s, e.event_id))


def stress_test(
    track_counts: Sequence[int], frames: int = 300, fps: float = 20.0
) -> dict[str, object]:
    """Engine-only load test with N simultaneously active tracks."""
    from ...contracts import BoundingBox, Track, TrackState
    from ..geometry import Point, PolygonZone, ZoneType

    zone = PolygonZone(
        zone_id="stress",
        name="stress zone",
        source_id="stress",
        points=(Point(100, 250), Point(540, 250), Point(560, 460), Point(80, 460)),
        zone_type=ZoneType.NO_STOPPING,
        resolution=(640, 480),
    )
    policy = IntelligencePolicy()
    results: dict[str, object] = {}
    for count in track_counts:
        engine = ViolationEngine([zone], policy)
        timings: list[float] = []
        for index in range(frames):
            timestamp = index / fps
            tracks = []
            for track_index in range(count):
                x = 80 + ((track_index * 37) % 480) + 6.0 * (index % 40) / 40.0
                y = 300 + (track_index * 17) % 120
                tracks.append(
                    Track(
                        track_id=track_index + 1,
                        source_id="stress",
                        session_id="stress-session",
                        frame_id=index,
                        timestamp_s=timestamp,
                        bbox=BoundingBox(x, y - 40, x + 50, y),
                        class_id=2,
                        class_name="car",
                        confidence=0.8,
                        first_seen_s=0.0,
                        last_seen_s=timestamp,
                        state=TrackState.CONFIRMED,
                        hits=2,
                        age=index,
                    )
                )
            frame = FrameObservations(
                "stress", "stress-session", index, timestamp, 640, 480, tuple(tracks)
            )
            started = time.perf_counter()
            engine.observe(frame)
            timings.append((time.perf_counter() - started) * 1000.0)
        engine.finalize("stress_end")
        timings_sorted = sorted(timings[20:]) or timings
        results[str(count)] = {
            "tracks": count,
            "frames": frames,
            "mean_ms": round(statistics.fmean(timings_sorted), 3),
            "median_ms": round(statistics.median(timings_sorted), 3),
            "p95_ms": round(timings_sorted[int(len(timings_sorted) * 0.95) - 1], 3),
            "max_ms": round(max(timings_sorted), 3),
            "events": len(engine.events),
            "candidates_retained": len(engine.candidates),
        }
    return results
