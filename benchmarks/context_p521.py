"""P5.2.1 development and locked, paired synthetic context evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from qorgau.config import PROJECT_ROOT
from qorgau.intelligence.context_experiment import ContextIntelligenceEngine
from qorgau.intelligence.engine import ViolationEngine
from qorgau.intelligence.evaluation.harness import engine_predictions
from qorgau.intelligence.evaluation.stress_scenarios import (
    CONTEXT_CASES,
    StressScene,
    build_stress_scene,
)
from qorgau.intelligence.policies import load_policy
from qorgau.intelligence.state import EpisodeState
from scientific_p52 import interval, metric_values, score_scene, stratified_draws, summarize

DEV_SEED, LOCKED_SEED = 820_000, 920_000
DEV_REPEATS, LOCKED_REPEATS = 3, 8
BOOTSTRAP_REPEATS = 2000
ARMS = {
    "original": ("legacy", False),
    "headway": ("headway", False),
    "collective": ("collective", False),
    "temporal": ("temporal", False),
    "gap_only": ("legacy", True),
    "candidate": ("collective", True),
}
QUEUE_CASES = {"queue", "queue_stop_go"}
FROZEN_FILES = (
    "benchmarks/context_p521.py",
    "benchmarks/scientific_p52.py",
    "src/qorgau/intelligence/context_experiment.py",
    "src/qorgau/intelligence/engine.py",
    "src/qorgau/intelligence/queue.py",
    "src/qorgau/intelligence/stationarity.py",
    "src/qorgau/intelligence/evaluation/stress_scenarios.py",
    "configs/demo_policy.yaml",
)


def fingerprints() -> dict[str, str]:
    return {
        path: hashlib.sha256((PROJECT_ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in FROZEN_FILES
    }


def scene_trial(scene: StressScene, name: str, policy) -> tuple[np.ndarray, dict, list[float]]:
    calibration = {scene.zone.source_id: scene.calibration} if scene.calibration else {}
    mode, gaps = ARMS[name]
    if name == "original":
        engine = ViolationEngine([scene.zone], policy, calibrations=calibration)
    else:
        engine = ContextIntelligenceEngine(
            [scene.zone], policy, calibrations=calibration, context_mode=mode, gaps=gaps
        )
    recent_exemptions = set()
    timings = []
    for frame in scene.frames:
        start = time.perf_counter_ns()
        engine.observe(frame)
        timings.append((time.perf_counter_ns() - start) / 1_000_000)
        for candidate in engine.candidates.values():
            if candidate.state is EpisodeState.QUEUE_SUSPECTED:
                for truth in scene.truth:
                    if (
                        truth.onset_s <= frame.timestamp_s < truth.end_s
                        and candidate.zone.zone_id == truth.zone_id
                        and scene.identities[candidate.track_id] == truth.physical_id
                    ):
                        recent_exemptions.add(truth.physical_id)
    engine.finalize("synthetic_end")
    predictions = engine_predictions(list(engine.events.values()), "B4")
    scores = score_scene(scene, predictions)

    # Separate explicit queue exemptions from positive episodes left unresolved.
    queue_exempt_misses = sum(
        truth.physical_id in recent_exemptions
        and not score_scene(
            replace(scene, truth=(truth,)),
            predictions,
        )[0]
        for truth in scene.truth
    )
    metadata = {
        "seed": scene.seed,
        "case": scene.case,
        "positive_abstentions": int(scores[2]) - queue_exempt_misses,
        "positive_queue_exempt_misses": queue_exempt_misses,
        "fragment_links": engine.stats.get("fragment_links", 0),
        "frames": len(scene.frames),
    }
    return scores, metadata, timings


def study(phase: str, arm: str) -> dict:
    policy = load_policy(PROJECT_ROOT / "configs/demo_policy.yaml")
    base, repeats = (
        (DEV_SEED, DEV_REPEATS) if phase == "development" else (LOCKED_SEED, LOCKED_REPEATS)
    )
    scenes = [
        build_stress_scene(case, base + 1000 * index + j)
        for index, case in enumerate(CONTEXT_CASES)
        for j in range(repeats)
    ]
    names = tuple(ARMS) if phase == "development" else ("original", arm)
    trials: dict = {name: [] for name in names}
    for index, scene in enumerate(scenes):
        # Alternate order to distribute timing and cache effects.
        for name in names if index % 2 == 0 else names[::-1]:
            trials[name].append(scene_trial(scene, name, policy))
    draws = stratified_draws(repeats, BOOTSTRAP_REPEATS, len(CONTEXT_CASES))
    matrices = {name: np.stack([trial[0] for trial in runs]) for name, runs in trials.items()}
    summaries = {}
    case_column = np.array([scene.case for scene in scenes])
    positives = sum(len(scene.truth) for scene in scenes)
    combined_samples = []
    for scene in scenes:
        if scene.case == "combined":
            for truth in scene.truth:
                combined_samples.extend(
                    any(
                        scene.identities[track.track_id] == truth.physical_id
                        for track in frame.tracks
                    )
                    for frame in scene.frames
                    if truth.onset_s <= frame.timestamp_s < truth.end_s
                )
    for name, matrix in matrices.items():
        metadata = [trial[1] for trial in trials[name]]
        latencies = [t for trial in trials[name] for t in trial[2]]
        abstentions = sum(row["positive_abstentions"] for row in metadata)
        summaries[name] = {
            **summarize(matrix, draws),
            "queue_false_positives": int(matrix[np.isin(case_column, list(QUEUE_CASES)), 1].sum()),
            "combined_missed": int(matrix[case_column == "combined", 2].sum()),
            "positive_abstentions": abstentions,
            "positive_review_coverage": round(float(matrix[:, 0].sum()) / positives, 5),
            "positive_decision_coverage": round((positives - abstentions) / positives, 5),
            "positive_queue_exempt_misses": sum(
                row["positive_queue_exempt_misses"] for row in metadata
            ),
            "fragment_links": sum(row["fragment_links"] for row in metadata),
            "engine_ms_p50_p95": np.quantile(latencies, [0.5, 0.95]).round(5).tolist(),
            "by_case": {case: summarize(matrix[case_column == case]) for case in CONTEXT_CASES},
            "scene_scores": matrix.round(6).tolist(),
            "scene_metadata": metadata,
        }
    original = metric_values(matrices["original"][draws].sum(axis=1))
    paired = {}
    for name in names[1:]:
        candidate = metric_values(matrices[name][draws].sum(axis=1))
        paired[name] = {
            metric: interval(candidate[:, i] - original[:, i])
            for i, metric in enumerate(("precision", "recall", "f1"))
        }
    return {
        "label": "SYNTHETIC",
        "phase": phase,
        "seed_base": base,
        "repeats_per_case": repeats,
        "seed_rule": "base + 1000 * case index + repeat",
        "cases": CONTEXT_CASES,
        "positives": positives,
        "combined_input_sample_coverage": round(sum(combined_samples) / len(combined_samples), 5),
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "paired_delta_ci95": paired,
        "results": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "locked"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args()
    arm = "candidate"
    if args.phase == "locked":
        if args.lock is None:
            parser.error("a frozen candidate lock is required")
        lock = json.loads(args.lock.read_text(encoding="utf-8"))
        if lock["fingerprints"] != fingerprints():
            parser.error("evaluation inputs or implementation changed after locking")
        arm = lock["arm"]
        if arm not in ARMS or arm == "original":
            parser.error("lock must select an experimental arm")
    result = study(args.phase, arm)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, row in result["results"].items():
        print(
            name,
            *(row[key] for key in ("f1", "recall", "queue_false_positives", "combined_missed")),
        )


if __name__ == "__main__":
    main()
