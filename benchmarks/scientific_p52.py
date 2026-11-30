"""Paired Monte Carlo comparison using the independent synthetic road generator."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from qorgau.config import PROJECT_ROOT
from qorgau.intelligence.engine import ViolationEngine
from qorgau.intelligence.evaluation.baselines import Prediction, run_baseline_frames
from qorgau.intelligence.evaluation.harness import ENGINE_VARIANTS, engine_predictions
from qorgau.intelligence.evaluation.stress_scenarios import CASES, StressScene, build_stress_scene
from qorgau.intelligence.policies import IntelligencePolicy, load_policy

METHODS = ("B0", "B1", "B2", "B3", "B4")
TUNING_SEED = 520_000
EVALUATION_SEED = 620_000
BOOTSTRAP_SEED = 722_013
EARLY_GRACE_S = 2.75
METRICS = ("precision", "recall", "f1", "false_positives", "duplicates", "onset_mae_s")


def run_method(scene: StressScene, policy: IntelligencePolicy, method: str) -> list[Prediction]:
    if method not in ENGINE_VARIANTS:
        return run_baseline_frames(scene.frames, (scene.zone,), policy, method)
    flags = ENGINE_VARIANTS[method]
    calibration = {scene.zone.source_id: scene.calibration} if scene.calibration is not None else {}
    engine = ViolationEngine(
        [scene.zone],
        policy,
        calibrations=calibration,
        enable_context=flags["context"],
        enable_quality_gates=flags["quality"],
        enable_occlusion_handling=flags["occlusion"],
        enable_spatial_hysteresis=flags["spatial"],
        enable_robust_motion=flags["robust_motion"],
        enable_temporal_hysteresis=flags["temporal"],
    )
    for frame in scene.frames:
        engine.observe(frame)
    engine.finalize("synthetic_scene_end")
    return engine_predictions(list(engine.events.values()), method)


def score_scene(scene: StressScene, predictions: Sequence[Prediction]) -> np.ndarray:
    """One match per physical vehicle/zone episode, including aliases after fragmentation."""
    matched: set[int] = set()
    repeats: set[int] = set()
    onset_abs_sum = 0.0
    for truth in scene.truth:
        eligible = [
            index
            for index, prediction in enumerate(predictions)
            if index not in matched
            and scene.identities[prediction.track_id] == truth.physical_id
            and prediction.zone_id == truth.zone_id
            and truth.onset_s - EARLY_GRACE_S <= prediction.start_s < truth.end_s
            and (prediction.end_s is None or prediction.end_s >= truth.onset_s)
        ]
        if eligible:
            closest = min(
                eligible, key=lambda index: abs(predictions[index].start_s - truth.onset_s)
            )
            matched.add(closest)
            repeats.update(eligible)
            onset_abs_sum += abs(predictions[closest].start_s - truth.onset_s)
    tp = len(matched)
    return np.array(
        [tp, len(predictions) - tp, len(scene.truth) - tp, len(repeats - matched), onset_abs_sum]
    )


def metric_values(totals: np.ndarray) -> np.ndarray:
    tp, fp, fn, duplicates, error_sum = np.moveaxis(totals, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack(
            (
                np.nan_to_num(tp / (tp + fp)),
                np.nan_to_num(tp / (tp + fn)),
                np.nan_to_num(2 * tp / (2 * tp + fp + fn)),
                fp,
                duplicates,
                error_sum / tp,
            ),
            axis=-1,
        )


def summarize(rows: np.ndarray, draws: np.ndarray | None = None) -> dict:
    totals = rows.sum(axis=0)
    result = dict(zip(("tp", "fp", "fn"), map(int, totals[:3]), strict=True))
    for name, value in zip(METRICS, metric_values(totals), strict=True):
        result[name] = round(float(value), 5) if np.isfinite(value) else None
    if draws is not None:
        boot = metric_values(rows[draws].sum(axis=1))
        result["ci95"] = {
            name: interval(values) for name, values in zip(METRICS, boot.T, strict=True)
        }
    return result


def interval(values: np.ndarray) -> list[float] | None:
    finite = values[np.isfinite(values)]
    return np.round(np.quantile(finite, [0.025, 0.975]), 5).tolist() if finite.size else None


def stratified_draws(repeats: int, draws: int, strata: int = len(CASES)) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return np.concatenate(
        [rng.integers(i * repeats, (i + 1) * repeats, (draws, repeats)) for i in range(strata)],
        axis=1,
    )


def sample_batch(seed: int, repeats: int) -> list[StressScene]:
    return [
        build_stress_scene(case, seed + 1000 * index + j)
        for index, case in enumerate(CASES)
        for j in range(repeats)
    ]


def score_batch(
    scenes: Sequence[StressScene], policy: IntelligencePolicy, method: str
) -> np.ndarray:
    return np.stack([score_scene(scene, run_method(scene, policy, method)) for scene in scenes])


def policy_trials(policy: IntelligencePolicy) -> dict[str, IntelligencePolicy]:
    trials = {"default": policy}
    settings = {
        "min_stationary_duration_s": (2.25, 3.75),
        "zone_hysteresis_px": (2.0, 6.0),
        "max_observation_gap_s": (0.75, 2.25),
        "min_observed_coverage": (0.35, 0.70),
    }
    for field, values in settings.items():
        for value in values:
            trials[f"{field}={value:g}"] = replace(policy, **{field: value})
    for scale in (0.75, 1.25):
        thresholds = {
            key: replace(
                getattr(policy, key),
                stationary_speed_enter=getattr(policy, key).stationary_speed_enter * scale,
                stationary_speed_exit=getattr(policy, key).stationary_speed_exit * scale,
            )
            for key in ("metric", "uncalibrated")
        }
        trials[f"speed_thresholds_x{scale:g}"] = replace(policy, **thresholds)
    for value in (1, 3):
        trials[f"queue_min_neighbors={value}"] = replace(policy, queue_min_neighbors=value)
    return trials


def study(tuning_repeats: int, held_repeats: int, bootstrap_repeats: int) -> dict:
    policy = load_policy(PROJECT_ROOT / "configs/demo_policy.yaml")
    tuning_scenes = sample_batch(TUNING_SEED, tuning_repeats)
    variants = policy_trials(policy)
    tuning = {}
    for label, variant in variants.items():
        tuning[label] = summarize(score_batch(tuning_scenes, variant, "B4"))
    chosen = max(tuning, key=lambda label: tuning[label]["f1"])
    scenes = sample_batch(EVALUATION_SEED, held_repeats)
    assert {item.seed for item in tuning_scenes}.isdisjoint(item.seed for item in scenes)
    case_order = np.array([item.case for item in scenes])
    draws = stratified_draws(held_repeats, bootstrap_repeats)
    scores = {method: score_batch(scenes, policy, method) for method in METHODS}
    if chosen != "default":
        scores["B4_tuning_selection"] = score_batch(scenes, variants[chosen], "B4")
    calibration_scenes = [scene for scene in scenes if scene.clean_calibration is not None]
    corrected = [
        replace(scene, calibration=scene.clean_calibration) for scene in calibration_scenes
    ]
    calibration_draws = stratified_draws(held_repeats, bootstrap_repeats, strata=2)
    delta = (
        metric_values(scores["B4"][draws].sum(axis=1))[:, 2]
        - metric_values(scores["B3"][draws].sum(axis=1))[:, 2]
    )
    return {
        "label": "SYNTHETIC",
        "note": "Synthetic episode outcomes conditional on this generator. Human review remains mandatory.",
        "numpy_version": np.__version__,
        "settings": {
            "cases": CASES,
            "tuning_seed_base": TUNING_SEED,
            "evaluation_seed_base": EVALUATION_SEED,
            "seed_rule": "base + 1000 * zero_based_case_index + zero_based_repeat",
            "tuning_repeats_per_case": tuning_repeats,
            "evaluation_repeats_per_case": held_repeats,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_repeats": bootstrap_repeats,
            "confidence_interval": "case-stratified whole-scenario paired percentile bootstrap",
            "onset_mae": "seconds from latent stop onset among matched episodes",
            "early_start_grace_s": EARLY_GRACE_S,
            "match": "physical vehicle and zone, temporal overlap, closest onset, one per truth",
        },
        "tuning_selection": chosen,
        "tuning_sensitivity": tuning,
        "held_out": {
            name: {
                "overall": summarize(rows, draws),
                "by_case": {case: summarize(rows[case_order == case]) for case in CASES},
                "scenario_rows_tp_fp_fn_dup_abs_error_s": rows.round(5).tolist(),
            }
            for name, rows in scores.items()
        },
        "held_out_seeds_in_row_order": [scene.seed for scene in scenes],
        "paired_b4_minus_b3_f1_ci95": interval(delta),
        "calibration_pair": {
            "perturbed": summarize(
                score_batch(calibration_scenes, policy, "B4"), calibration_draws
            ),
            "exact": summarize(score_batch(corrected, policy, "B4"), calibration_draws),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tuning-repeats", type=int, default=3, choices=range(1, 21))
    parser.add_argument("--held-repeats", type=int, default=8, choices=range(1, 21))
    parser.add_argument(
        "--bootstrap-repeats", type=int, default=2000, choices=range(10, 10001), metavar="N"
    )
    args = parser.parse_args()
    started = time.perf_counter()
    result = study(args.tuning_repeats, args.held_repeats, args.bootstrap_repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps({"output": str(args.output), "seconds": round(time.perf_counter() - started, 2)})
    )


if __name__ == "__main__":
    main()
