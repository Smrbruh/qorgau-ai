"""AST-VDE evaluation package (synthetic scenario suite, baselines, metrics)."""

from __future__ import annotations

from .baselines import Prediction, run_baseline
from .harness import (
    ENGINE_VARIANTS,
    ablation_suite,
    engine_predictions,
    evaluate_predictions,
    run_engine_scenario,
    run_suite,
    scenario_frames,
    stress_test,
)
from .scenarios import (
    HELDOUT_SEED_BASE,
    SCENARIO_KINDS,
    ExpectedEvent,
    ScenarioSpec,
    TrackScript,
    build_scenario,
    build_suite,
    generate_frames,
)

__all__ = [
    "ENGINE_VARIANTS",
    "HELDOUT_SEED_BASE",
    "SCENARIO_KINDS",
    "ExpectedEvent",
    "Prediction",
    "ScenarioSpec",
    "TrackScript",
    "ablation_suite",
    "build_scenario",
    "build_suite",
    "engine_predictions",
    "evaluate_predictions",
    "generate_frames",
    "run_baseline",
    "run_engine_scenario",
    "run_suite",
    "scenario_frames",
    "stress_test",
]
