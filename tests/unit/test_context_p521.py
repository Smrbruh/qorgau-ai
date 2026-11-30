"""Check that experimental observation continuation never fills in missing time."""

import pytest

from qorgau.intelligence.context_experiment import ContextIntelligenceEngine
from qorgau.intelligence.evaluation.stress_scenarios import build_stress_scene
from qorgau.intelligence.motion import MotionState
from qorgau.intelligence.policies import DEMO_POLICY
from qorgau.intelligence.stationarity import GapAwareStationarity


def test_gap_is_counted_once_and_only_real_samples_accrue_dwell():
    estimator = GapAwareStationarity(DEMO_POLICY, False)
    for index in range(41):
        estimator.observe(index / 10, 20, 30)
    before = estimator.evidence().observed_duration_s
    for timestamp in (4.2, 4.4, 4.6):
        estimator.missing(timestamp)
    assert estimator.evidence().unobserved_duration_s == pytest.approx(0.6)
    recovered = estimator.observe(4.8, 20, 30)
    assert recovered.observed_duration_s == pytest.approx(before)
    assert recovered.unobserved_duration_s == pytest.approx(0.8)
    assert recovered.state is MotionState.STATIONARY


def test_displaced_endpoint_starts_a_fresh_motion_window():
    estimator = GapAwareStationarity(DEMO_POLICY, False)
    for index in range(41):
        estimator.observe(index / 10, 20, 30)
    estimator.missing(4.2)
    recovered = estimator.observe(4.4, 80, 30)
    assert recovered.features.sample_count == 1
    assert recovered.observed_duration_s == 0.0


def test_independent_parked_neighbors_are_not_exempted_by_collective_mode():
    scene = build_stress_scene("parked_neighbors", 832_000)
    engine = ContextIntelligenceEngine([scene.zone], DEMO_POLICY, context_mode="collective")
    for frame in scene.frames:
        engine.observe(frame)
    engine.finalize()
    assert {event.track_id for event in engine.events.values()} == {1, 2, 3}
