"""Motion estimation, stationarity hysteresis/duration accounting, and quality scores."""

from __future__ import annotations

import pytest

from qorgau.contracts import FrameQuality, QualityFlag
from qorgau.intelligence.motion import MotionState, ObservationWindow
from qorgau.intelligence.policies import DEFAULT_POLICY, DEMO_POLICY, MotionThresholds
from qorgau.intelligence.quality import assess_quality
from qorgau.intelligence.stationarity import StationarityEstimator


def feed_linear(window: ObservationWindow, speed_px_s: float, seconds: float, fps: float = 20.0):
    steps = int(seconds * fps)
    for index in range(steps):
        window.add(index / fps, 100.0 + speed_px_s * index / fps, 400.0)


class TestObservationWindow:
    def test_rejects_non_monotonic_samples(self):
        window = ObservationWindow(2.0, 60)
        assert window.add(1.0, 0.0, 0.0) is True
        assert window.add(0.5, 1.0, 0.0) is False
        assert window.rejected_samples == 1

    def test_window_is_bounded_in_time_and_count(self):
        window = ObservationWindow(1.0, 10)
        for index in range(100):
            window.add(index / 20.0, float(index), 0.0)
        assert window.features().sample_count <= 10
        assert window.features().span_s <= 1.0 + 1e-9

    def test_linear_motion_is_detected_by_drift(self):
        window = ObservationWindow(2.0, 60)
        feed_linear(window, 30.0, 2.0)
        features = window.features()
        assert features.half_drift_speed == pytest.approx(30.0, rel=0.05)
        assert features.net_speed == pytest.approx(30.0, rel=0.05)

    def test_jitter_has_low_drift_despite_speed_spikes(self):
        window = ObservationWindow(1.5, 60)
        rng = __import__("numpy").random.default_rng(3)
        for index in range(30):
            window.add(index / 20.0, 300.0 + rng.normal(0, 2.0), 420.0 + rng.normal(0, 2.0))
        features = window.features()
        assert features.half_drift_speed < 15.0
        assert features.displacement_from_median < 12.0

    def test_single_sample_has_no_speed(self):
        window = ObservationWindow(2.0, 60)
        window.add(0.0, 10.0, 10.0)
        assert window.features().net_speed is None
        assert window.features().half_drift_speed is None


class TestStationarity:
    def estimator(self, calibrated: bool = False) -> StationarityEstimator:
        return StationarityEstimator(DEMO_POLICY, calibrated=calibrated)

    def test_moving_then_stationary_transitions(self):
        estimator = self.estimator()
        for index in range(40):
            estimator.observe(index / 20.0, 100.0 + 3.0 * index, 400.0)
        assert estimator.state is MotionState.MOVING
        for index in range(40, 120):
            estimator.observe(index / 20.0, 400.0, 400.0)
        evidence = estimator.evidence()
        assert evidence.state is MotionState.STATIONARY
        assert evidence.observed_duration_s >= 2.5

    def test_missing_frames_do_not_extend_observed_duration(self):
        estimator = self.estimator()
        for index in range(60):
            estimator.observe(index / 20.0, 400.0, 400.0)
        before = estimator.evidence().observed_duration_s
        for index in range(60, 70):
            estimator.missing(index / 20.0)
        evidence = estimator.evidence()
        assert evidence.observed_duration_s == pytest.approx(before, abs=1e-9)
        assert evidence.unobserved_duration_s > 0.0

    def test_long_gap_resets_the_candidate_and_flags_degradation(self):
        estimator = self.estimator()
        for index in range(30):
            estimator.observe(index / 20.0, 400.0, 400.0)
        estimator.missing(1.4)
        estimator.missing(3.0)  # 1.6 s gap > 1.5 s tolerance
        assert estimator.evidence().degraded is True
        assert estimator.state is MotionState.UNKNOWN

    def test_speed_threshold_hysteresis_deadband(self):
        # A crawl at 20 px/s sits between enter (15) and exit (25): the state must
        # not flicker once moving.
        estimator = StationarityEstimator(
            DEMO_POLICY,
            calibrated=False,
        )
        for index in range(40):
            estimator.observe(index / 20.0, 100.0 + 4.0 * index, 400.0)
        assert estimator.state is MotionState.MOVING
        for index in range(40, 80):
            estimator.observe(index / 20.0, 100.0 + 4.0 * 40 + 1.0 * (index - 40), 400.0)
        # 20 px/s is inside the deadband: still MOVING, not STATIONARY.
        assert estimator.state is MotionState.MOVING

    def test_metric_mode_uses_metre_units(self):
        estimator = self.estimator(calibrated=True)
        for index in range(40):
            estimator.observe(index / 20.0, 1.0 + 0.5 * index / 20.0, 2.0)
        assert estimator.evidence().features.unit == "m"


class TestPolicyValidation:
    def test_enter_must_be_below_exit(self):
        with pytest.raises(ValueError, match="hysteresis"):
            MotionThresholds(
                stationary_speed_enter=1.0,
                stationary_speed_exit=0.5,
                stationary_displacement=1.0,
                queue_radius=10.0,
                queue_headway=5.0,
            )

    def test_headway_must_not_exceed_radius(self):
        with pytest.raises(ValueError, match="queue_headway"):
            MotionThresholds(
                stationary_speed_enter=0.1,
                stationary_speed_exit=0.2,
                stationary_displacement=1.0,
                queue_radius=5.0,
                queue_headway=10.0,
            )

    def test_demo_and_default_policies_are_valid(self):
        assert DEFAULT_POLICY.policy_id == "default"
        assert DEMO_POLICY.min_stationary_duration_s < DEFAULT_POLICY.min_stationary_duration_s

    def test_zone_override_applies(self):
        policy = DEMO_POLICY.with_overrides({"min_stationary_duration_s": 9.0})
        assert policy.min_stationary_duration_s == 9.0
        assert policy.motion_window_s == DEMO_POLICY.motion_window_s

    def test_unknown_override_rejected(self):
        with pytest.raises(ValueError, match="unknown policy override"):
            DEMO_POLICY.with_overrides({"min_duration_s": 9.0})


class TestQualityAssessment:
    def test_uncalibrated_geometry_is_capped(self):
        quality = assess_quality(
            confidence=0.9,
            box_height_px=80.0,
            observed_coverage=1.0,
            calibration_reliability=None,
            zone_margin_px=20.0,
            frame_quality=None,
            context_known=True,
            gap_s=0.0,
            max_gap_s=1.5,
        )
        assert quality.geometry_quality <= 0.5
        assert "uncalibrated" in quality.flags
        assert 0.0 <= quality.overall <= 1.0

    def test_small_low_confidence_box_scores_lower(self):
        good = assess_quality(
            confidence=0.9,
            box_height_px=60.0,
            observed_coverage=1.0,
            calibration_reliability=0.9,
            zone_margin_px=20.0,
            frame_quality=None,
            context_known=True,
            gap_s=0.0,
            max_gap_s=1.5,
        )
        bad = assess_quality(
            confidence=0.25,
            box_height_px=10.0,
            observed_coverage=0.3,
            calibration_reliability=None,
            zone_margin_px=1.0,
            frame_quality=FrameQuality(
                flag=QualityFlag.LOW_LIGHT,
                mean_luma=10.0,
                median_luma=8.0,
                dark_ratio=0.9,
                saturated_ratio=0.0,
                contrast=8.0,
            ),
            context_known=False,
            gap_s=1.2,
            max_gap_s=1.5,
        )
        assert bad.overall < good.overall
        assert "box_below_minimum" in bad.flags
        assert "frame_low_light" in bad.flags

    def test_scores_are_not_probabilities(self):
        quality = assess_quality(
            confidence=0.5,
            box_height_px=40.0,
            observed_coverage=0.5,
            calibration_reliability=None,
            zone_margin_px=10.0,
            frame_quality=None,
            context_known=False,
            gap_s=0.0,
            max_gap_s=1.5,
        )
        payload = quality.to_dict()
        assert payload["note"] == "heuristic indicators, not probabilities"
        assert all(
            0.0 <= payload[key] <= 1.0
            for key in (
                "geometry_quality",
                "observation_quality",
                "temporal_coverage",
                "context_quality",
                "overall",
            )
        )
