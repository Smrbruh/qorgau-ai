"""Zone/policy configuration, event serialisation, replay and evaluation harness."""

from __future__ import annotations

import json

import pytest
import yaml

from qorgau.config import PROJECT_ROOT
from qorgau.intelligence.engine import ViolationEngine
from qorgau.intelligence.evaluation import (
    HELDOUT_SEED_BASE,
    Prediction,
    build_scenario,
    build_suite,
    evaluate_predictions,
    run_baseline,
    run_suite,
    scenario_frames,
)
from qorgau.intelligence.events import PotentialViolationEvent, ReviewStatus
from qorgau.intelligence.policies import DEMO_POLICY, PolicyError, load_policy
from qorgau.intelligence.serialization import (
    EventJsonlWriter,
    iter_replay_frames,
    load_tracks_by_frame,
    replay,
)
from qorgau.intelligence.zones import ZoneConfigError, load_zones

ZONES_PATH = PROJECT_ROOT / "configs" / "zones.example.yaml"
SYNTHETIC_ZONES = PROJECT_ROOT / "configs" / "zones.synthetic-demo.yaml"


class TestZoneConfig:
    def test_example_zone_file_is_valid(self):
        config = load_zones(ZONES_PATH)
        assert config.schema_version == 1
        assert "data/raw/gothenburg.ogv" in config.sources
        entry = config.for_source("data/raw/gothenburg.ogv")
        assert entry is not None
        assert entry.resolution == (640, 480)
        assert {zone.zone_id for zone in entry.zones} == {"demo_right_lane", "demo_median_monitor"}
        assert entry.calibration is None

    def test_synthetic_demo_zones_match_scenario_geometry(self):
        config = load_zones(SYNTHETIC_ZONES)
        assert config.for_source("scenario") is not None

    def test_rejects_duplicate_zone_ids(self, tmp_path):
        path = tmp_path / "zones.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "sources": [
                        {
                            "source_id": "s",
                            "resolution": [640, 480],
                            "zones": [
                                {"id": "z", "points": [[0, 0], [10, 0], [10, 10]]},
                                {"id": "z", "points": [[20, 20], [30, 20], [30, 30]]},
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ZoneConfigError, match="duplicate zone id"):
            load_zones(path)

    def test_rejects_points_outside_resolution(self, tmp_path):
        path = tmp_path / "zones.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "sources": [
                        {
                            "source_id": "s",
                            "resolution": [100, 100],
                            "zones": [{"id": "z", "points": [[0, 0], [200, 0], [10, 10]]}],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ZoneConfigError, match="outside the configured resolution"):
            load_zones(path)

    def test_rejects_self_intersecting_zone(self, tmp_path):
        path = tmp_path / "zones.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "sources": [
                        {
                            "source_id": "s",
                            "resolution": [100, 100],
                            "zones": [
                                {"id": "z", "points": [[0, 0], [100, 100], [100, 0], [20, 50]]}
                            ],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ZoneConfigError, match="self-intersect"):
            load_zones(path)

    def test_rejects_unknown_zone_type(self, tmp_path):
        path = tmp_path / "zones.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "sources": [
                        {
                            "source_id": "s",
                            "resolution": [100, 100],
                            "zones": [
                                {
                                    "id": "z",
                                    "type": "SPEED_LIMIT",
                                    "points": [[0, 0], [10, 0], [10, 10]],
                                }
                            ],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ZoneConfigError, match="type must be one of"):
            load_zones(path)

    def test_rejects_missing_file(self):
        with pytest.raises(ZoneConfigError, match="not found"):
            load_zones("configs/does-not-exist.yaml")

    def test_calibration_is_loaded_and_validated(self, tmp_path):
        payload = {
            "sources": [
                {
                    "source_id": "cam",
                    "resolution": [640, 480],
                    "calibration": {
                        "id": "plane",
                        "image_points": [[160, 450], [560, 450], [520, 300], [200, 300]],
                        "world_points": [[0, 0], [24, 0], [24, 18], [0, 18]],
                    },
                    "zones": [
                        {"id": "z", "points": [[200, 320], [500, 320], [520, 440], [180, 440]]}
                    ],
                }
            ]
        }
        path = tmp_path / "zones.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        config = load_zones(path)
        entry = config.for_source("cam")
        assert entry.calibration is not None
        assert entry.calibration.calibration_id == "plane"
        assert entry.calibration.reliability <= 0.6

    def test_collinear_calibration_is_rejected(self, tmp_path):
        payload = {
            "sources": [
                {
                    "source_id": "cam",
                    "resolution": [640, 480],
                    "calibration": {
                        "id": "bad",
                        "image_points": [[0, 0], [10, 0], [20, 0], [30, 0]],
                        "world_points": [[0, 0], [1, 0], [2, 0], [3, 0]],
                    },
                    "zones": [{"id": "z", "points": [[0, 0], [10, 0], [10, 10]]}],
                }
            ]
        }
        path = tmp_path / "zones.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with pytest.raises(ZoneConfigError, match="calibration"):
            load_zones(path)


class TestPolicyFiles:
    def test_default_and_demo_policy_files_load(self):
        default = load_policy(PROJECT_ROOT / "configs" / "intelligence.default.yaml")
        demo = load_policy(PROJECT_ROOT / "configs" / "demo_policy.yaml")
        assert default.policy_id == "default"
        assert demo.min_stationary_duration_s <= default.min_stationary_duration_s
        assert default.metric.stationary_speed_exit == pytest.approx(0.5)

    def test_unknown_policy_key_rejected(self, tmp_path):
        path = tmp_path / "policy.yaml"
        path.write_text(yaml.safe_dump({"min_duration_s": 3}), encoding="utf-8")
        with pytest.raises(PolicyError, match="unknown policy key"):
            load_policy(path)

    def test_bad_weight_rejected(self, tmp_path):
        path = tmp_path / "policy.yaml"
        path.write_text(yaml.safe_dump({"scoring": {"weights": {"zone": 5.0}}}), encoding="utf-8")
        with pytest.raises(PolicyError, match="weight"):
            load_policy(path)

    def test_invalid_threshold_rejected(self, tmp_path):
        path = tmp_path / "policy.yaml"
        path.write_text(
            yaml.safe_dump({"uncalibrated": {"stationary_speed_exit": 1.0}}), encoding="utf-8"
        )
        with pytest.raises(PolicyError, match="hysteresis"):
            load_policy(path)


class TestSerialization:
    def write_clip(self, tmp_path, frames):
        tracks_path = tmp_path / "tracks.jsonl"
        timeline_path = tmp_path / "tracks.timeline.jsonl"
        with (
            tracks_path.open("w", encoding="utf-8") as tracks,
            timeline_path.open("w", encoding="utf-8") as timeline,
        ):
            for frame in frames:
                for track in frame.tracks:
                    tracks.write(json.dumps(track.to_dict()) + "\n")
                timeline.write(
                    json.dumps(
                        {
                            "frame_id": frame.frame_id,
                            "video_time_s": frame.timestamp_s,
                            "session_id": frame.session_id,
                            "width": frame.width,
                            "height": frame.height,
                            "observation_count": len(frame.tracks),
                        }
                    )
                    + "\n"
                )
        return tracks_path, timeline_path

    def test_replay_with_timeline_reconstructs_empty_frames(self, tmp_path):
        scenario = build_scenario("empty_frames", 1019)
        frames = scenario_frames(scenario)
        tracks_path, timeline_path = self.write_clip(tmp_path, frames)
        by_frame = load_tracks_by_frame(tracks_path)
        assert len(by_frame) < len(frames)  # some frames have no observations
        replayed = list(
            iter_replay_frames(
                tracks_path,
                timeline_path=timeline_path,
                source_id="scenario",
                resolution=(640, 480),
            )
        )
        assert len(replayed) == len(frames)
        assert any(not frame.tracks for frame in replayed)

    def test_replay_without_timeline_uses_observed_frames_only(self, tmp_path):
        scenario = build_scenario("stop_inside", 1002)
        frames = scenario_frames(scenario)
        tracks_path, _ = self.write_clip(tmp_path, frames)
        replayed = list(
            iter_replay_frames(tracks_path, source_id="scenario", resolution=(640, 480))
        )
        assert len(replayed) <= len(frames)

    def test_invalid_jsonl_row_raises(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"frame_id": 1}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="invalid track JSONL"):
            load_tracks_by_frame(path)

    def test_event_jsonl_writer_round_trip(self, tmp_path):
        scenario = build_scenario("stop_inside", 1002)
        engine = ViolationEngine(list(scenario.zones), DEMO_POLICY)
        for frame in scenario_frames(scenario):
            engine.observe(frame)
        engine.finalize("end")
        events = list(engine.events.values())
        assert events
        path = tmp_path / "events.jsonl"
        with EventJsonlWriter(path) as writer:
            for event in events:
                writer.write_event(event, "test")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert rows[0]["record_type"] == "event_update"
        restored = PotentialViolationEvent.from_dict(rows[0]["event"])
        assert restored.event_id == events[0].event_id
        assert restored.review_status is ReviewStatus.PENDING_REVIEW

    def test_replay_matches_direct_engine_run(self, tmp_path):
        scenario = build_scenario("stop_inside", 1002)
        frames = scenario_frames(scenario)
        engine = ViolationEngine(list(scenario.zones), DEMO_POLICY)
        for frame in frames:
            engine.observe(frame)
        engine.finalize("end")
        direct = set(engine.events)
        tracks_path, timeline_path = self.write_clip(tmp_path, frames)
        replay_engine = ViolationEngine(list(scenario.zones), DEMO_POLICY)
        events = replay(
            replay_engine,
            tracks_path,
            timeline_path=timeline_path,
            source_id="scenario",
            resolution=(640, 480),
        )
        assert {event.event_id for event in events} == direct


class TestEvaluationHarness:
    def test_suite_has_thirty_deterministic_scenarios(self):
        suite = build_suite(seed_base=HELDOUT_SEED_BASE)
        assert len(suite) == 30
        again = build_suite(seed_base=HELDOUT_SEED_BASE)
        assert [spec.name for spec in suite] == [spec.name for spec in again]

    def test_scenario_generation_is_reproducible(self):
        first = list(scenario_frames(build_scenario("queue", 1000)))
        second = list(scenario_frames(build_scenario("queue", 1000)))
        assert len(first) == len(second)
        assert first[10].tracks[0].bbox == second[10].tracks[0].bbox

    def test_baselines_run_and_produce_predictions(self):
        scenario = build_scenario("stop_inside", 1002)
        for level in ("B0", "B1", "B2"):
            predictions = run_baseline(scenario, DEMO_POLICY, level)
            assert predictions
            assert all(prediction.method == level for prediction in predictions)

    def test_matching_metrics_are_computed_correctly(self):
        scenario = build_scenario("stop_inside", 1002)
        perfect = {scenario.name: [Prediction(1, "zone_a", 4.0, 10.0, "B4")]}
        result = evaluate_predictions([scenario], perfect)["aggregate"]
        assert result["tp"] == 1 and result["fp"] == 0 and result["fn"] == 0
        assert result["precision"] == 1.0 and result["recall"] == 1.0

        missed = {scenario.name: []}
        result = evaluate_predictions([scenario], missed)["aggregate"]
        assert result["fn"] == 1

        spurious = {
            scenario.name: [
                Prediction(1, "zone_a", 4.0, 10.0, "B4"),
                Prediction(1, "zone_a", 4.2, 10.0, "B4"),
            ]
        }
        result = evaluate_predictions([scenario], spurious)["aggregate"]
        assert result["duplicate_predictions"] == 1

    def test_run_suite_labels_results_as_synthetic(self):
        suite = build_suite(seed_base=HELDOUT_SEED_BASE, count=3)
        report, predictions, _timings = run_suite(suite, DEMO_POLICY, method="B3")
        assert report["label"] == "SYNTHETIC"
        assert "not real-world accuracy" in report["note"].lower()
        assert len(predictions) == len(suite)

    def test_event_lifecycle_serialised(self):
        scenario = build_scenario("stop_inside", 1002)
        engine = ViolationEngine(list(scenario.zones), DEMO_POLICY)
        for frame in scenario_frames(scenario):
            engine.observe(frame)
        engine.finalize("end")
        event = next(iter(engine.events.values()))
        payload = event.to_dict()
        assert payload["lifecycle_status"] in ("OPEN", "CLOSED", "INTERRUPTED")
        assert payload["schema_version"] == "1.0"
        assert json.dumps(payload)  # JSON-serialisable
