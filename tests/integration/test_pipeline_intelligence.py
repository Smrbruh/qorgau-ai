"""Integrated pipeline + AST-VDE: events, timeline, replay consistency, cleanup."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from qorgau.contracts import BoundingBox, Detection, FramePacket
from qorgau.intelligence.context_experiment import ContextIntelligenceEngine
from qorgau.intelligence.engine import ViolationEngine
from qorgau.intelligence.policies import load_policy
from qorgau.intelligence.serialization import replay
from qorgau.intelligence.zones import load_zones
from qorgau.vision.pipeline import VisionPipeline
from qorgau.vision.sources import FileVideoSource

POLICY_PATH = Path(__file__).resolve().parents[2] / "configs" / "demo_policy.yaml"


class StoppingCarDetector:
    """TEST-ONLY mock detector: a car that approaches, stops, then leaves.

    It runs no neural network and exists solely to exercise the P1 -> P2 plumbing
    deterministically. It is never used by the CLI or by any benchmark.
    """

    name = "mock-stopping-car-test-only"
    input_size = (416, 416)

    def __init__(self, fps: float = 20.0) -> None:
        self.fps = fps
        self.last_timings = {
            "preprocess_ms": 0.3,
            "inference_ms": 0.9,
            "postprocess_ms": 0.2,
        }

    def warmup(self) -> None:
        return None

    def detect(self, frame: FramePacket) -> list[Detection]:
        t = frame.frame_index / self.fps
        if t < 2.0:
            x = 80.0 + 35.0 * t
        elif t < 8.0:
            x = 150.0
        else:
            x = 150.0 + 40.0 * (t - 8.0)
        box = BoundingBox(x - 20, 142, x + 20, 170)
        return [
            Detection(
                frame_id=frame.frame_id,
                source_id=frame.source_id,
                timestamp_s=frame.timestamp_s,
                bbox=box,
                class_id=2,
                class_name="car",
                confidence=0.88,
            )
        ]


def write_zone_config(path: Path, clip: Path) -> Path:
    payload = {
        "schema_version": 1,
        "sources": [
            {
                "source_id": str(clip),
                "resolution": [320, 240],
                "zones": [
                    {
                        "id": "zone_demo",
                        "name": "integration zone",
                        "type": "NO_STOPPING",
                        "version": "1",
                        "points": [[60, 120], [260, 120], [280, 220], [40, 220]],
                        "hysteresis_px": 4,
                        "flow_direction": [1, 0],
                    }
                ],
            }
        ],
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_context_intelligence_opt_in_preserves_pending_review_contract(
    app_config, synthetic_clip, tmp_path
):
    clip = synthetic_clip(frames=210, size=(320, 240), fps=20.0)
    zones = write_zone_config(tmp_path / "zones.yaml", clip)
    events = tmp_path / "events.jsonl"
    config = replace(
        app_config,
        intelligence=replace(
            app_config.intelligence,
            policy_path=str(POLICY_PATH),
            enable_context_intelligence=True,
        ),
        pipeline=replace(app_config.pipeline, zones_path=str(zones), events_output=str(events)),
    )
    pipeline = VisionPipeline(config, FileVideoSource(str(clip), config), StoppingCarDetector())
    assert isinstance(pipeline._engine, ContextIntelligenceEngine)
    assert pipeline._engine.context_mode == "collective"
    try:
        result = pipeline.run()
    finally:
        pipeline.close()
    assert result.events_emitted == 1
    for line in events.read_text(encoding="utf-8").splitlines():
        assert json.loads(line)["event"]["review_status"] == "PENDING_REVIEW"


def test_integrated_run_emits_pending_event_and_replay_matches(
    app_config, synthetic_clip, tmp_path, monkeypatch
):
    monkeypatch.setattr("qorgau.vision.pipeline.load_policy", lambda path: load_policy(POLICY_PATH))
    clip = synthetic_clip(frames=300, size=(320, 240), fps=20.0)
    zones = write_zone_config(tmp_path / "zones.yaml", clip)
    events_path = tmp_path / "events.jsonl"
    tracks_path = tmp_path / "tracks.jsonl"
    video_path = tmp_path / "annotated.mp4"
    config = replace(
        app_config,
        pipeline=replace(
            app_config.pipeline,
            zones_path=str(zones),
            events_output=str(events_path),
            tracks_output=str(tracks_path),
            output_video=str(video_path),
            write_timeline=True,
            preview=False,
        ),
    )
    pipeline = VisionPipeline(config, FileVideoSource(str(clip), config), StoppingCarDetector())
    try:
        result = pipeline.run()
    finally:
        pipeline.close()

    assert result.frames_processed == 300
    assert result.events_emitted >= 1
    assert result.zone_count == 1
    assert result.intelligence_stats["frames_observed"] == 300
    assert events_path.is_file() and events_path.stat().st_size > 0
    rows = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    created = [row for row in rows if row["transition"] == "created"]
    assert created
    event = created[0]["event"]
    assert event["review_status"] == "PENDING_REVIEW"
    assert event["zone_id"] == "zone_demo"
    assert event["observed_stationary_duration_s"] >= 3.0
    assert event["calibration_mode"] == "uncalibrated"
    assert "not a legal finding" in event["explanation"]

    timeline = Path(result.timeline_output)
    assert timeline.is_file()
    timeline_rows = [json.loads(line) for line in timeline.read_text(encoding="utf-8").splitlines()]
    assert len(timeline_rows) == 300

    capture = cv2.VideoCapture(str(video_path))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 300
    capture.release()

    # Offline replay of the exported observations must reproduce the same events.
    zone_config = load_zones(zones)
    entry = zone_config.for_source(str(clip))
    engine = ViolationEngine(list(entry.zones), load_policy(POLICY_PATH))
    replayed = replay(
        engine,
        tracks_path,
        timeline_path=timeline,
        source_id=str(clip),
        resolution=(320, 240),
    )
    # Replay sees only exported observations, so onset may shift slightly; the
    # event identity is (source, session, track, zone, start) and start can differ
    # by a frame. Compare the semantic event instead of the exact hash.
    assert replayed, "replay must reproduce at least one potential event"
    assert any(
        event.track_id == event_payload["track_id"]
        and event.zone_id == event_payload["zone_id"]
        and abs(event.start_s - event_payload["start_s"]) <= 1.5
        for event in replayed
        for event_payload in [created[0]["event"]]
    )


def test_zones_without_matching_source_do_not_emit(
    app_config, synthetic_clip, tmp_path, monkeypatch
):
    monkeypatch.setattr("qorgau.vision.pipeline.load_policy", lambda path: load_policy(POLICY_PATH))
    clip = synthetic_clip(frames=60, size=(320, 240), fps=20.0)
    zones = write_zone_config(tmp_path / "zones.yaml", tmp_path / "other_clip.mp4")
    events_path = tmp_path / "events.jsonl"
    config = replace(
        app_config,
        pipeline=replace(
            app_config.pipeline,
            zones_path=str(zones),
            events_output=str(events_path),
            tracks_output=None,
            output_video=None,
            preview=False,
        ),
    )
    pipeline = VisionPipeline(config, FileVideoSource(str(clip), config), StoppingCarDetector())
    try:
        result = pipeline.run()
    finally:
        pipeline.close()
    assert result.events_emitted == 0
    assert not events_path.exists() or events_path.stat().st_size == 0


def test_pipeline_without_zones_keeps_p1_behaviour(app_config, synthetic_clip, tmp_path):
    clip = synthetic_clip(frames=40, size=(320, 240), fps=20.0)
    config = replace(
        app_config,
        pipeline=replace(
            app_config.pipeline,
            zones_path=None,
            events_output=None,
            tracks_output=None,
            output_video=None,
            preview=False,
        ),
    )
    pipeline = VisionPipeline(config, FileVideoSource(str(clip), config), StoppingCarDetector())
    try:
        result = pipeline.run()
    finally:
        pipeline.close()
    assert result.events_emitted == 0
    assert result.intelligence_stats == {}
    assert np.isfinite(result.metrics.processed_fps)
