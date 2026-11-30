"""End-to-end pipeline mechanics on a synthetic clip with a TEST-ONLY mock detector.

The mock below exists only to exercise frame flow, tracking integration, writers,
metrics and cleanup deterministically. It produces no evidence about real-world
detection quality and is never used by the CLI or by any benchmark.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import pytest

from qorgau.config import AppConfig
from qorgau.contracts import BoundingBox, Detection, FramePacket
from qorgau.vision.pipeline import PipelineError, VisionPipeline
from qorgau.vision.sources import FileVideoSource


class MockDetector:
    """TEST-ONLY mock detector: returns scripted boxes, runs no neural network."""

    name = "mock-detector-test-only"
    input_size = (416, 416)

    def __init__(self, empty: bool = False) -> None:
        self.empty = empty
        self.last_timings = {
            "preprocess_ms": 0.4,
            "inference_ms": 1.1,
            "postprocess_ms": 0.3,
        }
        self.calls = 0

    def warmup(self) -> None:
        return None

    def detect(self, frame: FramePacket) -> list[Detection]:
        self.calls += 1
        if self.empty:
            return []
        x = 10.0 + frame.frame_index * 4.0
        return [
            Detection(
                frame_id=frame.frame_id,
                source_id=frame.source_id,
                timestamp_s=frame.timestamp_s,
                bbox=BoundingBox(x, 60.0, x + 40.0, 120.0),
                class_id=2,
                class_name="car",
                confidence=0.88,
            )
        ]


def pipeline_config(app_config: AppConfig, tmp_path: Path, **pipeline_overrides) -> AppConfig:
    defaults = {
        "output_video": str(tmp_path / "annotated.mp4"),
        "tracks_output": str(tmp_path / "tracks.jsonl"),
        "metrics_output": None,
        "preview": False,
        "sample_interval": 1,
    }
    defaults.update(pipeline_overrides)
    return replace(app_config, pipeline=replace(app_config.pipeline, **defaults))


def run_pipeline(config: AppConfig, clip: Path, detector: MockDetector):
    pipeline = VisionPipeline(config, FileVideoSource(str(clip), config), detector)
    try:
        return pipeline.run(), pipeline
    finally:
        pipeline.close()


def test_end_to_end_synthetic_run_produces_valid_artifacts(app_config, synthetic_clip, tmp_path):
    clip = synthetic_clip(frames=20, size=(320, 240))
    config = pipeline_config(app_config, tmp_path)
    result, pipeline = run_pipeline(config, clip, MockDetector())

    assert result.stop_reason == "end_of_stream"
    assert result.frames_processed == 20
    assert result.metrics.frames_read == 20
    assert result.metrics.frames_failed == 0
    assert result.metrics.processed_fps is not None and result.metrics.processed_fps > 0

    assert result.output_video is not None and result.output_video.is_file()
    capture = cv2.VideoCapture(str(result.output_video))
    assert capture.isOpened()
    written = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    assert written == 20
    assert (width, height) == (320, 240)

    assert result.tracks_output is not None and result.tracks_output.is_file()
    rows = [
        json.loads(line)
        for line in result.tracks_output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == result.observations_written
    assert result.observations_written > 0
    assert len({row["track_id"] for row in rows}) == 1
    for row in rows:
        assert set(row) >= {
            "frame_id",
            "source_id",
            "video_time_s",
            "track_id",
            "bbox",
            "class_name",
            "confidence",
            "first_seen_s",
            "last_seen_s",
            "state",
        }
        x1, y1, x2, y2 = row["bbox"]
        assert 0 <= x1 <= x2 <= 320 and 0 <= y1 <= y2 <= 240
        assert row["state"] == "confirmed"


def test_metrics_are_collected_for_every_stage(app_config, synthetic_clip, tmp_path):
    clip = synthetic_clip(frames=12)
    config = pipeline_config(app_config, tmp_path, output_video=None, tracks_output=None)
    result, _ = run_pipeline(config, clip, MockDetector())

    latencies = result.metrics.latencies
    for stage in (
        "decode_ms",
        "preprocess_ms",
        "inference_ms",
        "postprocess_ms",
        "tracking_ms",
        "frame_total_ms",
    ):
        assert latencies[stage].count == 12
        assert latencies[stage].mean_ms >= 0.0
    assert result.metrics.ram_rss_mb is None or result.metrics.ram_rss_mb > 1.0


def test_empty_detections_do_not_create_tracks_or_break_writers(
    app_config, synthetic_clip, tmp_path
):
    clip = synthetic_clip(frames=8)
    config = pipeline_config(app_config, tmp_path)
    result, _ = run_pipeline(config, clip, MockDetector(empty=True))

    assert result.frames_processed == 8
    assert result.observations_written == 0
    assert result.tracks_output is not None
    assert result.tracks_output.read_text(encoding="utf-8") == ""


def test_sampling_processes_every_nth_frame(app_config, synthetic_clip, tmp_path):
    clip = synthetic_clip(frames=20)
    config = pipeline_config(app_config, tmp_path, sample_interval=2)
    result, _ = run_pipeline(config, clip, MockDetector())

    assert result.frames_processed == 10
    assert result.metrics.frames_skipped == 10
    capture = cv2.VideoCapture(str(result.output_video))
    written = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    assert written == 10


def test_preview_gate_keeps_processing_every_frame_and_publishes_the_last(
    app_config, synthetic_clip, tmp_path
):
    clip = synthetic_clip(frames=6)
    config = pipeline_config(app_config, tmp_path, output_video=None)
    detector = MockDetector()
    pipeline = VisionPipeline(config, FileVideoSource(str(clip), config), detector)
    published = []
    pipeline.frame_sink_ready = lambda: detector.calls == 1
    pipeline.frame_sink = lambda image, frame, tracks: published.append(frame.frame_index)
    try:
        result = pipeline.run()
    finally:
        pipeline.close()
    assert detector.calls == result.frames_processed == 6
    assert published == [0, 5]
    assert result.metrics.latencies["preview_ms"].count == 2


def test_output_directories_are_created(app_config, synthetic_clip, tmp_path):
    clip = synthetic_clip(frames=5)
    nested = tmp_path / "deep" / "nested"
    config = pipeline_config(
        app_config,
        tmp_path,
        output_video=str(nested / "video.mp4"),
        tracks_output=str(nested / "tracks.jsonl"),
    )
    result, _ = run_pipeline(config, clip, MockDetector())
    assert Path(result.output_video).is_file()
    assert Path(result.tracks_output).is_file()


def test_source_and_writers_are_released_after_run(app_config, synthetic_clip, tmp_path):
    clip = synthetic_clip(frames=6)
    config = pipeline_config(app_config, tmp_path)
    detector = MockDetector()
    pipeline = VisionPipeline(config, FileVideoSource(str(clip), config), detector)
    source = pipeline._source
    result = pipeline.run()
    pipeline.close()

    assert result.frames_processed == 6
    assert source.is_open is False
    # The writer handle must be closed: re-reading the file works and the
    # JSONL file ends with a newline rather than buffered garbage.
    text = Path(result.tracks_output).read_text(encoding="utf-8")
    assert text.endswith("\n")


def test_pipeline_run_twice_is_rejected(app_config, synthetic_clip, tmp_path):
    clip = synthetic_clip(frames=3)
    config = pipeline_config(app_config, tmp_path, output_video=None, tracks_output=None)
    pipeline = VisionPipeline(config, FileVideoSource(str(clip), config), MockDetector())
    pipeline.run()
    pipeline.close()
    with pytest.raises(PipelineError, match="already closed"):
        pipeline.run()


def test_tracker_state_is_reset_between_runs(app_config, synthetic_clip, tmp_path):
    clip = synthetic_clip(frames=6)
    config = pipeline_config(app_config, tmp_path, output_video=None, tracks_output=None)
    first, _ = run_pipeline(config, clip, MockDetector())
    second = VisionPipeline(config, FileVideoSource(str(clip), config), MockDetector())
    result = second.run()
    second.close()
    assert first.metrics.total_tracks_created == 1
    assert result.metrics.total_tracks_created == 1
