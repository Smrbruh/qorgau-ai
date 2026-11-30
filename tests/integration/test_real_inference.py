"""Real-inference tests: actual YOLOX-Nano ONNX weights, real vehicle imagery.

These tests are marked ``real_model`` and skipped when the git-ignored weights are
absent, because the runtime never downloads them. CI reports them as skipped; a
green CI run is *not* evidence of working inference. Run locally after
``python scripts/download_models.py --model yolox_nano``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from qorgau.config import AppConfig
from qorgau.contracts import COCO_VEHICLE_CLASSES, FramePacket, TimestampOrigin
from qorgau.vision.detector import create_detector
from qorgau.vision.pipeline import VisionPipeline
from qorgau.vision.sources import FileVideoSource

from ..conftest import FIXTURE_IMAGE, REAL_CLIP, requires_clip, requires_weights

pytestmark = [pytest.mark.real_model]


def load_fixture_frame() -> FramePacket:
    image = cv2.imread(str(FIXTURE_IMAGE))
    assert image is not None, f"fixture image missing or unreadable: {FIXTURE_IMAGE}"
    return FramePacket(
        frame_id=0,
        source_id="fixture:street_traffic_cc0",
        timestamp_s=0.0,
        monotonic_s=0.0,
        image=image,
        frame_index=0,
        timestamp_origin=TimestampOrigin.CONTAINER,
    )


@requires_weights
def test_detector_graph_contract_matches_the_manifest(app_config: AppConfig):
    detector = create_detector(app_config.model)
    diagnostics = detector.diagnostics
    assert diagnostics.input_shape == (1, 3, 416, 416)
    assert diagnostics.output_shape == (1, 3549, 85)
    assert diagnostics.strides == (8, 16, 32)
    assert diagnostics.providers == ("CPUExecutionProvider",)


@requires_weights
def test_real_detection_finds_vehicles_in_a_cc0_photograph(app_config: AppConfig):
    detector = create_detector(app_config.model)
    detector.warmup()
    frame = load_fixture_frame()
    detections = detector.detect(frame)

    assert len(detections) >= 3, (
        f"expected several vehicles in the fixture, got {len(detections)}: "
        f"{[(d.class_name, round(d.confidence, 2)) for d in detections]}"
    )
    for detection in detections:
        assert detection.class_id in COCO_VEHICLE_CLASSES
        assert 0.0 <= detection.confidence <= 1.0
        assert detection.class_name in {"car", "truck", "bus", "motorcycle"}
        x1, y1, x2, y2 = detection.bbox.as_tuple()
        assert 0 <= x1 < x2 <= frame.width
        assert 0 <= y1 < y2 <= frame.height
    assert max(d.confidence for d in detections) >= 0.5
    # The white truck on the left of the fixture is unambiguously detectable.
    assert any(d.class_name == "truck" for d in detections)


@requires_weights
def test_inference_does_not_touch_the_network(app_config: AppConfig, monkeypatch):
    """Model load + inference must work with all outbound HTTP blocked."""

    def forbidden(*args, **kwargs):
        raise AssertionError("network access attempted during local inference")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    detector = create_detector(app_config.model)
    frame = load_fixture_frame()
    assert detector.detect(frame)


@requires_weights
def test_low_confidence_threshold_widens_detector_output(app_config: AppConfig):
    """The P1.1 fix: weak boxes must reach ByteTrack's second association stage."""
    frame = load_fixture_frame()
    narrow = create_detector(replace(app_config.model, low_confidence_threshold=0.35))
    wide = create_detector(
        replace(app_config.model, low_confidence_threshold=0.05, confidence_threshold=0.35)
    )
    narrow_detections = narrow.detect(frame)
    wide_detections = wide.detect(frame)
    assert all(d.confidence >= 0.35 for d in narrow_detections)
    assert len(wide_detections) >= len(narrow_detections)
    assert any(d.confidence < 0.35 for d in wide_detections)
    assert all(d.confidence >= 0.05 for d in wide_detections)


@requires_weights
@requires_clip
@pytest.mark.slow
def test_real_video_end_to_end(app_config: AppConfig, tmp_path: Path):
    config = replace(
        app_config,
        pipeline=replace(
            app_config.pipeline,
            preview=False,
            output_video=str(tmp_path / "real_annotated.mp4"),
            tracks_output=str(tmp_path / "real_tracks.jsonl"),
            sample_interval=1,
        ),
    )
    pipeline = VisionPipeline(
        config, FileVideoSource(str(REAL_CLIP), config), create_detector(config.model)
    )
    try:
        result = pipeline.run(max_frames=60)
    finally:
        pipeline.close()

    assert result.frames_processed == 60
    assert result.observations_written > 0
    rows = [
        json.loads(line)
        for line in Path(result.tracks_output).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows
    assert all(row["class_name"] in COCO_VEHICLE_CLASSES.values() for row in rows)
    assert all(0.0 <= row["confidence"] <= 1.0 for row in rows)
    frames = [row["frame_id"] for row in rows]
    assert frames == sorted(frames)

    capture = cv2.VideoCapture(str(result.output_video))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 60
    ok, frame = capture.read()
    capture.release()
    assert ok and frame is not None and frame.shape[:2] == (480, 640)
    assert float(np.asarray(frame).mean()) > 0
