"""Shared test helpers and fixtures.

Only this module and ``tests/unit/test_pipeline_synthetic.py`` are allowed to
create mock detectors; every mock is named/documented as such and never stands in
for a real-inference claim.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from qorgau.config import DEFAULT_CONFIG_PATH, AppConfig, load_config
from qorgau.contracts import Detection, FramePacket, TimestampOrigin

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
WEIGHTS = REPO_ROOT / "models" / "yolox_nano.onnx"
REAL_CLIP = REPO_ROOT / "data" / "raw" / "gothenburg.ogv"
FIXTURE_IMAGE = FIXTURES / "street_traffic_cc0.jpg"

requires_weights = pytest.mark.skipif(
    not WEIGHTS.is_file(),
    reason="YOLOX-Nano weights absent; run: python scripts/download_models.py --model yolox_nano",
)
requires_clip = pytest.mark.skipif(
    not REAL_CLIP.is_file(),
    reason="validation clip absent; see data/README.md for the CC BY 3.0 source",
)


def make_frame(
    image: np.ndarray,
    frame_id: int = 0,
    timestamp_s: float | None = None,
    source_id: str = "test-source",
    session_id: str = "",
) -> FramePacket:
    """Build a FramePacket with sane defaults for tests."""
    return FramePacket(
        frame_id=frame_id,
        source_id=source_id,
        timestamp_s=frame_id / 30.0 if timestamp_s is None else timestamp_s,
        monotonic_s=time.perf_counter(),
        image=image,
        frame_index=frame_id,
        timestamp_origin=TimestampOrigin.CONTAINER,
        session_id=session_id,
    )


def make_detection(
    bbox: tuple[float, float, float, float],
    confidence: float = 0.9,
    class_id: int = 2,
    class_name: str = "car",
    frame_id: int = 0,
    source_id: str = "test-source",
) -> Detection:
    from qorgau.contracts import BoundingBox

    return Detection(
        frame_id=frame_id,
        source_id=source_id,
        timestamp_s=frame_id / 30.0,
        bbox=BoundingBox(*bbox),
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
    )


@pytest.fixture
def app_config() -> AppConfig:
    return load_config(DEFAULT_CONFIG_PATH)


@pytest.fixture
def config(app_config: AppConfig) -> AppConfig:
    """Alias used by ingestion tests."""
    return app_config


@pytest.fixture
def frame_factory() -> Callable[..., FramePacket]:
    return make_frame


@pytest.fixture
def synthetic_clip(tmp_path: Path) -> Callable[..., Path]:
    """Factory writing a mechanics-only synthetic video (no real-world meaning)."""

    def _create(
        name: str = "synthetic.mp4",
        frames: int = 20,
        size: tuple[int, int] = (320, 240),
        fps: float = 30.0,
        moving_rect: bool = True,
    ) -> Path:
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():  # pragma: no cover - codec availability
            pytest.skip("MP4 writer unavailable in this OpenCV build")
        width, height = size
        for index in range(frames):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            if moving_rect:
                x = 10 + index * 8
                cv2.rectangle(frame, (x, 100), (x + 60, 160), (0, 200, 255), -1)
            cv2.putText(
                frame, f"{index}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )
            writer.write(frame)
        writer.release()
        return path

    return _create
