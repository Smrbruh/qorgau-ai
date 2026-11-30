"""Vision core: ingestion, detection, tracking, metrics and visualization."""

from __future__ import annotations

from .detector import DetectorError, YOLOXOnnxDetector, create_detector
from .pipeline import PipelineError, RunResult, VisionPipeline, write_metrics_json
from .sources import (
    CameraSource,
    FileVideoSource,
    NetworkSourceNotAuthorizedError,
    NetworkVideoSource,
    SourceNotFoundError,
    VideoSourceError,
    open_source,
)
from .tracker import ByteTracker

__all__ = [
    "ByteTracker",
    "CameraSource",
    "DetectorError",
    "FileVideoSource",
    "NetworkSourceNotAuthorizedError",
    "NetworkVideoSource",
    "PipelineError",
    "RunResult",
    "SourceNotFoundError",
    "VideoSourceError",
    "VisionPipeline",
    "YOLOXOnnxDetector",
    "create_detector",
    "open_source",
    "write_metrics_json",
]
