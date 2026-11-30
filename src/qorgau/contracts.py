"""Typed contracts shared by every stage of the QORGAU AI vision core.

Coordinate convention
---------------------
All bounding boxes use absolute, continuous image coordinates in the *original*
frame: ``(x1, y1, x2, y2)`` where ``x1 <= x2`` and ``y1 <= y2``. The origin is
the top-left corner of the frame, ``x`` grows right, ``y`` grows down, and the
valid continuous range is ``[0, width] x [0, height]`` (half-open: a box that
covers the whole frame is ``(0, 0, width, height)``). Boxes are stored as
floats; no model-stride or letterbox coordinates ever leave the detector.

Timestamp semantics
-------------------
``FramePacket.timestamp_s`` is the position on the *video timeline* in seconds:

* ``TimestampOrigin.CONTAINER`` - taken from the container/stream timestamp
  (``CAP_PROP_POS_MSEC``); authoritative for files and for live streams that
  provide one.
* ``TimestampOrigin.FRAME_INDEX_FALLBACK`` - derived as
  ``frame_index / fps`` because the container timestamp was missing or not
  monotonic. Documented fallback; drifts on variable-frame-rate input.
* ``TimestampOrigin.LIVE_ELAPSED`` - monotonic elapsed time measured from the
  first delivered live frame, used when a live source exposes no usable
  timestamp.

``FramePacket.monotonic_s`` is a ``time.perf_counter()`` value used only for
latency measurement; it is never persisted as an event time.

Track identifiers are scoped to one video source session. A track id is a
temporary association handle, *not* a persistent real-world vehicle identity,
and ids are reused after a source session ends or the tracker is reset.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "COCO_VEHICLE_CLASSES",
    "BoundingBox",
    "Detection",
    "FramePacket",
    "FrameQuality",
    "QualityFlag",
    "SourceMetadata",
    "SourceKind",
    "TimestampOrigin",
    "Track",
    "TrackState",
    "VideoSource",
    "Detector",
    "Tracker",
    "PipelineMetrics",
    "LatencyStats",
    "iou_matrix",
]

#: COCO class ids that the project treats as "vehicles of interest".
#: 2 = car, 3 = motorcycle, 5 = bus, 7 = truck.
COCO_VEHICLE_CLASSES: Mapping[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

COCO_CLASS_NAMES: Mapping[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
}


class SourceKind(str, Enum):
    """Kind of video source, used to decide buffering and reconnect policy."""

    FILE = "file"
    CAMERA = "camera"
    NETWORK = "network"


class TimestampOrigin(str, Enum):
    """Where a frame timestamp came from (see module docstring)."""

    CONTAINER = "container"
    FRAME_INDEX_FALLBACK = "frame_index_fallback"
    LIVE_ELAPSED = "live_elapsed"


class TrackState(str, Enum):
    """Lifecycle state of a track.

    ``TENTATIVE`` tracks were created by a detection but have not yet been
    confirmed by ``min_hits`` observations. ``CONFIRMED`` tracks are emitted as
    observations. ``LOST`` tracks are kept alive for a bounded number of frames
    so that short detection gaps do not fragment identities. ``REMOVED`` tracks
    are terminal and are never emitted again.
    """

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    REMOVED = "removed"


class QualityFlag(str, Enum):
    """Coarse frame-quality indicator produced by the P1.1 quality assessor.

    These are *heuristic categories*, not calibrated probabilities. A ``NORMAL``
    flag means "no obvious degradation was measured", never "the scene is clear".
    """

    NORMAL = "normal"
    LOW_LIGHT = "low_light"
    GLARE = "glare"
    LOW_CONTRAST = "low_contrast"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class FrameQuality:
    """Measured illumination/exposure statistics for one frame.

    All values are computed from the original (never enhanced) frame. ``contrast``
    is the 95th minus 5th luminance percentile, in 0..255 units. Ratios are in
    ``[0, 1]``. ``enhanced`` records whether a bounded enhancement was applied
    *before detection* (the original frame is always kept for evidence).
    """

    flag: QualityFlag
    mean_luma: float
    median_luma: float
    dark_ratio: float
    saturated_ratio: float
    contrast: float
    enhanced: bool = False
    enhancement_method: str = ""

    def __post_init__(self) -> None:
        for name in ("mean_luma", "median_luma", "contrast"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"FrameQuality.{name} must be finite")
        for name in ("dark_ratio", "saturated_ratio"):
            value = float(getattr(self, name))
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"FrameQuality.{name} must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "flag": self.flag.value,
            "mean_luma": round(self.mean_luma, 2),
            "median_luma": round(self.median_luma, 2),
            "dark_ratio": round(self.dark_ratio, 4),
            "saturated_ratio": round(self.saturated_ratio, 4),
            "contrast": round(self.contrast, 2),
            "enhanced": self.enhanced,
            "enhancement_method": self.enhancement_method,
        }


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned box in original-frame pixel coordinates (top-left origin)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name, value in (("x1", self.x1), ("y1", self.y1), ("x2", self.x2), ("y2", self.y2)):
            if not math.isfinite(float(value)):
                raise ValueError(f"BoundingBox.{name} must be finite, got {value!r}")

    # -- constructors -----------------------------------------------------
    @classmethod
    def from_xyxy(cls, x1: float, y1: float, x2: float, y2: float) -> BoundingBox:
        """Build from two corners, normalising swapped corners."""
        x1, x2 = (x1, x2) if x1 <= x2 else (x2, x1)
        y1, y2 = (y1, y2) if y1 <= y2 else (y2, y1)
        return cls(float(x1), float(y1), float(x2), float(y2))

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float) -> BoundingBox:
        """Build from top-left corner plus size."""
        return cls(float(x), float(y), float(x) + float(w), float(y) + float(h))

    @classmethod
    def from_center(cls, cx: float, cy: float, w: float, h: float) -> BoundingBox:
        """Build from centre plus size."""
        return cls(
            float(cx) - float(w) / 2.0,
            float(cy) - float(h) / 2.0,
            float(cx) + float(w) / 2.0,
            float(cy) + float(h) / 2.0,
        )

    # -- properties -------------------------------------------------------
    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def as_xywh(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.width, self.height)

    # -- transforms -------------------------------------------------------
    def clip(self, width: int, height: int) -> BoundingBox:
        """Clip to the valid continuous image range ``[0, width] x [0, height]``."""
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid frame size {width}x{height}")
        return BoundingBox(
            min(max(self.x1, 0.0), float(width)),
            min(max(self.y1, 0.0), float(height)),
            min(max(self.x2, 0.0), float(width)),
            min(max(self.y2, 0.0), float(height)),
        )

    def scale(self, sx: float, sy: float) -> BoundingBox:
        return BoundingBox(self.x1 * sx, self.y1 * sy, self.x2 * sx, self.y2 * sy)

    def is_valid(self, min_size: float = 1.0) -> bool:
        """True when the box has finite, positive extent of at least ``min_size``."""
        if not all(math.isfinite(v) for v in self.as_tuple()):
            return False
        return self.width >= min_size and self.height >= min_size

    def iou(self, other: BoundingBox) -> float:
        iw = max(0.0, min(self.x2, other.x2) - max(self.x1, other.x1))
        ih = max(0.0, min(self.y2, other.y2) - max(self.y1, other.y1))
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0


def iou_matrix(boxes_a: Sequence[BoundingBox], boxes_b: Sequence[BoundingBox]) -> np.ndarray:
    """Vectorised IoU between two box lists; returns ``(len(a), len(b))`` float64."""
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray([b.as_tuple() for b in boxes_a], dtype=np.float64)
    b = np.asarray([b.as_tuple() for b in boxes_b], dtype=np.float64)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0.0, None) * np.clip(yy2 - yy1, 0.0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0.0, inter / union, 0.0)
    return iou


@dataclass(frozen=True, slots=True)
class Detection:
    """One detector output for one frame, in original-frame coordinates."""

    frame_id: int
    source_id: str
    timestamp_s: float
    bbox: BoundingBox
    class_id: int
    class_name: str
    confidence: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence!r}")
        if self.frame_id < 0:
            raise ValueError("frame_id must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "source_id": self.source_id,
            "video_time_s": round(self.timestamp_s, 6),
            "bbox": [round(v, 3) for v in self.bbox.as_tuple()],
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
        }


@dataclass(frozen=True, slots=True)
class Track:
    """A tracker observation for one frame.

    ``track_id`` is unique only within ``(source_id, session_id)``. A source that
    reconnects starts a new session, so ids can never collide across sessions.
    ``first_seen_s`` / ``last_seen_s`` are video-timeline timestamps, so they
    remain meaningful for variable-FPS sources and are the only values P2 may
    use to reason about stationarity.
    """

    track_id: int
    source_id: str
    frame_id: int
    timestamp_s: float
    bbox: BoundingBox
    class_id: int
    class_name: str
    confidence: float
    first_seen_s: float
    last_seen_s: float
    state: TrackState
    hits: int
    age: int
    session_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "source_id": self.source_id,
            "session_id": self.session_id,
            "video_time_s": round(self.timestamp_s, 6),
            "track_id": self.track_id,
            "bbox": [round(v, 3) for v in self.bbox.as_tuple()],
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "first_seen_s": round(self.first_seen_s, 6),
            "last_seen_s": round(self.last_seen_s, 6),
            "state": self.state.value,
            "hits": self.hits,
            "age": self.age,
        }


@dataclass(slots=True)
class FramePacket:
    """One decoded frame plus the metadata the pipeline needs downstream."""

    frame_id: int
    source_id: str
    timestamp_s: float
    monotonic_s: float
    image: np.ndarray
    frame_index: int
    timestamp_origin: TimestampOrigin
    decode_latency_ms: float = 0.0
    session_id: str = ""
    quality: FrameQuality | None = None

    def __post_init__(self) -> None:
        if self.image is None or self.image.ndim not in (2, 3):
            raise ValueError("FramePacket.image must be a decoded numpy image")
        if self.image.ndim == 3 and self.image.shape[2] != 3:
            raise ValueError(f"expected 3-channel BGR frame, got shape {self.image.shape}")
        if self.frame_id < 0 or self.frame_index < 0:
            raise ValueError("frame_id and frame_index must be non-negative")

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def source_timestamp_s(self) -> float:
        return self.timestamp_s


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    """Static description of a video source, available after ``open()``."""

    source_id: str
    kind: SourceKind
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float | None
    is_live: bool
    timestamp_origin: TimestampOrigin

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "kind": self.kind.value,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frame_count": self.frame_count,
            "duration_s": None if self.duration_s is None else round(self.duration_s, 3),
            "is_live": self.is_live,
            "timestamp_origin": self.timestamp_origin.value,
        }


@runtime_checkable
class VideoSource(Protocol):
    """Unified video ingestion interface (files, cameras, authorized streams)."""

    @property
    def metadata(self) -> SourceMetadata: ...

    def open(self) -> VideoSource: ...

    def read(self) -> FramePacket | None:
        """Return the next frame, or ``None`` at a clean end of stream."""

    def skip(self, count: int) -> int:
        """Advance without decoding where possible; return frames actually skipped."""

    def close(self) -> None: ...

    def __enter__(self) -> VideoSource: ...

    def __exit__(self, *exc_info: object) -> None: ...


@runtime_checkable
class Detector(Protocol):
    """Object detector: one frame in, original-coordinate detections out."""

    name: str

    @property
    def input_size(self) -> tuple[int, int]: ...

    def detect(self, frame: FramePacket) -> list[Detection]: ...


@runtime_checkable
class Tracker(Protocol):
    """Multi-object tracker operating on a single source session."""

    def update(self, detections: Sequence[Detection], frame: FramePacket) -> list[Track]: ...

    def reset(self) -> None: ...


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Summary of a latency distribution in milliseconds."""

    count: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float | None
    min_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean_ms": round(self.mean_ms, 3),
            "median_ms": round(self.median_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "p99_ms": None if self.p99_ms is None else round(self.p99_ms, 3),
            "min_ms": round(self.min_ms, 3),
            "max_ms": round(self.max_ms, 3),
        }


@dataclass(frozen=True, slots=True)
class PipelineMetrics:
    """Immutable metrics snapshot for one processing run.

    Throughput (``processed_fps``) is frames per wall-clock second of the
    measured interval, excluding model load and warm-up. Latency percentiles are
    per-stage and end-to-end; see ``reports/p1-report.md`` for how they were
    measured on the reference machine.
    """

    frames_read: int
    frames_processed: int
    frames_skipped: int
    frames_dropped: int
    frames_failed: int
    input_fps: float | None
    processed_fps: float | None
    measured_seconds: float
    active_tracks: int
    total_tracks_created: int
    ram_rss_mb: float | None
    cpu_percent: float | None
    latencies: Mapping[str, LatencyStats]

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames_read": self.frames_read,
            "frames_processed": self.frames_processed,
            "frames_skipped": self.frames_skipped,
            "frames_dropped": self.frames_dropped,
            "frames_failed": self.frames_failed,
            "input_fps": None if self.input_fps is None else round(self.input_fps, 3),
            "processed_fps": None if self.processed_fps is None else round(self.processed_fps, 3),
            "measured_seconds": round(self.measured_seconds, 3),
            "active_tracks": self.active_tracks,
            "total_tracks_created": self.total_tracks_created,
            "ram_rss_mb": None if self.ram_rss_mb is None else round(self.ram_rss_mb, 1),
            "cpu_percent": None if self.cpu_percent is None else round(self.cpu_percent, 1),
            "latencies": {k: v.to_dict() for k, v in self.latencies.items()},
        }
