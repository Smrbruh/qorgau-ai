"""Robust motion estimation over a bounded observation window.

For consecutive valid observations ``i-1`` and ``i``::

    dt = t_i - t_(i-1)
    dp = ||p_i - p_(i-1)||
    v  = dp / dt

Non-positive or non-finite ``dt`` is rejected. Estimates are deliberately robust:

* **median speed** instead of mean speed (a single jittery box cannot dominate);
* **displacement from the median position** instead of displacement from the first
  sample (removes drift and anchor bias);
* **MAD of speeds** as an uncertainty indicator.

Positions are in metres when the zone has a valid calibration, otherwise in
image pixels. The unit is carried explicitly so a consumer can never mistake a
pixel/second figure for metres/second.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from enum import Enum

__all__ = ["MotionState", "MotionSample", "MotionFeatures", "ObservationWindow"]


class MotionState(str, Enum):
    """Motion classification of a track inside a candidate episode."""

    UNKNOWN = "UNKNOWN"
    MOVING = "MOVING"
    STATIONARY_CANDIDATE = "STATIONARY_CANDIDATE"
    STATIONARY = "STATIONARY"


@dataclass(frozen=True, slots=True)
class MotionSample:
    timestamp_s: float
    x: float
    y: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.timestamp_s, self.x, self.y)):
            raise ValueError("motion sample values must be finite")


@dataclass(frozen=True, slots=True)
class MotionFeatures:
    """Summary statistics of the current observation window."""

    unit: str
    sample_count: int
    span_s: float
    median_speed: float | None
    mean_speed: float | None
    max_speed: float | None
    displacement_from_median: float
    displacement_first_last: float
    path_length: float
    straightness: float
    half_drift_speed: float | None
    recent_speed: float | None
    speed_mad: float
    coverage: float
    last_timestamp_s: float | None

    @property
    def is_empty(self) -> bool:
        return self.sample_count == 0

    @property
    def net_speed(self) -> float | None:
        """Average velocity magnitude over the window (jitter-robust)."""
        if self.span_s <= 0:
            return None
        return self.displacement_first_last / self.span_s

    def to_dict(self) -> dict[str, object]:
        return {
            "unit": self.unit,
            "samples": self.sample_count,
            "span_s": round(self.span_s, 3),
            "median_speed": None if self.median_speed is None else round(self.median_speed, 4),
            "mean_speed": None if self.mean_speed is None else round(self.mean_speed, 4),
            "max_speed": None if self.max_speed is None else round(self.max_speed, 4),
            "displacement_from_median": round(self.displacement_from_median, 4),
            "displacement_first_last": round(self.displacement_first_last, 4),
            "path_length": round(self.path_length, 4),
            "straightness": round(self.straightness, 3),
            "half_drift_speed": None
            if self.half_drift_speed is None
            else round(self.half_drift_speed, 4),
            "recent_speed": None if self.recent_speed is None else round(self.recent_speed, 4),
            "speed_mad": round(self.speed_mad, 4),
            "coverage": round(self.coverage, 3),
        }


class ObservationWindow:
    """Bounded per-track window of positions with robust feature extraction."""

    def __init__(
        self, max_span_s: float, max_samples: int, unit: str = "px", recent_window_s: float = 0.3
    ) -> None:
        if max_span_s <= 0:
            raise ValueError("max_span_s must be > 0")
        if max_samples < 2:
            raise ValueError("max_samples must be >= 2")
        self._max_span_s = float(max_span_s)
        self._max_samples = int(max_samples)
        self.unit = unit
        self.recent_window_s = max(0.05, float(recent_window_s))
        self._samples: list[MotionSample] = []
        self.rejected_samples = 0

    @property
    def samples(self) -> tuple[MotionSample, ...]:
        return tuple(self._samples)

    def clear(self) -> None:
        self._samples.clear()

    def add(self, timestamp_s: float, x: float, y: float) -> bool:
        """Append an observation; returns False when it was rejected."""
        if self._samples:
            last = self._samples[-1]
            dt = timestamp_s - last.timestamp_s
            if not math.isfinite(dt) or dt <= 0.0:
                self.rejected_samples += 1
                return False
        self._samples.append(MotionSample(timestamp_s, x, y))
        self._prune()
        return True

    def _prune(self) -> None:
        if not self._samples:
            return
        newest = self._samples[-1].timestamp_s
        cutoff = newest - self._max_span_s
        self._samples = [s for s in self._samples if s.timestamp_s >= cutoff]
        if len(self._samples) > self._max_samples:
            self._samples = self._samples[-self._max_samples :]

    def features(self) -> MotionFeatures:
        if not self._samples:
            return MotionFeatures(
                unit=self.unit,
                sample_count=0,
                span_s=0.0,
                median_speed=None,
                mean_speed=None,
                max_speed=None,
                displacement_from_median=0.0,
                displacement_first_last=0.0,
                path_length=0.0,
                straightness=0.0,
                half_drift_speed=None,
                recent_speed=None,
                speed_mad=0.0,
                coverage=0.0,
                last_timestamp_s=None,
            )
        speeds: list[float] = []
        path_length = 0.0
        for previous, current in zip(self._samples, self._samples[1:], strict=False):
            dt = current.timestamp_s - previous.timestamp_s
            if dt <= 0:
                continue
            distance = math.hypot(current.x - previous.x, current.y - previous.y)
            path_length += distance
            speeds.append(distance / dt)
        median_x = statistics.median(s.x for s in self._samples)
        median_y = statistics.median(s.y for s in self._samples)
        displacement = max(math.hypot(s.x - median_x, s.y - median_y) for s in self._samples)
        first, last = self._samples[0], self._samples[-1]
        first_last = math.hypot(last.x - first.x, last.y - first.y)
        span = self._samples[-1].timestamp_s - self._samples[0].timestamp_s
        median_speed = statistics.median(speeds) if speeds else None
        mean_speed = statistics.fmean(speeds) if speeds else None
        speed_mad = (
            statistics.median(abs(value - median_speed) for value in speeds)
            if speeds and median_speed is not None
            else 0.0
        )
        coverage = min(1.0, span / self._max_span_s) if self._max_span_s > 0 else 0.0
        # Half-window median drift: the median position of the first half versus the
        # second half. Box jitter cancels in the medians; sustained motion does not.
        midpoint = (self._samples[0].timestamp_s + self._samples[-1].timestamp_s) / 2.0
        first_half = [sample for sample in self._samples if sample.timestamp_s <= midpoint]
        second_half = [sample for sample in self._samples if sample.timestamp_s > midpoint]
        half_drift_speed = None
        if len(first_half) >= 2 and len(second_half) >= 2:
            first_x = statistics.median(sample.x for sample in first_half)
            first_y = statistics.median(sample.y for sample in first_half)
            second_x = statistics.median(sample.x for sample in second_half)
            second_y = statistics.median(sample.y for sample in second_half)
            first_t = statistics.median(sample.timestamp_s for sample in first_half)
            second_t = statistics.median(sample.timestamp_s for sample in second_half)
            dt = second_t - first_t
            if dt > 1e-9:
                half_drift_speed = math.hypot(second_x - first_x, second_y - first_y) / dt

        recent = [
            s
            for s in self._samples
            if s.timestamp_s >= self._samples[-1].timestamp_s - self.recent_window_s
        ]
        recent_speed = None
        if len(recent) >= 2 and recent[-1].timestamp_s > recent[0].timestamp_s:
            recent_speed = math.hypot(recent[-1].x - recent[0].x, recent[-1].y - recent[0].y) / (
                recent[-1].timestamp_s - recent[0].timestamp_s
            )
        return MotionFeatures(
            unit=self.unit,
            sample_count=len(self._samples),
            span_s=max(0.0, span),
            median_speed=median_speed,
            mean_speed=mean_speed,
            max_speed=max(speeds) if speeds else None,
            displacement_from_median=displacement,
            displacement_first_last=first_last,
            path_length=path_length,
            straightness=(first_last / path_length) if path_length > 1e-9 else 0.0,
            half_drift_speed=half_drift_speed,
            recent_speed=recent_speed,
            speed_mad=speed_mad,
            coverage=coverage,
            last_timestamp_s=self._samples[-1].timestamp_s,
        )
