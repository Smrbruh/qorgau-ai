"""ByteTrack multi-object tracker (two-stage IoU association + Kalman filter).

The implementation follows the ByteTrack paper and reference design
(Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection
Box", ECCV 2022):

1. A constant-velocity Kalman filter with state ``(cx, cy, aspect, height)``
   smooths each track.
2. Detections are split into a high-score set and a low-score set.
3. High-score detections are matched to *all* live tracks (tracked + lost) by
   score-fused IoU distance, solved optimally per frame.
4. Low-score detections then get a second chance to keep remaining **confirmed**
   tracks alive, which is the mechanism ByteTrack contributes over SORT.
5. Leftover high-score detections above ``new_track_thresh`` spawn new tracks;
   unmatched tentative tracks are dropped immediately.

Deliberate, documented differences from the reference implementation:

* A track is confirmed (and therefore emitted as an observation) only after
  ``min_hits`` successful updates, so single-frame false positives never appear
  in the JSONL output. The reference code activates new tracks immediately.
* Lost duration is counted in *processed* frames (``max_lost_frames``). With
  ``pipeline.sample_interval = N`` that corresponds to ``N * max_lost_frames``
  video frames; this is documented in ``docs/architecture.md``.
* Association thresholds are configurable; the reference fixed values 0.5
  (low-score pass) and 0.7 (tentative pass) are kept as constants because they
  are part of the published behaviour.

Tracking is per video source. Track ids are session-scoped handles, not
persistent vehicle identities, and are reset when a source session changes.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..config import TrackerConfig
from ..contracts import BoundingBox, Detection, FramePacket, Track, TrackState, iou_matrix
from .assignment import INFEASIBLE_COST, linear_sum_assignment

__all__ = ["KalmanFilterXYAH", "STrack", "ByteTracker"]

LOGGER = logging.getLogger(__name__)

#: Reference ByteTrack thresholds for the low-score and tentative passes.
SECOND_STAGE_MAX_DISTANCE = 0.5
TENTATIVE_MAX_DISTANCE = 0.7


class KalmanFilterXYAH:
    """Constant-velocity Kalman filter over ``(cx, cy, aspect, height)``.

    Aspect ratio is tracked as a state variable (DeepSORT/ByteTrack convention),
    which keeps boxes stable when detections jitter in width.
    """

    def __init__(self) -> None:
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height = float(measurement[3])
        std = [
            2 * self._std_weight_position * height,
            2 * self._std_weight_position * height,
            1e-2,
            2 * self._std_weight_position * height,
            10 * self._std_weight_velocity * height,
            10 * self._std_weight_velocity * height,
            1e-5,
            10 * self._std_weight_velocity * height,
        ]
        mean = np.r_[np.asarray(measurement, dtype=np.float64), np.zeros(4)]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height = float(mean[3])
        std_pos = [
            self._std_weight_position * height,
            self._std_weight_position * height,
            1e-2,
            self._std_weight_position * height,
        ]
        std_vel = [
            self._std_weight_velocity * height,
            self._std_weight_velocity * height,
            1e-5,
            self._std_weight_velocity * height,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        transition = np.eye(8)
        transition[0, 4] = transition[1, 5] = transition[2, 6] = transition[3, 7] = 1.0
        mean = transition @ mean
        covariance = transition @ covariance @ transition.T + motion_cov
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height = float(mean[3])
        std = [
            self._std_weight_position * height,
            self._std_weight_position * height,
            1e-1,
            self._std_weight_position * height,
        ]
        innovation_cov = np.diag(np.square(std))
        projected_mean = mean[:4]
        projected_cov = covariance[:4, :4] + innovation_cov
        return projected_mean, projected_cov

    def update(
        self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        projected_mean, projected_cov = self.project(mean, covariance)
        try:
            kalman_gain = covariance[:, :4] @ np.linalg.inv(projected_cov)
        except np.linalg.LinAlgError:  # pragma: no cover - degenerate covariance
            return mean, covariance
        innovation = np.asarray(measurement, dtype=np.float64) - projected_mean
        new_mean = mean + kalman_gain @ innovation
        new_covariance = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean, new_covariance


def _xyah(bbox: BoundingBox) -> np.ndarray:
    cx, cy = bbox.center
    height = max(bbox.height, 1e-3)
    aspect = bbox.width / height
    return np.array([cx, cy, aspect, height], dtype=np.float64)


@dataclass
class STrack:
    """One tracklet with its Kalman state and lifecycle bookkeeping."""

    bbox: BoundingBox
    score: float
    class_id: int
    class_name: str
    frame_id: int
    timestamp_s: float
    track_id: int = 0
    mean: np.ndarray | None = None
    covariance: np.ndarray | None = None
    state: TrackState = TrackState.TENTATIVE
    hits: int = 0
    age: int = 0
    time_since_update: int = 0
    start_frame: int = 0
    first_seen_s: float = 0.0
    last_seen_s: float = 0.0
    observed_this_frame: bool = False

    @classmethod
    def from_detection(cls, detection: Detection, frame: FramePacket) -> STrack:
        return cls(
            bbox=detection.bbox,
            score=detection.confidence,
            class_id=detection.class_id,
            class_name=detection.class_name,
            frame_id=frame.frame_id,
            timestamp_s=frame.timestamp_s,
            start_frame=frame.frame_id,
            first_seen_s=frame.timestamp_s,
            last_seen_s=frame.timestamp_s,
            hits=1,
        )

    # -- lifecycle --------------------------------------------------------
    def activate(self, kalman: KalmanFilterXYAH, track_id: int) -> None:
        self.track_id = track_id
        self.mean, self.covariance = kalman.initiate(_xyah(self.bbox))
        self.state = TrackState.TENTATIVE
        self.observed_this_frame = True
        self.time_since_update = 0

    def predict(self, kalman: KalmanFilterXYAH) -> None:
        if self.mean is None or self.covariance is None:  # pragma: no cover - defensive
            return
        self.mean, self.covariance = kalman.predict(self.mean, self.covariance)
        self.time_since_update += 1
        self.observed_this_frame = False

    def update(
        self, detection: Detection, frame: FramePacket, kalman: KalmanFilterXYAH, min_hits: int
    ) -> None:
        if self.mean is None or self.covariance is None:  # pragma: no cover - defensive
            self.mean, self.covariance = kalman.initiate(_xyah(detection.bbox))
        else:
            self.mean, self.covariance = kalman.update(
                self.mean, self.covariance, _xyah(detection.bbox)
            )
        self.bbox = _mean_to_bbox(self.mean)
        self.score = detection.confidence
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.frame_id = frame.frame_id
        self.last_seen_s = frame.timestamp_s
        self.hits += 1
        self.time_since_update = 0
        self.observed_this_frame = True
        if (
            self.state is TrackState.TENTATIVE
            and self.hits >= max(1, min_hits)
            or self.state is TrackState.LOST
        ):
            self.state = TrackState.CONFIRMED

    def mark_lost(self) -> None:
        if self.state is not TrackState.REMOVED:
            self.state = TrackState.LOST

    def mark_removed(self) -> None:
        self.state = TrackState.REMOVED

    # -- views ------------------------------------------------------------
    @property
    def is_confirmed(self) -> bool:
        return self.state is TrackState.CONFIRMED

    def predicted_bbox(self) -> BoundingBox:
        if self.mean is None:  # pragma: no cover - defensive
            return self.bbox
        try:
            return _mean_to_bbox(self.mean)
        except FloatingPointError:  # pragma: no cover - defensive
            return self.bbox

    def to_public(self, source_id: str, frame: FramePacket) -> Track:
        return Track(
            track_id=self.track_id,
            source_id=source_id,
            frame_id=frame.frame_id,
            timestamp_s=frame.timestamp_s,
            bbox=self.bbox,
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=self.score,
            first_seen_s=self.first_seen_s,
            last_seen_s=self.last_seen_s,
            state=self.state,
            hits=self.hits,
            age=max(0, frame.frame_id - self.start_frame),
            session_id=frame.session_id,
        )


def _mean_to_bbox(mean: np.ndarray) -> BoundingBox:
    values = np.asarray(mean, dtype=np.float64)
    if not np.all(np.isfinite(values[:4])):
        raise FloatingPointError("Kalman state is not finite")
    cx, cy, aspect, height = (float(v) for v in values[:4])
    # Guard against a degenerate filter: a negative/zero height or an absurd
    # aspect ratio must never leak a non-physical box into events.
    height = float(np.clip(height, 1.0, 1e6))
    aspect = float(np.clip(aspect, 0.02, 20.0))
    width = max(aspect * height, 1e-3)
    return BoundingBox.from_center(cx, cy, width, height)


def _iou_distance(tracks: Sequence[STrack], detections: Sequence[STrack]) -> np.ndarray:
    if not tracks or not detections:
        return np.zeros((len(tracks), len(detections)), dtype=np.float64)
    track_boxes = [t.predicted_bbox() for t in tracks]
    det_boxes = [d.bbox for d in detections]
    return np.clip(1.0 - iou_matrix(track_boxes, det_boxes), 0.0, 1.0)


def _fuse_score(distance: np.ndarray, detections: Sequence[STrack]) -> np.ndarray:
    if distance.size == 0:
        return distance
    scores = np.array([d.score for d in detections], dtype=np.float64)[None, :]
    fused_similarity = (1.0 - distance) * scores
    return 1.0 - fused_similarity


def _apply_class_gate(
    distance: np.ndarray, tracks: Sequence[STrack], detections: Sequence[STrack]
) -> np.ndarray:
    """Forbid associations between different vehicle classes when requested."""
    if distance.size == 0:
        return distance
    track_classes = np.array([t.class_id for t in tracks], dtype=np.int64)[:, None]
    det_classes = np.array([d.class_id for d in detections], dtype=np.int64)[None, :]
    gated = distance.copy()
    gated[track_classes != det_classes] = INFEASIBLE_COST
    return gated


def _associate(
    tracks: Sequence[STrack],
    detections: Sequence[STrack],
    max_distance: float,
    *,
    fuse_score: bool = False,
    class_aware: bool = False,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal assignment between tracks and detections.

    Returns ``(matches, unmatched_track_indices, unmatched_detection_indices)``.
    """
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))
    distance = _iou_distance(tracks, detections)
    if class_aware:
        distance = _apply_class_gate(distance, tracks, detections)
    if fuse_score:
        distance = _fuse_score(distance, detections)
    rows, cols = linear_sum_assignment(distance)
    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()
    for row, col in zip(rows.tolist(), cols.tolist(), strict=False):
        if distance[row, col] <= max_distance:
            matches.append((row, col))
            matched_tracks.add(row)
            matched_dets.add(col)
    unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_tracks]
    unmatched_dets = [j for j in range(len(detections)) if j not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets


class ByteTracker:
    """Per-source ByteTrack tracker producing :class:`Track` observations."""

    def __init__(self, config: TrackerConfig, source_id: str = "") -> None:
        self._config = config
        self._source_id = source_id
        self._session_id = ""
        self._kalman = KalmanFilterXYAH()
        self._tracks: list[STrack] = []
        self._frame_id = 0
        self._next_id = 1
        self._last_timestamp_s = -math.inf
        self.timestamp_regressions = 0
        self.session_resets = 0
        self.total_created = 0

    # -- introspection ----------------------------------------------------
    @property
    def frame_id(self) -> int:
        return self._frame_id

    @property
    def confirmed_count(self) -> int:
        return sum(1 for t in self._tracks if t.is_confirmed)

    @property
    def lost_count(self) -> int:
        return sum(1 for t in self._tracks if t.state is TrackState.LOST)

    @property
    def tentative_count(self) -> int:
        return sum(1 for t in self._tracks if t.state is TrackState.TENTATIVE)

    def reset(self) -> None:
        """Clear all state so a new source session never inherits ids."""
        self._tracks.clear()
        self._frame_id = 0
        self._next_id = 1
        self._last_timestamp_s = -math.inf
        self._session_id = ""

    # -- update -----------------------------------------------------------
    def update(self, detections: Sequence[Detection], frame: FramePacket) -> list[Track]:
        if not self._source_id:
            self._source_id = frame.source_id
        elif frame.source_id != self._source_id:  # pragma: no cover - guarded by pipeline
            raise ValueError(
                "ByteTracker is bound to a single source session; create a new tracker for "
                f"'{frame.source_id}' instead of reusing the one for '{self._source_id}'"
            )
        if frame.session_id:
            if self._session_id and frame.session_id != self._session_id:
                # A live reconnect started a new capture session: ids from the old
                # session must never be reused or matched to the new one.
                LOGGER.warning(
                    "capture session changed for '%s' (%s -> %s); resetting tracker",
                    self._source_id,
                    self._session_id,
                    frame.session_id,
                )
                self.reset()
                self.session_resets += 1
            self._session_id = frame.session_id

        timestamp = float(frame.timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("frame timestamp must be finite")
        if timestamp < self._last_timestamp_s - 1e-6:
            # Explicit handling instead of silent nonsense: clamp to the last
            # accepted timestamp and count the regression for diagnostics.
            self.timestamp_regressions += 1
            LOGGER.warning(
                "non-monotonic timestamp %.6fs after %.6fs; clamping for tracking",
                timestamp,
                self._last_timestamp_s,
            )
            timestamp = self._last_timestamp_s
            frame = replace(frame, timestamp_s=timestamp)
        self._last_timestamp_s = timestamp
        self._frame_id += 1

        dets = [STrack.from_detection(d, frame) for d in detections]
        dets.sort(key=lambda d: d.score, reverse=True)
        high = [d for d in dets if d.score >= self._config.track_thresh]
        low = [d for d in dets if self._config.low_thresh <= d.score < self._config.track_thresh]

        for track in self._tracks:
            if track.state is not TrackState.REMOVED:
                track.predict(self._kalman)

        confirmed_pool = [
            t for t in self._tracks if t.state in (TrackState.CONFIRMED, TrackState.LOST)
        ]
        tentative_pool = [t for t in self._tracks if t.state is TrackState.TENTATIVE]

        # Stage 1: high-score detections vs all live tracks, score-fused IoU.
        matches, remaining_tracks, remaining_high = _associate(
            confirmed_pool,
            high,
            self._config.match_thresh,
            fuse_score=True,
            class_aware=self._config.class_aware,
        )
        for track_index, det_index in matches:
            confirmed_pool[track_index].update(
                self._detection_of(high[det_index], frame),
                frame,
                self._kalman,
                self._config.min_hits,
            )

        # Stage 2: low-score detections may only keep confirmed (never lost-only) tracks.
        low_candidates = [
            confirmed_pool[i]
            for i in remaining_tracks
            if confirmed_pool[i].state is TrackState.CONFIRMED
        ]
        matches2, _unmatched_candidates, _remaining_low = _associate(
            low_candidates,
            low,
            SECOND_STAGE_MAX_DISTANCE,
            class_aware=self._config.class_aware,
        )
        for track_index, det_index in matches2:
            low_candidates[track_index].update(
                self._detection_of(low[det_index], frame),
                frame,
                self._kalman,
                self._config.min_hits,
            )

        # Stage 3: remaining high-score detections may update tentative tracks.
        remaining_high_tracks = [high[i] for i in remaining_high]
        matches3, _unmatched_tentative, unmatched_high = _associate(
            tentative_pool,
            remaining_high_tracks,
            TENTATIVE_MAX_DISTANCE,
            class_aware=self._config.class_aware,
        )
        for track_index, det_index in matches3:
            tentative_pool[track_index].update(
                self._detection_of(remaining_high_tracks[det_index], frame),
                frame,
                self._kalman,
                self._config.min_hits,
            )

        # New tracks from high-score detections that found no matching track.
        for det_index in unmatched_high:
            detection = remaining_high_tracks[det_index]
            if detection.score < self._config.new_track_thresh:
                continue
            track = STrack.from_detection(self._detection_of(detection, frame), frame)
            track.activate(self._kalman, self._next_id)
            if track.hits >= max(1, self._config.min_hits):
                track.state = TrackState.CONFIRMED
            self._next_id += 1
            self.total_created += 1
            self._tracks.append(track)

        # Tentative tracks that were not matched this frame are dropped.
        for track in tentative_pool:
            if track.state is TrackState.TENTATIVE and track.time_since_update >= 1:
                track.mark_removed()

        # Confirmed tracks that were not matched this frame become lost, then expire.
        for track in confirmed_pool:
            if track.state is TrackState.CONFIRMED and track.time_since_update >= 1:
                track.mark_lost()
            if self._should_remove(track):
                track.mark_removed()

        self._tracks = [t for t in self._tracks if t.state is not TrackState.REMOVED]

        observations: list[Track] = []
        for track in self._tracks:
            if track.observed_this_frame and track.is_confirmed:
                observations.append(track.to_public(self._source_id, frame))
        observations.sort(key=lambda t: t.track_id)
        return observations

    def _should_remove(self, track: STrack) -> bool:
        """Expiry rule: time-aware when configured, processed-frame fallback otherwise."""
        if track.state is not TrackState.LOST:
            return False
        if self._config.max_lost_seconds is not None:
            gap = self._last_timestamp_s - track.last_seen_s
            return gap > self._config.max_lost_seconds
        return track.time_since_update > self._config.max_lost_frames

    def _detection_of(self, candidate: STrack, frame: FramePacket) -> Detection:
        return Detection(
            frame_id=frame.frame_id,
            source_id=frame.source_id,
            timestamp_s=frame.timestamp_s,
            bbox=candidate.bbox,
            class_id=candidate.class_id,
            class_name=candidate.class_name,
            confidence=candidate.score,
        )
