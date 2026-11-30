"""Opt-in context and gap experiments. The default B4 engine remains separate."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import replace

from ..contracts import Track
from .context import ContextAssessment, ContextState
from .engine import EventUpdate, FrameObservations, ViolationEngine
from .geometry import Point, PolygonZone
from .motion import MotionState
from .queue import NeighborIndex
from .state import CandidateEpisode
from .stationarity import GapAwareStationarity


class ContextIntelligenceEngine(ViolationEngine):
    """Experimental B4 variant with conservative, session-scoped association."""

    def __init__(self, *args, context_mode: str = "temporal", gaps: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.context_mode = context_mode
        self.gaps = gaps
        self._history: dict[tuple[str, str, int], deque[Track]] = {}
        self._cohorts: dict[tuple[str, str, int, str], tuple[frozenset[int], float, bool]] = {}

    def observe(self, frame: FrameObservations) -> list[EventUpdate]:
        stream = (frame.source_id, frame.session_id)
        last = self._last_timestamp.get(stream)
        if not frame.frame_processed or (last is not None and frame.timestamp_s < last - 1e-6):
            return super().observe(frame)
        tracks = {track.track_id: track for track in frame.tracks}
        if self.gaps and self._active_session.get(frame.source_id) == frame.session_id:
            self._associate(frame, tracks)
        for key, history in list(self._history.items()):
            if key[0] == frame.source_id and (
                key[1] != frame.session_id or frame.timestamp_s - history[-1].timestamp_s > 4.5
            ):
                del self._history[key]
        for track_id, track in tracks.items():
            history = self._history.setdefault((*stream, track_id), deque(maxlen=160))
            history.append(track)
            while frame.timestamp_s - history[0].timestamp_s > 4.5:
                history.popleft()
        updates = super().observe(frame)
        for key in self._cohorts.keys() - self._candidates.keys():
            del self._cohorts[key]
        return updates

    def _associate(self, frame: FrameObservations, tracks: Mapping[int, Track]) -> None:
        stream = (frame.source_id, frame.session_id)
        fresh = [
            track for track in tracks.values() if (*stream, track.track_id) not in self._history
        ]
        if not fresh:
            return
        proposals = []
        for key, candidate in self._candidates.items():
            if (
                key[:2] != stream
                or candidate.track_id in tracks
                or candidate.has_open_event
                or candidate.stationarity.state
                not in {MotionState.STATIONARY, MotionState.STATIONARY_CANDIDATE}
                or frame.timestamp_s - candidate.last_observed_s
                > candidate.policy.fragment_max_gap_s
            ):
                continue
            history = self._history.get((*stream, candidate.track_id))
            if not history:
                continue
            old = history[-1]
            for new in fresh:
                point = self._ground_point(new)
                if (
                    new.class_id == old.class_id
                    and 0.67 <= new.bbox.height / old.bbox.height <= 1.5
                    and candidate.zone.contains(point)
                    and point.distance_to(self._ground_point(old))
                    <= 0.40 * min(old.bbox.height, new.bbox.height)
                ):
                    proposals.append((key, new.track_id))
        on_old = Counter(key for key, _ in proposals)
        on_new = Counter(track_id for _, track_id in proposals)
        for key, track_id in proposals:
            if on_old[key] == on_new[track_id] == 1:
                candidate = self._candidates.pop(key)
                candidate.stationarity.missing(frame.timestamp_s)
                candidate.track_id = track_id
                self._candidates[candidate.key] = candidate
                self._episode_counter[candidate.key] = candidate.episode_index
                self.stats["fragment_links"] = self.stats.get("fragment_links", 0) + 1

    def _start_candidate(
        self,
        track: Track,
        zone: PolygonZone,
        frame: FrameObservations,
        key: tuple[str, str, int, str],
    ) -> None:
        super()._start_candidate(track, zone, frame, key)
        if self.gaps:
            candidate = self._candidates[key]
            estimator = GapAwareStationarity(
                candidate.policy,
                candidate.calibrated,
                robust_motion=self._enable_robust_motion,
                temporal_hysteresis=self._enable_temporal_hysteresis,
            )
            point = self._working_point(self._ground_point(track), frame.source_id)
            estimator.observe(frame.timestamp_s, point.x, point.y)
            candidate.stationarity = estimator
            candidate.observations = 1

    def _handle_missing(
        self, candidate: CandidateEpisode, frame: FrameObservations, updates: list[EventUpdate]
    ) -> None:
        if (
            self.gaps
            and not candidate.has_open_event
            and frame.timestamp_s - candidate.last_observed_s <= GapAwareStationarity.bridge_limit_s
        ):
            candidate.stationarity.missing(frame.timestamp_s)
            self.stats["gaps_tolerated"] += 1
        else:
            super()._handle_missing(candidate, frame, updates)

    def _assess_context(
        self, candidate: CandidateEpisode, subject: Point, neighbors: NeighborIndex | None
    ) -> ContextAssessment:
        previous = super()._assess_context(candidate, subject, neighbors)
        direction = candidate.zone.flow_direction
        if (
            candidate.calibrated
            or direction is None
            or neighbors is None
            or self.context_mode == "legacy"
        ):
            return previous
        stream = (candidate.source_id, candidate.session_id)
        current = self._history[(*stream, candidate.track_id)][-1]
        nx, ny = direction
        magnitude = math.hypot(nx, ny)
        if magnitude <= 1e-9:
            return previous
        nx, ny = nx / magnitude, ny / magnitude
        lane = [(0.0, current)]
        for neighbor in neighbors.neighbors:
            if neighbor.track_id == candidate.track_id or not neighbor.stationary:
                continue
            other = self._history[(*stream, neighbor.track_id)][-1]
            dx, dy = neighbor.point.x - subject.x, neighbor.point.y - subject.y
            same_scale = 0.6 <= other.bbox.height / current.bbox.height <= 1.67
            if same_scale and abs(dy * nx - dx * ny) <= 0.45 * min(
                current.bbox.height, other.bbox.height
            ):
                lane.append((dx * nx + dy * ny, other))
        lane.sort(key=lambda entry: entry[0])
        start = lane.index((0.0, current))
        lo = hi = start
        while lo > 0 and _close_headway(lane[lo - 1], lane[lo], nx, ny):
            lo -= 1
        while hi + 1 < len(lane) and _close_headway(lane[hi], lane[hi + 1], nx, ny):
            hi += 1
        group = lane[lo : hi + 1]
        stamp = current.timestamp_s
        if len(group) > candidate.policy.queue_min_neighbors:
            ids = frozenset(item.track_id for _, item in group)
            old_ids, since, confirmed = self._cohorts.get(
                candidate.key, (frozenset(), stamp, False)
            )
            if old_ids != ids:
                since, confirmed = stamp, False
            collective = (
                sum(
                    self._advanced(self._history[(*stream, item.track_id)], nx, ny)
                    for _, item in group
                )
                > candidate.policy.queue_min_neighbors
            )
            if self.context_mode == "headway":
                confirmed = True
            elif self.context_mode == "collective":
                confirmed = collective
            else:
                # Keep a confirmed cohort while the same lane chain persists.
                if not (collective or confirmed):
                    since = stamp
                confirmed = confirmed or (collective and stamp - since >= 0.35)
            self._cohorts[candidate.key] = (ids, since, confirmed)
            if confirmed:
                reason = "normalized_headway_cohort"
                evidence = replace(previous.evidence, reason=reason)
                return ContextAssessment(ContextState.QUEUE_LIKELY, 0.8, evidence, reason)
        else:
            self._cohorts.pop(candidate.key, None)
        if previous.state is ContextState.QUEUE_LIKELY:
            return ContextAssessment(
                ContextState.CONTEXT_UNKNOWN, 0.3, previous.evidence, "cohort_unconfirmed"
            )
        return previous

    def _advanced(self, history: deque[Track], nx: float, ny: float) -> bool:
        a = self._ground_point(history[0])
        b = self._ground_point(history[-1])
        track = history[-1]
        return (b.x - a.x) * nx + (b.y - a.y) * ny >= 0.38 * _extent(track, nx, ny)


def _extent(track: Track, nx: float, ny: float) -> float:
    return abs(nx) * track.bbox.width + abs(ny) * track.bbox.height


def _close_headway(
    left: tuple[float, Track], right: tuple[float, Track], nx: float, ny: float
) -> bool:
    scale = math.sqrt(_extent(left[1], nx, ny) * _extent(right[1], nx, ny))
    return right[0] - left[0] <= 3.5 * scale
