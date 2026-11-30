"""ByteTrack lifecycle: stable ids, gap handling, expiry, reset and class gating."""

from __future__ import annotations

import numpy as np
import pytest

from qorgau.config import TrackerConfig
from qorgau.contracts import TrackState
from qorgau.vision.tracker import ByteTracker

from ..conftest import make_detection, make_frame

BLANK = np.zeros((64, 64, 3), dtype=np.uint8)


def feed(
    tracker: ByteTracker, boxes, frame_id: int, *, class_id: int = 2, confidence: float = 0.9
) -> list:
    detections = [
        make_detection(
            box,
            confidence=confidence,
            class_id=class_id,
            class_name="car" if class_id == 2 else "truck",
            frame_id=frame_id,
        )
        for box in boxes
    ]
    return tracker.update(detections, make_frame(BLANK, frame_id=frame_id))


def test_single_object_keeps_one_id_across_frames():
    tracker = ByteTracker(TrackerConfig(min_hits=2, max_lost_frames=10))
    seen_ids = set()
    for frame_id in range(20):
        x = 10 + frame_id * 3
        tracks = feed(tracker, [(x, 10, x + 30, 50)], frame_id)
        seen_ids.update(t.track_id for t in tracks)
        assert len(tracks) <= 1
    assert seen_ids == {1}
    assert tracker.total_created == 1


def test_track_is_not_reported_before_min_hits():
    tracker = ByteTracker(TrackerConfig(min_hits=3))
    assert feed(tracker, [(0, 0, 40, 40)], 0) == []
    assert feed(tracker, [(1, 0, 41, 40)], 1) == []
    confirmed = feed(tracker, [(2, 0, 42, 40)], 2)
    assert len(confirmed) == 1
    assert confirmed[0].state is TrackState.CONFIRMED
    assert confirmed[0].hits == 3


def test_short_detection_gap_keeps_the_same_track():
    tracker = ByteTracker(TrackerConfig(min_hits=2, max_lost_frames=10))
    feed(tracker, [(10, 10, 50, 60)], 0)
    first = feed(tracker, [(12, 10, 52, 60)], 1)
    track_id = first[0].track_id
    for frame_id in (2, 3, 4):
        assert feed(tracker, [], frame_id) == []
    resumed = feed(tracker, [(20, 10, 60, 60)], 5)
    assert [t.track_id for t in resumed] == [track_id]
    assert resumed[0].first_seen_s < resumed[0].last_seen_s


def test_track_expires_after_max_lost_frames():
    tracker = ByteTracker(TrackerConfig(min_hits=1, max_lost_frames=3))
    feed(tracker, [(10, 10, 50, 60)], 0)
    for frame_id in (1, 2, 3, 4, 5):
        feed(tracker, [], frame_id)
    assert tracker.lost_count == 0
    resumed = feed(tracker, [(10, 10, 50, 60)], 6)
    assert [t.track_id for t in resumed] == [2]


def test_empty_detection_frames_are_handled_and_tracks_become_lost():
    tracker = ByteTracker(TrackerConfig(min_hits=1, max_lost_frames=10))
    feed(tracker, [(0, 0, 40, 40)], 0)
    assert feed(tracker, [], 1) == []
    assert tracker.confirmed_count == 0
    assert tracker.lost_count == 1


def test_reset_clears_state_and_restarts_ids():
    tracker = ByteTracker(TrackerConfig(min_hits=1))
    feed(tracker, [(0, 0, 40, 40)], 0)
    tracker.reset()
    assert tracker.confirmed_count == 0
    assert tracker.frame_id == 0
    again = feed(tracker, [(0, 0, 40, 40)], 0)
    assert [t.track_id for t in again] == [1]


def test_low_confidence_detections_do_not_create_tracks():
    tracker = ByteTracker(
        TrackerConfig(min_hits=1, track_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6)
    )
    assert feed(tracker, [(0, 0, 40, 40)], 0, confidence=0.05) == []
    assert tracker.total_created == 0


def test_low_confidence_detection_keeps_an_existing_track_alive():
    tracker = ByteTracker(
        TrackerConfig(min_hits=1, track_thresh=0.5, low_thresh=0.1, max_lost_frames=5)
    )
    feed(tracker, [(10, 10, 50, 60)], 0, confidence=0.9)
    tracks = feed(tracker, [(12, 10, 52, 60)], 1, confidence=0.2)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1


def test_class_aware_tracking_does_not_swap_classes():
    tracker = ByteTracker(TrackerConfig(min_hits=1, class_aware=True))
    tracks = tracker.update(
        [
            make_detection((0, 0, 40, 40), class_id=2, class_name="car"),
            make_detection((0, 0, 40, 40), class_id=7, class_name="truck"),
        ],
        make_frame(BLANK),
    )
    assert len(tracks) == 2
    assert {t.class_name for t in tracks} == {"car", "truck"}


def test_tracker_rejects_a_second_video_source():
    tracker = ByteTracker(TrackerConfig(min_hits=1))
    tracker.update([], make_frame(BLANK, source_id="camera-a"))
    with pytest.raises(ValueError, match="single source session"):
        tracker.update([], make_frame(BLANK, source_id="camera-b"))


def test_two_separated_objects_get_distinct_ids():
    tracker = ByteTracker(TrackerConfig(min_hits=1))
    tracks = tracker.update(
        [make_detection((0, 0, 20, 20)), make_detection((100, 100, 140, 140))],
        make_frame(np.zeros((160, 160, 3), dtype=np.uint8)),
    )
    assert len({t.track_id for t in tracks}) == 2


class TestTimeAwareExpiry:
    def test_max_lost_seconds_overrides_frame_count(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1, max_lost_frames=1000, max_lost_seconds=0.5))
        feed(tracker, [(10, 10, 50, 60)], 0)
        # 20 processed frames within 0.4 s: frame count is large, time gap is small.
        for index in range(1, 9):
            tracker.update([], make_frame(BLANK, frame_id=index, timestamp_s=index * 0.05))
        resumed = tracker.update(
            [make_detection((12, 10, 52, 60), frame_id=9)],
            make_frame(BLANK, frame_id=9, timestamp_s=0.4),
        )
        assert [track.track_id for track in resumed] == [1]

    def test_max_lost_seconds_expires_even_with_few_frames(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1, max_lost_frames=1000, max_lost_seconds=0.5))
        feed(tracker, [(10, 10, 50, 60)], 0)
        tracker.update([], make_frame(BLANK, frame_id=1, timestamp_s=0.3))
        tracker.update([], make_frame(BLANK, frame_id=2, timestamp_s=0.9))
        resumed = tracker.update(
            [make_detection((10, 10, 50, 60), frame_id=3)],
            make_frame(BLANK, frame_id=3, timestamp_s=1.0),
        )
        assert [track.track_id for track in resumed] == [2]
        assert tracker.total_created == 2


class TestSessionIdentity:
    def test_new_session_resets_ids_and_counts(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1))
        first = tracker.update(
            [make_detection((0, 0, 40, 40))], make_frame(BLANK, session_id="session-a")
        )
        assert [track.track_id for track in first] == [1]
        assert first[0].session_id == "session-a"
        second = tracker.update(
            [make_detection((0, 0, 40, 40))],
            make_frame(BLANK, frame_id=1, session_id="session-b"),
        )
        assert tracker.session_resets == 1
        assert [track.track_id for track in second] == [1]
        assert second[0].session_id == "session-b"

    def test_non_monotonic_timestamp_is_clamped_and_counted(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1))
        tracker.update([make_detection((0, 0, 40, 40))], make_frame(BLANK, timestamp_s=5.0))
        tracker.update(
            [make_detection((1, 0, 41, 40))],
            make_frame(BLANK, frame_id=1, timestamp_s=2.0),
        )
        assert tracker.timestamp_regressions == 1
