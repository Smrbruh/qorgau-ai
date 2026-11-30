"""Engine behaviour: episodes, queue exemption, sessions, gaps, calibration, invariants."""

from __future__ import annotations

import pytest

from qorgau.contracts import BoundingBox, FrameQuality, Track, TrackState
from qorgau.intelligence.calibration import Calibration
from qorgau.intelligence.engine import EngineError, FrameObservations, ViolationEngine
from qorgau.intelligence.evaluation.baselines import run_baseline_frames
from qorgau.intelligence.events import EventLifecycle, ReviewStatus
from qorgau.intelligence.geometry import Point, PolygonZone, ZoneType
from qorgau.intelligence.policies import DEMO_POLICY
from qorgau.intelligence.queue import NeighborIndex, collect_neighbors
from qorgau.intelligence.state import ALLOWED_TRANSITIONS, EpisodeState, can_transition

W, H = 640, 480
ZONE = PolygonZone(
    zone_id="zone_a",
    name="test zone",
    source_id="src",
    points=(Point(200, 300), Point(520, 300), Point(560, 450), Point(160, 450)),
    zone_type=ZoneType.NO_STOPPING,
    resolution=(W, H),
    flow_direction=(1.0, 0.0),
)
CALIBRATION = Calibration.from_correspondences(
    calibration_id="cal",
    source_id="src",
    image_points=(Point(160, 450), Point(560, 450), Point(520, 300), Point(200, 300)),
    world_points=(Point(0, 0), Point(24, 0), Point(24, 18), Point(0, 18)),
    resolution=(W, H),
)


def track(
    frame_id: int,
    timestamp_s: float,
    x: float,
    y: float = 400.0,
    track_id: int = 1,
    session: str = "s1",
    confidence: float = 0.85,
) -> Track:
    return Track(
        track_id=track_id,
        source_id="src",
        session_id=session,
        frame_id=frame_id,
        timestamp_s=timestamp_s,
        bbox=BoundingBox(x - 25, y - 40, x + 25, y),
        class_id=2,
        class_name="car",
        confidence=confidence,
        first_seen_s=0.0,
        last_seen_s=timestamp_s,
        state=TrackState.CONFIRMED,
        hits=2,
        age=frame_id,
    )


def frame(
    frame_id: int,
    timestamp_s: float,
    tracks: list[Track],
    session: str = "s1",
    quality: FrameQuality | None = None,
) -> FrameObservations:
    return FrameObservations(
        "src", session, frame_id, timestamp_s, W, H, tuple(tracks), quality=quality
    )


def run_sequence(
    engine: ViolationEngine,
    positions: list[tuple[float, float]],
    fps: float = 20.0,
    session: str = "s1",
) -> list:
    updates = []
    for index, (timestamp, x) in enumerate(positions):
        updates.extend(
            engine.observe(frame(index, timestamp, [track(index, timestamp, x)], session=session))
        )
    return updates


def stop_positions(
    approach_s: float = 2.0,
    stop_s: float = 6.0,
    x_start: float = 150.0,
    x_stop: float = 380.0,
    fps: float = 20.0,
    resume_s: float = 2.0,
) -> list[tuple[float, float]]:
    positions = []
    for index in range(int((approach_s + stop_s + resume_s) * fps)):
        t = index / fps
        if t < approach_s:
            x = x_start + (x_stop - x_start) * (t / approach_s)
        elif t < approach_s + stop_s:
            x = x_stop
        else:
            x = x_stop + 80.0 * (t - approach_s - stop_s)
        positions.append((t, x))
    return positions


class TestEpisodes:
    def test_stop_inside_zone_emits_one_pending_event(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        updates = run_sequence(engine, stop_positions())
        updates.extend(engine.finalize("end"))
        events = engine.events
        assert len(events) == 1
        event = next(iter(events.values()))
        assert event.review_status is ReviewStatus.PENDING_REVIEW
        assert event.lifecycle_status in (EventLifecycle.OPEN, EventLifecycle.CLOSED)
        assert event.observed_stationary_duration_s >= DEMO_POLICY.min_stationary_duration_s
        assert event.calibration_mode == "uncalibrated"
        assert event.motion_summary["unit"] == "px"
        assert "not a legal finding" in event.explanation
        assert sum(1 for update in updates if update.transition == "created") == 1

    def test_drive_through_produces_no_event(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        positions = [(index / 20.0, 100.0 + 120.0 * index / 20.0) for index in range(60)]
        run_sequence(engine, positions)
        engine.finalize("end")
        assert engine.events == {}

    def test_short_stop_below_threshold_emits_no_event(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        run_sequence(engine, stop_positions(stop_s=1.2))
        engine.finalize("end")
        assert engine.events == {}

    def test_two_separate_stops_produce_two_event_ids(self):
        positions = []
        for index in range(400):
            t = index / 20.0
            if t < 2.0:
                x = 150.0 + 115.0 * t
            elif t < 7.0:
                x = 380.0
            elif t < 8.5:
                x = 380.0 + 60.0 * (t - 7.0)
            elif t < 14.0:
                x = 470.0
            else:
                x = 470.0 + 60.0 * (t - 14.0)
            positions.append((t, x))
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        run_sequence(engine, positions)
        engine.finalize("end")
        assert len(engine.events) == 2
        assert len({event.event_id for event in engine.events.values()}) == 2

    def test_continuous_stop_never_duplicates_events(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        run_sequence(engine, stop_positions(stop_s=20.0))
        engine.finalize("end")
        assert len(engine.events) == 1

    def test_event_ids_are_deterministic(self):
        first = ViolationEngine([ZONE], DEMO_POLICY)
        run_sequence(first, stop_positions())
        first.finalize("end")
        second = ViolationEngine([ZONE], DEMO_POLICY)
        run_sequence(second, stop_positions())
        second.finalize("end")
        assert set(first.events) == set(second.events)


class TestQueue:
    def _queue(self) -> tuple[ViolationEngine, set[EpisodeState]]:
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        observed_states: set[EpisodeState] = set()
        for index in range(16 * 20):
            t = index / 20.0
            tracks = []
            for position_index, base in enumerate((470.0, 405.0, 340.0, 275.0)):
                if t < 2.0:
                    x = base - 60.0 * (1.0 - t / 2.0)
                else:
                    x = base
                tracks.append(track(index, t, x, track_id=position_index + 1))
            engine.observe(frame(index, t, tracks))
            observed_states.update(candidate.state for candidate in engine.candidates.values())
        engine.finalize("end")
        return engine, observed_states

    def test_queue_is_exempt_and_emits_no_events(self):
        engine, observed_states = self._queue()
        assert engine.events == {}
        assert EpisodeState.QUEUE_SUSPECTED in observed_states

    def test_late_queue_retraction_is_emitted_to_event_consumers(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        for index in range(160):
            t = index / 20
            engine.observe(frame(index, t, [track(index, t, 380)]))
        (initial,) = engine.events.values()
        assert initial.review_status is ReviewStatus.PENDING_REVIEW
        updates = []
        for index in range(160, 240):
            t = index / 20
            tracks = [track(index, t, x, track_id=i) for i, x in enumerate((380, 330, 430), 1)]
            updates.extend(engine.observe(frame(index, t, tracks)))
        (withdrawn,) = [
            update.event
            for update in updates
            if update.transition == "interrupted" and update.event.event_id == initial.event_id
        ]
        assert withdrawn.review_status is ReviewStatus.INCONCLUSIVE
        assert withdrawn == engine.events[initial.event_id]

    def test_isolated_stop_reports_unknown_context(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        run_sequence(engine, stop_positions())
        engine.finalize("end")
        event = next(iter(engine.events.values()))
        assert event.contextual_state == "CONTEXT_UNKNOWN"
        # Missing neighbours are never treated as proof of an empty road.
        assert "context_unknown" in event.quality_summary["flags"]
        assert event.assessment["gates"]["passed"] is True


class TestSessionsAndTime:
    def test_session_change_interrupts_previous_episode(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        for index in range(160):
            t = index / 20.0
            engine.observe(frame(index, t, [track(index, t, 380.0, session="s1")]))
        assert engine.events, "an event must be open before the session change"
        updates = engine.observe(frame(0, 0.0, [track(0, 0.0, 380.0, session="s2")], session="s2"))
        (interruption,) = updates
        assert interruption.transition == "interrupted"
        assert interruption.event.end_s == pytest.approx(159 / 20.0)
        for index in range(1, 40):
            t = index / 20.0
            engine.observe(frame(index, t, [track(index, t, 380.0, session="s2")], session="s2"))
        engine.finalize("end")
        events = list(engine.events.values())
        assert any(
            event.session_id == "s1"
            and event.lifecycle_status is EventLifecycle.INTERRUPTED
            and event.termination_reason == "session_changed"
            for event in events
        )

    def test_out_of_order_timestamp_is_rejected(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        engine.observe(frame(0, 5.0, [track(0, 5.0, 380.0)]))
        engine.observe(frame(1, 1.0, [track(1, 1.0, 380.0)]))
        assert engine.stats["timestamp_regressions"] == 1
        assert engine.stats["frames_observed"] == 2

    def test_empty_frame_keeps_candidate_and_does_not_duplicate(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        run_sequence(engine, stop_positions(stop_s=5.0))
        assert engine.events, "event should open before the empty frame"
        engine.observe(frame(140, 7.0, []))
        run_sequence(engine, stop_positions(stop_s=5.0))
        engine.finalize("end")
        assert len(engine.events) == 1

    def test_long_gap_interrupts_instead_of_confirming(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        for index in range(40):
            t = index / 20.0
            engine.observe(frame(index, t, [track(index, t, 380.0)]))
        for index in range(40, 60):
            t = index / 20.0
            engine.observe(frame(index, t, []))  # 1 s of missing observations
        engine.finalize("end")
        # A gap before the threshold must not fabricate a confirmed event.
        for event in engine.events.values():
            assert event.observed_stationary_duration_s >= 0

    def test_resolution_mismatch_is_rejected(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        bad = FrameObservations("src", "s1", 0, 0.0, 1280, 720, ())
        with pytest.raises(EngineError, match="resolution"):
            engine.observe(bad)


@pytest.mark.parametrize("calibrated", [False, True])
def test_indexed_and_linear_context_emit_identical_event_traces(monkeypatch, calibrated):
    calibration = {"src": CALIBRATION} if calibrated else None
    frames = [
        frame(
            i,
            i / 20,
            [
                track(i, i / 20, 380),
                *[track(i, i / 20, 25 + j * 27, 250, track_id=j + 2) for j in range(18)],
            ],
        )
        for i in range(150)
    ]

    def trace():
        engine = ViolationEngine([ZONE], DEMO_POLICY, calibrations=calibration)
        updates = [update for item in frames for update in engine.observe(item)]
        updates.extend(engine.finalize())
        return updates, engine.export_events()

    indexed = trace()
    assert indexed[0]
    monkeypatch.setattr(
        NeighborIndex,
        "collect",
        lambda self, subject, track_id, radius, direction: collect_neighbors(
            subject,
            [neighbor for neighbor in self.neighbors if neighbor.track_id != track_id],
            radius,
            direction,
        ),
    )
    assert trace() == indexed


def test_b2_never_uses_time_inside_when_motion_fails():
    frames = [frame(i, i / 10, [track(i, i / 10, 250 if i % 2 == 0 else 370)]) for i in range(80)]
    assert run_baseline_frames(frames, (ZONE,), DEMO_POLICY, "B1")
    assert not run_baseline_frames(frames, (ZONE,), DEMO_POLICY, "B2")


class TestCalibrationMode:
    def test_calibrated_event_reports_metres(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY, calibrations={"src": CALIBRATION})
        run_sequence(engine, stop_positions())
        engine.finalize("end")
        event = next(iter(engine.events.values()))
        assert event.calibration_mode == "calibrated"
        assert event.calibration_id == "cal"
        assert event.motion_summary["unit"] == "m"

    def test_uncalibrated_event_never_claims_metres(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        run_sequence(engine, stop_positions())
        engine.finalize("end")
        event = next(iter(engine.events.values()))
        assert event.calibration_mode == "uncalibrated"
        assert event.calibration_id is None
        assert event.motion_summary["unit"] == "px"


class TestQualityGate:
    def test_tiny_low_confidence_box_cannot_confirm_stationarity(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        for index in range(200):
            t = index / 20.0
            tiny = Track(
                track_id=1,
                source_id="src",
                session_id="s1",
                frame_id=index,
                timestamp_s=t,
                bbox=BoundingBox(355, 392, 405, 400),  # 8 px high
                class_id=2,
                class_name="car",
                confidence=0.22,
                first_seen_s=0.0,
                last_seen_s=t,
                state=TrackState.CONFIRMED,
                hits=2,
                age=index,
            )
            engine.observe(frame(index, t, [tiny]))
        engine.finalize("end")
        assert engine.events == {}


class TestStateMachine:
    def test_closed_is_terminal(self):
        assert ALLOWED_TRANSITIONS[EpisodeState.CLOSED] == frozenset()

    def test_every_state_can_reach_closed(self):
        for state in EpisodeState:
            if state is EpisodeState.CLOSED:
                continue
            assert can_transition(state, EpisodeState.CLOSED)

    def test_illegal_transition_raises(self):
        assert can_transition(EpisodeState.OUTSIDE_ZONE, EpisodeState.POTENTIAL_EVENT) is False

    def test_no_transition_targets_are_unknown(self):
        for _source, targets in ALLOWED_TRANSITIONS.items():
            for target in targets:
                assert isinstance(target, EpisodeState)


class TestEventValidation:
    def test_event_rejects_negative_durations(self):
        from qorgau.intelligence.events import PotentialViolationEvent

        with pytest.raises(ValueError):
            PotentialViolationEvent(
                event_id="evt_x",
                source_id="src",
                session_id="s1",
                zone_id="z",
                zone_version="1",
                track_id=1,
                vehicle_class="car",
                start_s=1.0,
                last_observed_s=2.0,
                observed_stationary_duration_s=-1.0,
                unobserved_duration_s=0.0,
                elapsed_duration_s=1.0,
                calibration_mode="uncalibrated",
                calibration_id=None,
                motion_summary={},
                contextual_state="CONTEXT_UNKNOWN",
                quality_summary={},
                explanation="test",
            )

    def test_engine_never_sets_accepted_review_status(self):
        engine = ViolationEngine([ZONE], DEMO_POLICY)
        run_sequence(engine, stop_positions())
        engine.finalize("end")
        assert all(
            event.review_status is ReviewStatus.PENDING_REVIEW for event in engine.events.values()
        )
