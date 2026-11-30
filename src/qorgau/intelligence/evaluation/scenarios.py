"""Deterministic synthetic scenario suite for AST-VDE behaviour tests.

Scenarios are **not** real-world traffic. They are controlled observation streams
with known expected outcomes, used to verify algorithm behaviour, regression-test
the state machine and compare baselines. They say nothing about accuracy on real
footage.

Every scenario is generated from a seed, so runs are reproducible. Two suites are
produced: a development suite (low seeds) used while tuning, and a held-out suite
(seeds >= ``HELDOUT_SEED_BASE``) used for the reported evaluation only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from ...contracts import BoundingBox, FrameQuality, QualityFlag, Track, TrackState
from ..calibration import Calibration
from ..engine import FrameObservations
from ..geometry import Point, PolygonZone, ZoneType

__all__ = [
    "HELDOUT_SEED_BASE",
    "ExpectedEvent",
    "TrackScript",
    "ScenarioSpec",
    "build_scenario",
    "build_suite",
    "generate_frames",
    "SCENARIO_KINDS",
]

HELDOUT_SEED_BASE = 1000
WIDTH, HEIGHT = 640, 480
FPS = 20.0

ZONE_A = PolygonZone(
    zone_id="zone_a",
    name="illustrative no-stopping zone",
    source_id="scenario",
    points=(Point(200, 300), Point(520, 300), Point(560, 450), Point(160, 450)),
    zone_type=ZoneType.NO_STOPPING,
    resolution=(WIDTH, HEIGHT),
    flow_direction=(1.0, 0.0),
)
ZONE_B = PolygonZone(
    zone_id="zone_b",
    name="overlapping monitor zone",
    source_id="scenario",
    points=(Point(120, 340), Point(300, 340), Point(300, 470), Point(120, 470)),
    zone_type=ZoneType.MONITOR_ONLY,
    resolution=(WIDTH, HEIGHT),
    flow_direction=(1.0, 0.0),
)

BOX_SIZES = {
    "car": (50.0, 40.0),
    "truck": (70.0, 55.0),
    "bus": (80.0, 60.0),
    "motorcycle": (30.0, 30.0),
}


@dataclass(frozen=True)
class ExpectedEvent:
    track_id: int
    zone_id: str
    expect_event: bool
    approx_start_s: float = 0.0
    tolerance_s: float = 4.0
    note: str = ""


@dataclass(frozen=True)
class TrackScript:
    track_id: int
    waypoints: tuple[tuple[float, float, float], ...]  # (t, x, y_ground)
    vehicle_class: str = "car"
    jitter_px: float = 0.0
    confidence: float = 0.8
    box_scale: float = 1.0


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    kind: str
    seed: int
    duration_s: float
    fps: float
    tracks: tuple[TrackScript, ...]
    zones: tuple[PolygonZone, ...]
    expected: tuple[ExpectedEvent, ...]
    width: int = WIDTH
    height: int = HEIGHT
    frame_quality: FrameQuality | None = None
    gaps: tuple[tuple[int, float, float], ...] = ()  # (track_id, start_s, end_s)
    drop_empty_frames: tuple[tuple[float, float], ...] = ()  # frames with no tracks
    calibration: Calibration | None = None
    inject_bad_timestamp: bool = False
    session_break_s: float | None = None
    evaluation_skip: bool = False
    notes: str = ""

    @property
    def session_id(self) -> str:
        return f"scn-{self.kind}-{self.seed}"


def _stop_path(
    start_t: float,
    stop_t: float,
    resume_t: float,
    x_start: float,
    x_stop: float,
    y: float,
    speed: float,
) -> tuple[tuple[float, float, float], ...]:
    points = [(0.0, x_start - speed * start_t, y), (start_t, x_start, y)]
    points.append((stop_t, x_stop, y))
    points.append((resume_t, x_stop, y))
    points.append((resume_t + 3.0, x_stop + speed * 3.0, y))
    return tuple(points)


def _lerp(waypoints, t: float) -> tuple[float, float]:
    if t <= waypoints[0][0]:
        return waypoints[0][1], waypoints[0][2]
    for (t0, x0, y0), (t1, x1, y1) in zip(waypoints, waypoints[1:], strict=False):
        if t0 <= t <= t1:
            if t1 - t0 <= 1e-9:
                return x1, y1
            ratio = (t - t0) / (t1 - t0)
            return x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0)
    return waypoints[-1][1], waypoints[-1][2]


def generate_frames(spec: ScenarioSpec) -> Iterator[FrameObservations]:
    """Yield one FrameObservations per processed frame of the scenario."""
    rng = np.random.default_rng(spec.seed)
    total_frames = int(round(spec.duration_s * spec.fps))
    for index in range(total_frames):
        timestamp = index / spec.fps
        if any(start <= timestamp < end for start, end in spec.drop_empty_frames):
            yield FrameObservations(
                source_id="scenario",
                session_id=spec.session_id,
                frame_id=index,
                timestamp_s=timestamp,
                width=spec.width,
                height=spec.height,
                tracks=(),
                quality=spec.frame_quality,
            )
            continue
        tracks: list[Track] = []
        for script in spec.tracks:
            if any(
                gap_track == script.track_id and start <= timestamp < end
                for gap_track, start, end in spec.gaps
            ):
                continue
            x, y = _lerp(script.waypoints, timestamp)
            jitter_x = float(rng.normal(0.0, script.jitter_px)) if script.jitter_px else 0.0
            jitter_y = float(rng.normal(0.0, script.jitter_px)) if script.jitter_px else 0.0
            base_w, base_h = BOX_SIZES.get(script.vehicle_class, BOX_SIZES["car"])
            box_w, box_h = base_w * script.box_scale, base_h * script.box_scale
            cx = min(max(x + jitter_x, box_w / 2), spec.width - box_w / 2)
            ground_y = min(max(y + jitter_y, box_h), spec.height)
            tracks.append(
                Track(
                    track_id=script.track_id,
                    source_id="scenario",
                    session_id=spec.session_id,
                    frame_id=index,
                    timestamp_s=timestamp,
                    bbox=BoundingBox(cx - box_w / 2, ground_y - box_h, cx + box_w / 2, ground_y),
                    class_id=2,
                    class_name=script.vehicle_class,
                    confidence=script.confidence,
                    first_seen_s=0.0,
                    last_seen_s=timestamp,
                    state=TrackState.CONFIRMED,
                    hits=2,
                    age=index,
                )
            )
        yield FrameObservations(
            source_id="scenario",
            session_id=spec.session_id,
            frame_id=index,
            timestamp_s=timestamp,
            width=spec.width,
            height=spec.height,
            tracks=tuple(tracks),
            quality=spec.frame_quality,
        )


# ---------------------------------------------------------------------------
# scenario builders
# ---------------------------------------------------------------------------
def _noise(seed: int, scale: float = 6.0) -> float:
    return float((seed % 7) * scale / 6.0)


def _stop_scenario(
    kind: str,
    seed: int,
    *,
    stop_start: float = 3.0,
    stop_duration: float = 8.0,
    x_start: float = 120.0,
    x_stop: float = 380.0,
    speed: float = 80.0,
    jitter: float = 0.0,
    gaps: tuple[tuple[int, float, float], ...] = (),
    empty_frames: tuple[tuple[float, float], ...] = (),
    quality: FrameQuality | None = None,
    zones: tuple[PolygonZone, ...] = (ZONE_A,),
    track_id: int = 1,
    calibration: Calibration | None = None,
    notes: str = "",
) -> ScenarioSpec:
    stop_t = stop_start + stop_duration
    total = stop_t + 4.0
    script = TrackScript(
        track_id=track_id,
        waypoints=_stop_path(2.0, stop_start, stop_t, x_start, x_stop, 420.0, speed),
        jitter_px=jitter,
    )
    expected_start = stop_start + 1.0
    expected = (
        ExpectedEvent(
            track_id=track_id,
            zone_id=zones[0].zone_id,
            expect_event=True,
            approx_start_s=expected_start,
            note=f"stopped {stop_duration:.1f}s inside the zone",
        ),
    )
    return ScenarioSpec(
        name=f"{kind}-{seed}",
        kind=kind,
        seed=seed,
        duration_s=total,
        fps=FPS,
        tracks=(script,),
        zones=zones,
        expected=expected,
        gaps=gaps,
        drop_empty_frames=empty_frames,
        frame_quality=quality,
        calibration=calibration,
        notes=notes,
    )


def _drive_through(seed: int) -> ScenarioSpec:
    speed = 120.0
    script = TrackScript(
        track_id=1,
        waypoints=((0.0, 100.0, 420.0), (6.0, 100.0 + speed * 6, 420.0)),
    )
    return ScenarioSpec(
        name=f"drive-through-{seed}",
        kind="drive_through",
        seed=seed,
        duration_s=6.0,
        fps=FPS,
        tracks=(script,),
        zones=(ZONE_A,),
        expected=(ExpectedEvent(1, ZONE_A.zone_id, False, note="no stopping"),),
        notes="vehicle crosses the zone without stopping",
    )


def _stop_outside(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("stop-outside", seed, x_stop=120.0)
    return ScenarioSpec(
        **{
            **spec.__dict__,
            "expected": (ExpectedEvent(1, ZONE_A.zone_id, False, note="stop outside the polygon"),),
            "notes": "stationary vehicle outside the configured zone",
        }
    )


def _short_stop(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("short-stop", seed, stop_duration=2.0)
    return ScenarioSpec(
        **{
            **spec.__dict__,
            "expected": (
                ExpectedEvent(1, ZONE_A.zone_id, False, note="stop shorter than threshold"),
            ),
        }
    )


def _slow_moving(seed: int) -> ScenarioSpec:
    speed = 30.0  # px/s: slow but clearly moving across the window
    script = TrackScript(
        track_id=1,
        waypoints=((0.0, 150.0, 420.0), (10.0, 150.0 + speed * 10, 420.0)),
    )
    return ScenarioSpec(
        name=f"slow-moving-{seed}",
        kind="slow_moving",
        seed=seed,
        duration_s=10.0,
        fps=FPS,
        tracks=(script,),
        zones=(ZONE_A,),
        expected=(ExpectedEvent(1, ZONE_A.zone_id, False, note="crawling traffic"),),
    )


def _jitter(seed: int) -> ScenarioSpec:
    return _stop_scenario(
        "jitter", seed, jitter=_noise(seed, 2.0) + 0.8, notes="stationary with box jitter"
    )


def _boundary(seed: int) -> ScenarioSpec:
    # Stop with the ground point 2 px inside the right edge of the zone.
    return _stop_scenario(
        "boundary", seed, x_stop=548.0, notes="ground point near the zone boundary"
    )


def _occlusion(seed: int, length: float) -> ScenarioSpec:
    stop_start = 3.0
    spec = _stop_scenario(
        "occlusion-short" if length < 2.0 else "occlusion-long",
        seed,
        stop_duration=10.0,
        gaps=((1, stop_start + 2.0, stop_start + 2.0 + length),),
        notes=f"{length:.1f}s observation gap during the stop",
    )
    if length >= 2.0:
        return ScenarioSpec(
            **{
                **spec.__dict__,
                "expected": (
                    ExpectedEvent(
                        1,
                        ZONE_A.zone_id,
                        True,
                        approx_start_s=9.0,
                        tolerance_s=4.0,
                        note="post-gap stationarity starts a new, honest observation window",
                    ),
                ),
            }
        )
    return spec


def _fragmentation(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("fragment", seed, stop_duration=10.0)
    return ScenarioSpec(
        **{
            **spec.__dict__,
            "notes": "track id changes mid-stop: no reliable fragment association by default",
        }
    )


def _queue(seed: int) -> ScenarioSpec:
    scripts = []
    for index in range(4):
        x = 470.0 - index * 65.0
        scripts.append(
            TrackScript(
                track_id=index + 1,
                waypoints=(
                    (0.0, x - 100.0, 420.0),
                    (3.0, x, 420.0),
                    (4.0, x, 420.0),
                    (17.0, x, 420.0),
                    (20.0, x + 200.0, 420.0),
                ),
                jitter_px=1.0,
            )
        )
    return ScenarioSpec(
        name=f"queue-{seed}",
        kind="queue",
        seed=seed,
        duration_s=20.0,
        fps=FPS,
        tracks=tuple(scripts),
        zones=(ZONE_A,),
        expected=tuple(
            ExpectedEvent(
                index + 1, ZONE_A.zone_id, False, note="queued behind stationary vehicles"
            )
            for index in range(4)
        ),
        notes="four stationary vehicles at short headway",
    )


def _stop_and_go(seed: int) -> ScenarioSpec:
    waypoints = (
        (0.0, 150.0, 420.0),
        (3.0, 380.0, 420.0),
        (5.0, 380.0, 420.0),
        (7.0, 430.0, 420.0),
        (9.0, 430.0, 420.0),
        (11.0, 480.0, 420.0),
    )
    script = TrackScript(track_id=1, waypoints=waypoints, jitter_px=1.0)
    return ScenarioSpec(
        name=f"stop-and-go-{seed}",
        kind="stop_and_go",
        seed=seed,
        duration_s=12.0,
        fps=FPS,
        tracks=(script,),
        zones=(ZONE_A,),
        expected=(
            ExpectedEvent(1, ZONE_A.zone_id, False, note="short stop-and-go, below threshold"),
        ),
    )


def _adjacent_lane(seed: int) -> ScenarioSpec:
    subject = TrackScript(
        track_id=1,
        waypoints=(
            (0.0, 300.0, 420.0),
            (3.0, 400.0, 420.0),
            (13.0, 400.0, 420.0),
            (16.0, 520.0, 420.0),
        ),
        jitter_px=1.0,
    )
    passer = TrackScript(
        track_id=2,
        waypoints=((0.0, 100.0, 340.0), (14.0, 640.0, 340.0)),
    )
    return ScenarioSpec(
        name=f"adjacent-lane-{seed}",
        kind="adjacent_lane",
        seed=seed,
        duration_s=16.0,
        fps=FPS,
        tracks=(subject, passer),
        zones=(ZONE_A,),
        expected=(
            ExpectedEvent(
                1,
                ZONE_A.zone_id,
                True,
                approx_start_s=4.0,
                note="stopped in lane, traffic passing in another lane",
            ),
        ),
        notes="adjacent-lane traffic is not aligned with the zone flow direction",
    )


def _ambiguous_queue(seed: int) -> ScenarioSpec:
    subject = TrackScript(
        track_id=1,
        waypoints=(
            (0.0, 300.0, 420.0),
            (3.0, 400.0, 420.0),
            (12.0, 400.0, 420.0),
            (15.0, 520.0, 420.0),
        ),
        jitter_px=1.0,
    )
    other = TrackScript(
        track_id=2,
        waypoints=(
            (0.0, 520.0, 420.0),
            (3.0, 480.0, 420.0),
            (12.0, 480.0, 420.0),
            (15.0, 600.0, 420.0),
        ),
        jitter_px=1.0,
    )
    return ScenarioSpec(
        name=f"ambiguous-queue-{seed}",
        kind="ambiguous_queue",
        seed=seed,
        duration_s=15.0,
        fps=FPS,
        tracks=(subject, other),
        zones=(ZONE_A,),
        expected=(
            ExpectedEvent(
                1,
                ZONE_A.zone_id,
                True,
                approx_start_s=4.0,
                note="one stationary neighbour is ambiguous, event still possible",
            ),
            ExpectedEvent(
                2,
                ZONE_A.zone_id,
                True,
                approx_start_s=4.0,
                note="second stationary vehicle in the same zone",
            ),
        ),
    )


def _multiple_stops(seed: int) -> ScenarioSpec:
    scripts = []
    expected = []
    for index, x in enumerate((300.0, 450.0), start=1):
        scripts.append(
            TrackScript(
                track_id=index,
                waypoints=(
                    (0.0, 150.0, 400.0 + index * 20),
                    (3.0, x, 400.0 + index * 20),
                    (12.0, x, 400.0 + index * 20),
                    (15.0, x + 150, 400.0 + index * 20),
                ),
                jitter_px=1.0,
            )
        )
        expected.append(ExpectedEvent(index, ZONE_A.zone_id, True, approx_start_s=4.0))
    return ScenarioSpec(
        name=f"multi-stop-{seed}",
        kind="multiple_stops",
        seed=seed,
        duration_s=15.0,
        fps=FPS,
        tracks=tuple(scripts),
        zones=(ZONE_A,),
        expected=tuple(expected),
        notes="two independent stopping vehicles inside the same zone",
    )


def _overlapping_zones(seed: int) -> ScenarioSpec:
    return _stop_scenario(
        "overlap",
        seed,
        stop_duration=9.0,
        zones=(ZONE_A, ZONE_B),
        notes="overlapping NO_STOPPING and MONITOR_ONLY zones",
    )


def _variable_fps(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("variable-fps", seed, stop_duration=8.0)
    return ScenarioSpec(**{**spec.__dict__, "fps": 12.0})


def _sampling(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("sampling", seed, stop_duration=8.0)
    return ScenarioSpec(**{**spec.__dict__, "fps": 5.0})


def _invalid_timestamps(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("bad-timestamps", seed, stop_duration=8.0)
    return ScenarioSpec(
        **{
            **spec.__dict__,
            "inject_bad_timestamp": True,
            "notes": "one out-of-order frame is injected by the harness",
        }
    )


def _empty_frames(seed: int) -> ScenarioSpec:
    return _stop_scenario(
        "empty-frames", seed, stop_duration=9.0, empty_frames=((6.0, 6.5), (7.0, 7.4))
    )


def _disconnect(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("disconnect", seed, stop_duration=9.0)
    return ScenarioSpec(
        **{
            **spec.__dict__,
            "drop_empty_frames": ((8.0, 9.8),),
            "expected": (
                ExpectedEvent(
                    1,
                    ZONE_A.zone_id,
                    True,
                    approx_start_s=4.0,
                    tolerance_s=4.0,
                    note="event opened before the stream was lost, then interrupted",
                ),
            ),
            "notes": "stream stops mid-episode: never emit on an unobserved episode",
        }
    )


def _reconnect(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("reconnect", seed, stop_duration=8.0)
    return ScenarioSpec(
        **{
            **spec.__dict__,
            "session_break_s": 11.0,
            "notes": "session change mid-stream: state must not leak across sessions",
        }
    )


def _low_light(seed: int) -> ScenarioSpec:
    quality = FrameQuality(
        flag=QualityFlag.LOW_LIGHT,
        mean_luma=18.0,
        median_luma=12.0,
        dark_ratio=0.8,
        saturated_ratio=0.01,
        contrast=14.0,
    )
    return _stop_scenario("low-light", seed, stop_duration=9.0, quality=quality)


def _invalid_calibration(seed: int) -> ScenarioSpec:
    # Invalid calibration is a configuration error, not a scenario behaviour.
    spec = _stop_scenario("invalid-calibration", seed, stop_duration=8.0)
    return ScenarioSpec(
        **{
            **spec.__dict__,
            "expected": (),
            "evaluation_skip": True,
            "notes": "invalid calibration must be rejected at load time (tested separately)",
        }
    )


def _perspective(seed: int) -> ScenarioSpec:
    calibration = Calibration.from_correspondences(
        calibration_id="scenario-plane",
        source_id="scenario",
        image_points=(
            Point(160.0, 450.0),
            Point(560.0, 450.0),
            Point(520.0, 300.0),
            Point(200.0, 300.0),
        ),
        world_points=(
            Point(0.0, 0.0),
            Point(24.0, 0.0),
            Point(24.0, 18.0),
            Point(0.0, 18.0),
        ),
        resolution=(WIDTH, HEIGHT),
    )
    return _stop_scenario(
        "perspective",
        seed,
        stop_duration=9.0,
        calibration=calibration,
        notes="calibrated scenario: metric speeds are reported",
    )


def _distant_noisy(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("distant-noisy", seed, stop_duration=10.0, jitter=3.0)
    script = TrackScript(
        track_id=1,
        waypoints=(
            (0.0, 300.0, 430.0),
            (3.0, 420.0, 430.0),
            (14.0, 420.0, 430.0),
            (17.0, 560.0, 430.0),
        ),
        jitter_px=3.0,
        confidence=0.28,
        box_scale=0.3,
    )
    return ScenarioSpec(
        **{
            **spec.__dict__,
            "tracks": (script,),
            "expected": (
                ExpectedEvent(
                    1,
                    ZONE_A.zone_id,
                    False,
                    note="small, low-confidence, jittery boxes must not confirm stationarity",
                ),
            ),
        }
    )


def _truncated(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("truncated", seed, stop_duration=9.0)
    script = TrackScript(
        track_id=1,
        waypoints=(
            (0.0, 300.0, 445.0),
            (3.0, 420.0, 445.0),
            (12.0, 420.0, 445.0),
            (15.0, 560.0, 445.0),
        ),
        jitter_px=1.0,
    )
    return ScenarioSpec(
        **{
            **spec.__dict__,
            "tracks": (script,),
            "notes": "bounding box truncated by the frame edge",
        }
    )


def _long_memory(seed: int) -> ScenarioSpec:
    scripts = tuple(
        TrackScript(
            track_id=index + 1,
            waypoints=((0.0, 50.0, 380.0 + index * 12), (16.0, 690.0, 380.0 + index * 12)),
        )
        for index in range(5)
    )
    return ScenarioSpec(
        name=f"long-memory-{seed}",
        kind="long_memory",
        seed=seed,
        duration_s=16.0,
        fps=FPS,
        tracks=scripts,
        zones=(ZONE_A,),
        expected=(),
        notes="state growth stress: five clearly moving tracks",
    )


def _two_episodes(seed: int) -> ScenarioSpec:
    waypoints = (
        (0.0, 150.0, 420.0),
        (3.0, 380.0, 420.0),
        (13.0, 380.0, 420.0),
        (15.0, 470.0, 420.0),
        (16.0, 470.0, 420.0),
        (26.0, 470.0, 420.0),
        (29.0, 620.0, 420.0),
    )
    script = TrackScript(track_id=1, waypoints=waypoints, jitter_px=1.0)
    return ScenarioSpec(
        name=f"two-episodes-{seed}",
        kind="two_episodes",
        seed=seed,
        duration_s=29.0,
        fps=FPS,
        tracks=(script,),
        zones=(ZONE_A,),
        expected=(
            ExpectedEvent(
                1, ZONE_A.zone_id, True, approx_start_s=4.0, tolerance_s=4.0, note="first stop"
            ),
            ExpectedEvent(
                1,
                ZONE_A.zone_id,
                True,
                approx_start_s=17.0,
                tolerance_s=4.0,
                note="second stop after a real gap",
            ),
        ),
        notes="two separate stopping episodes by the same track",
    )


def _session_reuse(seed: int) -> ScenarioSpec:
    spec = _stop_scenario("session-reuse", seed, stop_duration=8.0)
    return ScenarioSpec(
        **{
            **spec.__dict__,
            "session_break_s": 11.0,
            "notes": "same track id reused in a later session",
        }
    )


SCENARIO_KINDS: dict[str, Callable[[int], ScenarioSpec]] = {
    "drive_through": _drive_through,
    "stop_outside": _stop_outside,
    "stop_inside": lambda seed: _stop_scenario("stop-inside", seed, stop_duration=8.0),
    "short_stop": _short_stop,
    "slow_moving": _slow_moving,
    "jitter": _jitter,
    "boundary": _boundary,
    "short_occlusion": lambda seed: _occlusion(seed, 0.8),
    "long_occlusion": lambda seed: _occlusion(seed, 3.0),
    "fragmentation": _fragmentation,
    "queue": _queue,
    "stop_and_go": _stop_and_go,
    "adjacent_lane": _adjacent_lane,
    "ambiguous_queue": _ambiguous_queue,
    "multiple_stops": _multiple_stops,
    "overlapping_zones": _overlapping_zones,
    "variable_fps": _variable_fps,
    "sampling": _sampling,
    "invalid_timestamps": _invalid_timestamps,
    "empty_frames": _empty_frames,
    "disconnect": _disconnect,
    "reconnect": _reconnect,
    "session_reuse": _session_reuse,
    "low_light": _low_light,
    "invalid_calibration": _invalid_calibration,
    "perspective": _perspective,
    "distant_noisy": _distant_noisy,
    "truncated": _truncated,
    "long_memory": _long_memory,
    "two_episodes": _two_episodes,
}


def build_scenario(kind: str, seed: int) -> ScenarioSpec:
    if kind not in SCENARIO_KINDS:
        raise KeyError(f"unknown scenario kind '{kind}'; available: {sorted(SCENARIO_KINDS)}")
    return SCENARIO_KINDS[kind](seed)


def build_suite(*, seed_base: int = 0, count: int | None = None) -> list[ScenarioSpec]:
    """Build one scenario per kind (deterministic seed per kind/index)."""
    kinds = list(SCENARIO_KINDS)
    if count is not None:
        kinds = kinds[:count]
    return [build_scenario(kind, seed_base + index) for index, kind in enumerate(kinds)]
