"""Independent synthetic scenes with latent road motion and a perspective camera."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...contracts import BoundingBox, Track, TrackState
from ..calibration import Calibration
from ..engine import FrameObservations
from ..geometry import Point, PolygonZone, ZoneType

CASES = (
    "clean_stop",
    "noise",
    "irregular_fps",
    "missing",
    "occlusion",
    "fragmentation",
    "slow_motion",
    "boundary",
    "queue",
    "calibration_error",
    "short_stop",
    "combined",
)
CONTEXT_CASES = (*CASES, "parked_neighbors", "queue_stop_go")
RESOLUTION = (960, 640)
SOURCE = "synthetic-road"


@dataclass(frozen=True, slots=True)
class Truth:
    physical_id: int
    zone_id: str
    onset_s: float
    end_s: float


@dataclass(frozen=True, slots=True)
class StressScene:
    case: str
    seed: int
    frames: tuple[FrameObservations, ...]
    zone: PolygonZone
    truth: tuple[Truth, ...]
    identities: dict[int, int]
    calibration: Calibration | None
    clean_calibration: Calibration | None


def _project(world: np.ndarray, camera: np.ndarray) -> np.ndarray:
    homogeneous = world @ camera[:, :2].T + camera[:, 2]
    return homogeneous[..., :2] / homogeneous[..., 2, None]


def _brake_stop_depart(t: np.ndarray, start: float, hold: float, center: float) -> np.ndarray:
    before = np.maximum(start - t, 0.0)
    after = np.maximum(t - start - hold, 0.0)
    return center - 0.85 * before**2 + 0.78 * after**2


def build_stress_scene(case: str, seed: int) -> StressScene:
    """Build the same observation stream independently of engine policy or output."""
    if case not in CONTEXT_CASES:
        raise ValueError(f"unknown stress case {case!r}")
    rng = np.random.default_rng(seed)
    session = f"stress-{case}-{seed}"
    mean_rate = rng.uniform(7.0, 12.0)
    irregular = case in {"irregular_fps", "combined"}
    sigma = 0.72 if irregular else 0.17
    intervals = np.clip(rng.lognormal(-(sigma**2) / 2, sigma, 250) / mean_rate, 0.025, 0.55)
    times = np.r_[0.0, intervals.cumsum()]
    times = times[times < 12.5]
    camera = np.array(
        [
            [rng.uniform(24, 32), 3.4, 475.0],
            [rng.uniform(-2, 2), 33.0, 328.0],
            [rng.uniform(-0.004, 0.004), rng.uniform(0.016, 0.031), 1.0],
        ]
    )
    corners = np.array([[-9, 0], [9, 0], [9, 4], [-9, 4]])
    zone = PolygonZone(
        zone_id="curb",
        source_id=SOURCE,
        name="Illustrative curb segment",
        points=tuple(Point(*point) for point in _project(corners, camera)),
        zone_type=ZoneType.NO_STOPPING,
        resolution=RESOLUTION,
        flow_direction=(1.0, 0.0),
    )
    start = rng.uniform(1.4, 2.6)
    hold = rng.uniform(7.8, 8.6) if case == "fragmentation" else rng.uniform(5.1, 7.4)
    if case == "short_stop":
        hold = rng.uniform(0.8, 2.0)
    center = rng.uniform(-2.0, 1.0)
    approach = _brake_stop_depart(times, start, hold, center)
    if case == "slow_motion":
        approach = -3.8 + rng.uniform(0.24, 0.78) * times
    y = rng.uniform(-0.14, -0.03) if case == "boundary" else rng.uniform(0.9, 2.5)
    world_tracks = [np.column_stack((approach, np.full(times.size, y)))]
    if case in {"queue", "queue_stop_go"}:
        roll = 2.0 * np.clip((times - 5.0) / 0.85, 0.0, 1.0) if case == "queue_stop_go" else 0.0
        world_tracks = [
            np.column_stack(
                (_brake_stop_depart(times, start + delay, hold, x) + roll, np.full(times.size, 1.8))
            )
            for x, delay in ((-6.6, 0.3), (-2.25, 0.1), (2.25, 0.0), (6.6, -0.15))
        ]
    elif case == "parked_neighbors":
        y = 1.8
        world_tracks[0][:, 1] = y
        for offset in (-4.25, 4.25):
            world_tracks.append(
                np.column_stack((np.full(times.size, center + offset), np.full(times.size, y)))
            )
    # A moving adjacent-lane vehicle supplies independent background observations.
    world_tracks.append(np.column_stack((-14 + 2.65 * times, np.full(times.size, 5.1))))
    ground = np.stack([_project(path, camera) for path in world_tracks], axis=1)
    track_count = ground.shape[1]

    noisy = case in {"noise", "boundary", "combined"}
    drift_knots = np.linspace(0, 12.5, 14)
    drift = np.interp(times, drift_knots, rng.normal(0, 2.0 if noisy else 0.22, 14))
    jitter = rng.standard_t(4, size=ground.shape) * (1.9 if noisy else 0.32)
    ground += jitter + drift[:, None, None] * np.array([0.75, 1.0])
    probability = rng.uniform(0.18, 0.36) if case in {"missing", "combined"} else 0.025
    visible = rng.random(ground.shape[:2]) > probability
    if case in {"occlusion", "combined"}:
        beginning = start + rng.uniform(0.7, 3.0)
        ending = beginning + rng.uniform(0.65, 2.2)
        visible[:, 0] &= (times < beginning) | (times >= ending)
    change = start + rng.uniform(2.5, 4.9) if case in {"fragmentation", "combined"} else np.inf
    identities = {track: track for track in range(1, track_count + 1)}
    if np.isfinite(change):
        identities[101] = 1

    frames = []
    first_seen: dict[int, float] = {}
    hits: dict[int, int] = {}
    for frame_id, timestamp in enumerate(times.tolist()):
        tracks = []
        for actor in np.flatnonzero(visible[frame_id]):
            track_id = 101 if actor == 0 and timestamp >= change else int(actor) + 1
            x, row = ground[frame_id, actor]
            if not (30 <= x <= RESOLUTION[0] - 30 and 85 <= row < RESOLUTION[1]):
                continue
            first = first_seen.setdefault(track_id, timestamp)
            hits[track_id] = hits.get(track_id, 0) + 1
            scale = 1.0 + (row - 350.0) / 850.0
            tracks.append(
                Track(
                    track_id=track_id,
                    source_id=SOURCE,
                    session_id=session,
                    frame_id=frame_id,
                    timestamp_s=timestamp,
                    bbox=BoundingBox(x - 23 * scale, row - 37 * scale, x + 23 * scale, row),
                    class_id=2,
                    class_name="car",
                    confidence=0.86,
                    first_seen_s=first,
                    last_seen_s=timestamp,
                    state=TrackState.CONFIRMED,
                    hits=hits[track_id],
                    age=frame_id,
                )
            )
        frames.append(
            FrameObservations(SOURCE, session, frame_id, timestamp, *RESOLUTION, tuple(tracks))
        )

    calibration = clean_calibration = None
    if case in {"calibration_error", "combined"}:
        landmarks = np.array([[-9, -1], [9, -1], [9, 6], [-9, 6], [0, 2.5], [4, 4]])
        image_points = tuple(Point(*point) for point in _project(landmarks, camera))

        def fit(points: np.ndarray, version: str) -> Calibration:
            return Calibration.from_correspondences(
                calibration_id=f"synthetic-{version}",
                source_id=SOURCE,
                image_points=image_points,
                world_points=tuple(Point(*point) for point in points),
                resolution=RESOLUTION,
            )

        clean_calibration = fit(landmarks, "clean")
        perturbed = landmarks * rng.uniform(0.7, 1.3, 2) + rng.normal(0, 0.50, landmarks.shape)
        calibration = fit(perturbed, "perturbed")

    negative = case in {"queue", "queue_stop_go", "boundary", "slow_motion", "short_stop"}
    truth = () if negative else (Truth(1, zone.zone_id, start, start + hold),)
    if case == "parked_neighbors":
        truth += tuple(Truth(track_id, zone.zone_id, 0.0, 12.5) for track_id in (2, 3))
    return StressScene(
        case, seed, tuple(frames), zone, truth, identities, calibration, clean_calibration
    )
