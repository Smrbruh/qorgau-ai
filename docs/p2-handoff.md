# P2 handoff — Adaptive Spatio-Temporal Violation Detection Engine

This document tells the next engineer/agent **how to build P2 on top of P1** and
what the P1 outputs guarantee. Nothing described here is implemented in P1. Do not
add these algorithms to the P1 modules; create a new package
(`src/qorgau/intelligence/`) that consumes `Track` observations.

## 1. What P1 already gives you

Input to P2: a stream of confirmed `Track` observations, one record per vehicle per
processed frame (in memory) or per JSONL line (offline):

```json
{"frame_id":450,"source_id":"data/raw/clip.ogv","video_time_s":15.0,
 "track_id":40,"bbox":[381.0,214.4,414.0,244.0],"class_id":2,"class_name":"car",
 "confidence":0.77,"first_seen_s":12.9,"last_seen_s":15.0,
 "state":"confirmed","hits":38,"age":63}
```

Guarantees:

* `bbox` is absolute, clipped, original-frame pixels `[x1,y1,x2,y2]`.
* `video_time_s` is a video-timeline timestamp, not a frame counter. Use it (or
  differences of it) for every duration/speed computation.
* `track_id` is stable within a source session and **only** within it.
* `state == "confirmed"` already survived `min_hits` observations.
* Absences are meaningful: a track that is not observed in a frame is either
  temporarily undetected (it may reappear with the same id inside
  `max_lost_frames`) or expired.

You also get: source resolution/fps from `SourceMetadata`, and the sampling interval
from the run config. **Both** change the temporal density of observations.

## 2. What P1 deliberately does not give you

* No zones, no lane/road-marking geometry.
* No calibration, no metric scale.
* No speed, heading or stationary state.
* No violation labels; no legal verdict.
* No cross-camera identity.

## 3. Proposed interfaces (design only — not implemented)

```python
# src/qorgau/intelligence/geometry.py
@dataclass(frozen=True)
class Point:
    x: float
    y: float

@dataclass(frozen=True)
class PolygonZone:
    zone_id: str
    name: str
    source_id: str
    points: tuple[Point, ...]          # image coordinates, >= 3 points
    reference: str = "ground_contact"  # which point must be inside

    def contains(self, point: Point) -> bool: ...

# src/qorgau/intelligence/calibration.py
@dataclass(frozen=True)
class Calibration:
    source_id: str
    image_points: tuple[Point, ...]    # >= 4, non-collinear
    world_points: tuple[Point, ...]    # metres on the road plane
    homography: np.ndarray             # 3x3, computed from the points
    resolution: tuple[int, int]
    created_at: str

    def to_ground_plane(self, point: Point) -> Point: ...   # metres
    def ground_contact(self, bbox: BoundingBox) -> Point: ...  # e.g. bottom-centre
    def scale_error_m(self) -> float: ...                   # reprojection RMS

# src/qorgau/intelligence/motion.py
@dataclass(frozen=True)
class MotionSample:
    track_id: int
    timestamp_s: float
    position_m: Point
    displacement_m: float
    speed_mps: float

@dataclass
class TrackMotionState:
    track_id: int
    samples: deque[MotionSample]       # bounded window, e.g. 5 s
    stationary_since_s: float | None
    is_stationary: bool

# src/qorgau/intelligence/stationarity.py
@dataclass(frozen=True)
class StationaryConfig:
    window_s: float = 5.0
    displacement_threshold_m: float = 0.5   # customer-defined
    min_duration_s: float = 10.0            # customer-defined
    max_speed_mps: float = 0.3
    gap_tolerance_s: float = 1.5            # occlusion tolerance

# src/qorgau/intelligence/events.py
@dataclass(frozen=True)
class PotentialViolationEvent:
    event_id: str
    source_id: str
    zone_id: str
    track_id: int
    class_name: str
    start_s: float                 # first stationary sample inside the zone
    end_s: float | None            # still open when observed
    duration_s: float
    stationary_confidence: float   # 0..1, from sample count + displacement margin
    evidence: dict                 # bbox history refs, timestamps, calibration id
    status: str = "pending_review" # pending_review | accepted | rejected | inconclusive
    # NOTE: never "violation_confirmed" without a human decision.
```

```python
# src/qorgau/intelligence/engine.py
class ViolationEngine:
    """Consumes Track observations; emits potential events. Never fines anyone."""

    def __init__(self, config: EngineConfig, zones: list[PolygonZone],
                 calibrations: dict[str, Calibration]) -> None: ...

    def observe(self, track: Track, frame_meta: SourceMetadata) -> list[PotentialViolationEvent]:
        """Feed one observation; returns new/updated potential events."""

    def close_track(self, track_id: int) -> PotentialViolationEvent | None: ...
```

Configuration sketch (`configs/zones.example.yaml` — to be added in P2):

```yaml
cameras:
  zhezkazgan_yellow_line_01:
    source: "rtsp://<authorized-endpoint>"
    resolution: [1920, 1080]
    calibration:
      image_points: [[420, 880], [1500, 880], [1600, 520], [320, 520]]
      world_points: [[0, 0], [24, 0], [24, 18], [0, 18]]   # metres
    zones:
      - id: yellow_line_stop
        name: "Yellow line - no stopping"
        reference: ground_contact
        points: [[400, 900], [1520, 900], [1560, 700], [380, 700]]
```

## 4. Algorithm outline

1. **Ground contact.** For each observation, take the bottom-centre of the box
   (`((x1+x2)/2, y2)`) as the contact point with the road plane. Do not use the box
   centre: it moves vertically with vehicle size and camera pitch.
2. **Zone membership.** Test the contact point against each polygon (ray casting or
   winding number). Record entry/exit times from `video_time_s`.
3. **Metric projection.** Map the contact point through the homography to metres.
   Guard against points behind the horizon (denominator <= 0).
4. **Motion samples.** Keep a bounded deque per track of `(timestamp_s,
   position_m)`. Speed from consecutive samples with a minimum time delta:
   `speed = ||Δp|| / Δt`. Reject samples with `Δt <= 0`.
5. **Stationarity.** A track is stationary when, inside a rolling window
   `window_s`, the max displacement from its median position is below
   `displacement_threshold_m` **and** the mean speed is below `max_speed_mps`.
   Use the median, not the first sample, to resist detection jitter.
6. **Hysteresis.** Require `min_duration_s` of continuous stationarity *inside* the
   zone before emitting a potential event. Exit requires the vehicle to move beyond
   a larger release threshold (Schmitt trigger) so a jittering box cannot flicker
   events on and off.
7. **Occlusion tolerance.** If a track is missing for less than `gap_tolerance_s`,
   interpolate the position linearly and keep the stationary timer running; if the
   gap is longer, mark the event `inconclusive` rather than guessing.
8. **Queue handling.** Vehicles in a queue are stationary *and* have a short
   headway to the vehicle ahead. Emit a queue candidate, not a parking event:
   require either (a) no leader within `queue_headway_m`, or (b) zone semantics that
   forbid stopping even in a queue. This distinction must be confirmed with the
   customer (D-06); do not invent a threshold in isolation.
9. **Event lifecycle.** Open on threshold crossing, update while observed, close on
   movement or track expiration. Persist evidence references, never a verdict.
10. **Human review.** Every event starts `pending_review`. Accept/reject actions are
    recorded with a reviewer id and timestamp. No fine, no notification, no
    automatic export to enforcement systems.

## 5. Data and evaluation requirements (blocking)

P2 cannot be evaluated without:

* Authorized footage of the actual yellow-line zone (D-02).
* Camera mounting height, tilt, and at least 4 measurable ground points (D-03).
* The legal definition of a prohibited stop and its duration (D-06).
* A ground-truth annotation protocol for events (start/end, zone, vehicle), agreed
  with the customer, and ideally two annotators for a small sample.

Report event precision/recall **only** against that annotated set, with the
annotation protocol, sample size and confidence intervals documented. Do not report
MOTA/HOTA/IDF1 for vehicle detection unless tracking ground truth exists.

## 6. Pitfalls found in P1 that P2 must respect

| Pitfall | Consequence | Rule |
| --- | --- | --- |
| Using frame counts as time | Wrong durations, especially with sampling or VFR | Always `video_time_s` |
| `sample_interval > 1` | Observation gaps grow; lost-track window is in processed frames | Read `pipeline.sample_interval` and scale thresholds in seconds |
| Track ids are session-scoped | Id reuse across runs/sources | Key all state by `(source_id, session, track_id)` |
| Lost tracks disappear from output | Naive logic sees "teleport" | Use `last_seen_s` and `max_lost_frames`; treat gaps explicitly |
| Small/distant boxes are noisy | Ground contact jumps | Require a minimum box height (e.g. 25 px) before using a sample; smooth positions |
| Night/day detector performance differs | Stationary detection degrades | Monitor detection rate per zone; flag degraded operation instead of emitting events |
| Low confidence detections are suppressed | Vehicle may vanish while parked | Track `confidence`; if a parked vehicle's track expires, close as `inconclusive` |

## 7. Suggested file layout for P2

```
src/qorgau/intelligence/
  __init__.py
  geometry.py        # Point, PolygonZone, membership
  calibration.py     # homography, ground contact, reprojection error
  motion.py          # per-track metric motion samples
  stationarity.py    # windowed stationary state + hysteresis
  queue.py           # leader/headway logic
  engine.py          # ViolationEngine orchestration
  events.py          # PotentialViolationEvent + local serialisation
  review.py          # human review queue (local)
tests/intelligence/  # deterministic trajectory fixtures with synthetic zones
docs/decisions/      # ADRs for zone model, calibration, thresholds
```

Do not modify the P1 detector/tracker contracts; P2 consumes them.

## 8. Acceptance criteria for P2

- [ ] Zone membership and calibration have unit tests with known synthetic geometry
      (homography round-trip error < 0.01 m).
- [ ] A vehicle that stops inside the zone for the configured duration produces
      exactly one event; a vehicle that drives through produces none.
- [ ] A short occlusion (< `gap_tolerance_s`) does not split one event into two.
- [ ] A queue at a red light does not produce parking events (or produces a distinct
      queue event type, per customer decision).
- [ ] Every event is `pending_review`; no code path creates a fine or a verdict.
- [ ] Event precision/recall reported on authorized, annotated footage with the
      protocol documented; otherwise the evaluation is explicitly `BLOCKED`.
