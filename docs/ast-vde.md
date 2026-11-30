# AST-VDE — Adaptive Spatio-Temporal Violation Detection Engine (P2)

Status: **implemented** (`src/qorgau/intelligence/`). This is engineering work, not a
scientific claim: no benchmark here shows superiority over published trackers or
violation detectors, because no annotated road dataset was available.

AST-VDE consumes P1 track observations and produces **potential events for human
review**. It never issues fines, never labels a legal violation and never treats a
missing detection as proof that a zone is clear.

## 1. Pipeline

```
Track observations (P1)
  → ground-contact point
  → polygon membership with hysteresis
  → optional homography to metres
  → robust motion window
  → stationarity hysteresis + gap accounting
  → queue / traffic context
  → occlusion handling
  → quality assessment
  → finite-state machine
  → explainable potential event
```

The engine is a modular monolith inside the same process. It is deterministic for a
given observation stream and policy.

## 2. Keying and identity

All state is keyed by `(source_id, session_id, track_id, zone_id)`. Sessions come
from P1; a reconnect starts a new session and the engine closes the previous
session's candidates as `INTERRUPTED` with reason `session_changed`. Track ids are
never treated as persistent vehicle identities.

## 3. Zones

`PolygonZone` validates at construction: at least three finite vertices, non-zero
area, no self-intersection. Membership is even-odd ray casting; the boundary counts
as inside. A spatial Schmitt trigger (`hysteresis_px`) delays exits, not entries, so
single-pixel jitter cannot flicker membership.

Zone types (`NO_STOPPING`, `NO_PARKING`, `MONITOR_ONLY`) are **operator policy
categories**, not verified road markings. `MONITOR_ONLY` never emits events. Zones
are bound to a source and resolution; a mismatched frame resolution is rejected
loudly.

## 4. Ground contact

`g = ((x1 + x2) / 2, y2)` is the approximated contact point with the road plane. It
is cheap and orientation-tolerant, but it is only an approximation:

| Situation | Effect | Mitigation in P2 |
| --- | --- | --- |
| Partial occlusion / truncated box | contact point drifts up/away | minimum box height gate, box flags |
| Strong camera tilt | contact point ≠ true tyre contact | homography calibration if available |
| Vehicle angled / turning | bottom edge is not the tyre line | quality flag; no metric claims uncalibrated |
| Detection jitter | contact point wobbles | median-drift motion estimator, hysteresis |
| Crossing the polygon edge | membership flicker | spatial hysteresis |

## 5. Motion estimation

A bounded per-track window (policy `motion_window_s`) stores `(timestamp, position)`.
Non-positive time deltas are rejected. Features:

* `net_speed` — straight-line displacement over window / span;
* `half_drift_speed` — median position of the first half vs the second half, divided
  by the median time gap (**primary motion signal**);
* `recent_speed` — last 0.3 s (diagnostic only);
* `displacement_from_median`, `displacement_first_last`, `path_length`,
  `straightness`, `speed_mad`, `coverage`, `sample_count`.

Why half-window drift: plain path length or instantaneous speed is dominated by box
jitter; a linear drift of the median cancels symmetric jitter while a creeping
vehicle still accumulates displacement. Path straightness was evaluated and rejected
as the primary signal because jitter makes an approaching vehicle look "curved".

## 6. Stationarity with hysteresis

States: `UNKNOWN → MOVING → STATIONARY_CANDIDATE → STATIONARY` (with returns).
Entry uses `stationary_speed_enter`; exit uses the larger `stationary_speed_exit`
(deadband). The window must be filled to 80 % before stationarity can be claimed, so
a slow vehicle is not called stationary during the first second of observation.

Duration accounting is explicit:

* **observed** duration accumulates only between two *observed* stationary samples;
* **unobserved** duration accumulates during gaps and never extends the timer;
* **elapsed** is the episode span from the first inside observation.

Coverage is scoped to the stationarity episode, not to the whole time the vehicle
spent in the zone, so a second stop after a long moving phase is still evaluable.

## 7. Context and queues

Neighbour evidence is collected within a unit-aware radius; longitudinal alignment
uses the configured flow direction (ahead **or** behind). A queue requires at least
`queue_min_neighbors` stationary neighbours at short headway. With queue exemption
(the default) a queued vehicle becomes `QUEUE_SUSPECTED` and produces **no** event.

No neighbours → `CONTEXT_UNKNOWN`, never "isolated stop". That distinction matters:
a missing detection is not an empty road.

## 8. Occlusion

Gaps are classified against `max_observation_gap_s` (tolerated, but the stationary
timer freezes and the estimate is marked degraded) and `max_gap_close_s` (episode
closed as `INTERRUPTED`). After a long gap the vehicle must re-earn stationarity in a
fresh window; pre-gap time is not silently added. Fragment association exists but is
**disabled by default**; ambiguity is never resolved by guessing and no appearance
features are used.

## 9. Quality-aware behaviour

Heuristic indicators in `[0, 1]`: `geometry_quality`, `observation_quality`,
`temporal_coverage`, `context_quality`, `overall`, plus flags (`low_confidence`,
`small_box`, `box_below_minimum`, `uncalibrated`, `near_zone_boundary`,
`frame_low_light`, `observation_gap`, `context_unknown`). They reduce reliability and
can block confirmation (mandatory gates). They are **not probabilities** of anything.

## 10. Finite-state machine

```
OUTSIDE_ZONE → INSIDE_MOVING → STOP_CANDIDATE → STATIONARY → POTENTIAL_EVENT → CLOSED
                                   │                │
                                   └──→ OBSERVATION_DEGRADED
                                                    └──→ QUEUE_SUSPECTED (no event)
```

Transitions are enumerated in `state.py`; an illegal transition raises. Re-entry
after a genuine movement gap creates a new episode and a new event id. A continuous
stop never produces a second event.

## 11. Explainable assessment

Mandatory gates decide emission: zone valid, resolution matches, enough observations,
stationary evidence, minimum *observed* duration, coverage, quality gates, valid
metric claims. Only after those pass is a score computed:

```
S = w_z·Z + w_s·M + w_t·D + w_q·Q − w_c·C − w_u·U
```

with all features in `[0, 1]`. The score is used for prioritisation and explanation,
never as the sole decision rule, and is never called a probability of guilt.

## 12. Events

`PotentialViolationEvent` (schema `1.0`) carries identity, timing, calibration mode,
motion summary, contextual state, quality summary, human-readable explanation,
evidence references, lifecycle and review status. Lifecycle is engine-owned
(`OPEN`/`CLOSED`/`INTERRUPTED`); review starts `PENDING_REVIEW` and can only change
through a human review operation (not implemented in P2, by design).

Event ids are deterministic: `sha256(source|session|track|zone|start_s)`.

## 13. Modes

| Mode | Requirements | Reported units |
| --- | --- | --- |
| Calibrated | ≥4 validated image↔world correspondences, resolution-bound | metres, m/s |
| Uncalibrated | none | pixels, px/s |

Metric quantities are never reported in uncalibrated mode; uncalibrated events carry
`geometry_quality ≤ 0.5` and the `uncalibrated` flag.

## 14. Live vs replay

* **Live**: pipeline → detector → tracker → engine, per frame.
* **Replay**: P1 tracks JSONL (+ timeline sidecar) → engine, no inference.

The timeline sidecar makes "observed empty frame" distinguishable from "frame not
processed". Without it, replay treats absent frames as unprocessed and says so.

## 15. Deliberate non-goals

No yellow-line recognition, no OCR/plates/faces, no cross-camera identity, no
enforcement workflow, no learned event classifier, no dashboard, no fine generation.
