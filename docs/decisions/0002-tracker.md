# ADR 0002 — Tracker selection: ByteTrack (in-repo implementation)

* Status: accepted
* Date: 2026-11-30
* Related: `docs/research.md` §3, `src/qorgau/vision/tracker.py`

## Context

P2 needs per-vehicle track histories with stable ids inside one camera, including
short detection gaps. The tracker must be CPU-cheap, license-compatible with a
government pilot, and must not introduce unnecessary biometric/re-identification
capability.

## Decision

Implement **ByteTrack** in-repo: constant-velocity Kalman filter over
`(cx, cy, aspect, height)`, high-score association to all live tracks with
score-fused IoU distance, then a second pass that lets low-score detections keep
confirmed tracks alive, then tentative-track update, then new-track creation.

Two documented deviations from the reference code:

1. A track is emitted only after `min_hits` successful updates (suppresses
   single-frame false positives; the reference activates new tracks immediately).
2. Lost duration is counted in processed frames (`max_lost_frames`), so with
   `sample_interval = N` it corresponds to `N * max_lost_frames` video frames.

Assignment is solved by a compact exact Hungarian implementation in
`vision/assignment.py` (validated against brute force) instead of adding SciPy.

## Alternatives considered

| Alternative | Why rejected |
| --- | --- |
| SORT | GPL-3.0 — copyleft risk for a redistributed product. |
| BoT-SORT | Adds camera-motion compensation and optional ReID; no evidence of PTZ/moving cameras yet, and ReID doubles cost and privacy surface. |
| DeepSORT / ReID trackers | Appearance embeddings create re-identification capability and CPU cost we do not need. |
| Naive nearest-neighbour IoU | No motion model, poor under gaps; would be dishonest to label ByteTrack. |

## Consequences

* Positive: MIT-compatible, no new dependency, no appearance model, ~1.4 ms/frame,
  tested lifecycle (creation, confirmation, gap tolerance, expiry, reset, class
  gating, empty frames).
* Negative: fixed-camera assumption (no global motion compensation); ids can switch
  when vehicles fully occlude each other for longer than the lost window. P2 must
  tolerate that rather than assume perfect identity.
* Reversibility: high — `Tracker` protocol; a BoT-SORT implementation can be added
  behind the same contract once camera specs are known.
