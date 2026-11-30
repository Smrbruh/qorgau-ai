# P1.1 technical audit

Date: 2026-11-30 · Branch: `feat/p1-hardening-p2-intelligence` · Base: `origin/main` (`0574415`, P0/P1 merged)
Method: code inspection, targeted experiments on real footage, regression tests. Only
confirmed defects are listed; speculative "findings" were dropped.

## Summary

| ID | Severity | Area | Status |
| --- | --- | --- | --- |
| F1 | **HIGH** | Detector ↔ tracker integration | fixed |
| F2 | MEDIUM | Track lifetime vs sampling/FPS | fixed |
| F3 | MEDIUM | Session identity / id reuse | fixed |
| F4 | MEDIUM | Unbounded metric samples on long runs | fixed |
| F5 | MEDIUM | Kalman state could emit non-physical boxes | fixed |
| F6 | LOW | Quality assessment cost 12.4 ms/frame | fixed |
| F7 | LOW | Demo visualization crash (`lineStyle`) | fixed |
| F8 | LOW | Non-monotonic timestamps handled silently | fixed |
| F9 | LOW | No frame timeline → replay ambiguity | fixed |
| F10 | LOW | Night/low-light detection remains poor | **open**, mitigated |
| F11 | LOW | Third-party ONNX provenance | **accepted** (documented) |
| F12 | LOW | No hard decode-resolution cap | **accepted** (documented) |
| F13 | INFO | Camera/RTSP/preview unverified | **open** (no hardware) |

## F1 — HIGH — detector threshold silently disabled ByteTrack's second stage

* **File**: `src/qorgau/vision/detector.py::_postprocess`, `src/qorgau/config.py`
* **Evidence**: config shipped `model.confidence_threshold = 0.35` while
  `tracker.low_thresh = 0.1`. The detector discarded everything below 0.35, so the
  ByteTrack low-score association pass could never run. Measured on 200 frames of the
  validation clip at floor 0.1: **792 of 1639 detections (48.3 %, 3.96/frame)** fell in
  `[0.1, 0.35)` and were being thrown away.
* **Reproduction**: `python scripts/diagnose_conditions.py --source data/raw/gothenburg.ogv --frames 120`; inspect `detections_high_per_frame` vs `detections_per_frame`.
* **Impact**: avoidable id switches and track loss when the detector confidence dips
  (the exact failure mode ByteTrack is designed to survive).
* **Fix**: new validated `model.low_confidence_threshold` (default 0.1, must be
  ≤ `confidence_threshold`). The detector emits down to the low floor; the pipeline
  reports only observations at or above `confidence_threshold`; the tracker splits
  high/low as designed.
* **Regression tests**: `tests/integration/test_real_inference.py::test_low_confidence_threshold_widens_detector_output`, `tests/unit/test_config.py` (ordering validation), engine/tracker low-score tests.

## F2 — MEDIUM — track lifetime counted in processed frames

* **File**: `src/qorgau/vision/tracker.py`
* **Evidence**: `max_lost_frames = 30` is 1 s at 30 fps but 6 s at 5 fps, and with
  `sample_interval = 2` it doubles in wall time. The P1 report already flagged this as
  a limitation; it is an actual defect for a time-based task.
* **Fix**: optional `tracker.max_lost_seconds` (default 1.5 s in
  `configs/default.yaml`). Expiry uses the video-timestamp gap when set, falling back
  to the frame count otherwise.
* **Regression tests**: `test_tracker.py::TestTimeAwareExpiry` (20 frames in 0.4 s keeps
  the id; 2 frames across 0.6 s expires it).

## F3 — MEDIUM — no session identity, ids could be reused after reconnect

* **File**: `sources.py`, `contracts.py`, `tracker.py`, `intelligence/engine.py`
* **Evidence**: a reconnect reused the same source label; nothing distinguished runs.
  P2 keys state by session, so an unlabelled reconnect would have merged episodes.
* **Fix**: sources create a session id on every successful open (including reconnect);
  `FramePacket`/`Track` carry it; the tracker resets on session change; the engine
  closes the previous session's candidates as `INTERRUPTED/session_changed`.
* **Regression tests**: `test_tracker.py::TestSessionIdentity`,
  `test_intelligence_engine.py::TestSessionsAndTime::test_session_change_interrupts_previous_episode`.

## F4 — MEDIUM — latency samples grew without bound

* **File**: `src/qorgau/vision/metrics.py`
* **Evidence**: every stage kept a Python list for the whole run; a multi-hour stream
  would grow memory linearly (7 stages × frames × 8 bytes).
* **Fix**: bounded `deque` with `pipeline.metrics_max_samples` (default 20 000) and a
  `dropped_samples` counter; documented that long runs report a trailing window.
* **Regression tests**: `test_metrics.py::test_latency_samples_are_bounded_on_long_runs`, `test_collector_respects_the_sample_cap`.

## F5 — MEDIUM — Kalman state could leak non-physical boxes

* **File**: `src/qorgau/vision/tracker.py::_mean_to_bbox`
* **Evidence**: long occlusions can drive the filter to tiny/negative height or extreme
  aspect ratios; the old code clamped height only, and a NaN state propagated into
  boxes used for association.
* **Fix**: finite check plus clipped height `[1, 1e6]` and aspect `[0.02, 20]`;
  `predicted_bbox()` falls back to the last observed box if the state is not finite.
* **Regression tests**: covered by tracker lifecycle tests and the long-gap scenario.

## F6 — LOW — quality statistics cost 12.4 ms per frame

* **File**: `src/qorgau/vision/quality.py`
* **Evidence**: full-resolution luma percentiles measured 12.4 ms/frame on the N100
  (≈15 % of a 78 ms frame). That is a pointless tax for an illumination flag.
* **Fix**: statistics computed on a ≤120×120 decimated view; measured 2.7–2.8 ms/frame.
  Geometry (letterbox) is unaffected.
* **Regression tests**: `test_intelligence_motion.py::TestQualityAssessment` (flags and
  bounded scores), plus the pipeline benchmarks record `quality_ms`.

## F7 — LOW — annotated-video demo crashed

* **File**: `src/qorgau/vision/visualization.py::draw_zones`
* **Evidence**: `cv2.polylines(..., lineStyle=cv2.LINE_AA)` raised an OpenCV argument
  error on the installed 4.10 build. Found during the first integrated run.
* **Fix**: correct keyword `lineType`. Verified by generating the demo video.

## F8 — LOW — non-monotonic timestamps handled silently

* **File**: `tracker.py`, `intelligence/engine.py`
* **Evidence**: the media-time fallback could repeat or regress; the tracker clamped
  silently, the engine did nothing.
* **Fix**: tracker clamps and counts `timestamp_regressions`; the engine rejects
  out-of-order frames and counts them (`stats["timestamp_regressions"]`), logging a
  warning. Tests: `test_tracker.py::test_non_monotonic_timestamp_is_clamped_and_counted`,
  `test_intelligence_engine.py::test_out_of_order_timestamp_is_rejected`.

## F9 — LOW — replay could not distinguish empty frames from missing frames

* **Evidence**: P1 JSONL only contains frames with observations.
* **Fix**: pipeline writes `<tracks>.timeline.jsonl` (frame id, timestamp, session,
  resolution, observation count, quality). Replay uses it; without it absent frames are
  treated as unprocessed and documented as such.
* **Regression tests**: `test_intelligence_config.py::TestSerialization`.

## F10 — LOW (open) — night/low-light detection remains poor

Measured with `scripts/diagnose_conditions.py` (120 frames each, same detector):

| Clip | Conditions | Detections/frame @0.1 | High (≥0.35)/frame | Mean confidence |
| --- | --- | --- | --- | --- |
| Gothenburg | daytime | 7.78 | 3.53 | 0.365 |
| Avtocesta | night, headlights | 1.58 | 0.30 | 0.249 |
| Avtocesta + CLAHE | night | 2.26 | — | — |

CLAHE raises the count by ~43 % but the absolute level stays ~3.4× below daytime.
Night support is **not** solved. The quality flag (`LOW_LIGHT`) and the experimental
enhancement (default off) are the honest mitigation; P2 receives the flag and lowers
reliability.

## F11 — LOW (accepted) — ONNX provenance

The weights are an Apache-2.0 re-upload of Megvii's export; no official ONNX binary
exists. SHA-256 pins the artifact but cannot prove bit-equivalence to the `.pth`.
Re-export instructions are documented; a reproducible `scripts/export_yolox_onnx.py`
was **not** executed because a PyTorch+ONNX toolchain (~1 GB) was not justified on a
machine with 7.6 GB free disk. Residual risk R3 remains.

## F12 — LOW (accepted) — no decode-resolution cap

A crafted 32K file could allocate a large frame. Bounded queues and single-frame file
decoding limit the damage, but an explicit `max_resolution` check is deferred to P3.

## F13 — INFO — camera/RTSP/preview unverified

No camera or authorized stream was available. Implementation is unchanged from P1;
the paths remain untested on hardware.
