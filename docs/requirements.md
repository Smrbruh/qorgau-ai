# Requirements — QORGAU AI (P0/P1)

This document separates **confirmed hackathon requirements** (from the case brief
and the mission constraints) from **engineering assumptions** we made to proceed.
Unknowns are listed as unknowns; nothing here pretends to know the camera
specifications, the judging rubric or the pilot hardware.

## 1. Confirmed requirements

### 1.1 Case (Yellow Line Guard)

* C1. Detect **potential prohibited vehicle stops and parking** in yellow-line road
  zones from surveillance video.
* C2. Run **autonomously** with local computer vision; no cloud AI dependency.
* C3. Be deployable in a real urban environment (target city: Zhezkazgan, Ulytau
  region).
* C4. Smart Parking is **out of scope**.
* C5. The system must not issue automatic fines or legal decisions.

### 1.2 Mission constraints (P0/P1)

* C6. All product inference local; no paid cloud AI; no mandatory external AI
  service at runtime.
* C7. Only free, openly available models with verified compatible licenses;
  weight and code licenses verified separately.
* C8. CPU-first, GPU optional.
* C9. Windows 11 and Linux; Python 3.11 baseline.
* C10. No training from scratch in P0/P1.
* C11. No fabricated benchmarks, no fake functionality presented as working.
* C12. No unauthorized camera access, no automatic fines, no unnecessary collection
  of faces/plates/personal data.
* C13. No private footage in the repository; no hardcoded secrets or credentials.
* C14. Product runtime works offline after initial install and model acquisition.

## 2. Functional requirements (P1)

| ID | Requirement | Status |
| --- | --- | --- |
| FR-01 | Ingest local video files (MP4/MKV/AVI/MOV/WebM/OGV as supported by the decoder) | implemented, verified |
| FR-02 | Ingest a USB camera by device index | implemented, **unverified** (no camera on the build machine) |
| FR-03 | Ingest RTSP/RTMP/HTTP streams **with explicit operator authorization** | implemented, **unverified** (no authorized endpoint) |
| FR-04 | Refuse network sources unless `--allow-network-stream` is passed | implemented, verified |
| FR-05 | Report video metadata: resolution, FPS, frame count, duration, live flag, timestamp origin | implemented, verified |
| FR-06 | Detect multiple video formats/codecs and fail with actionable errors for corrupt/unsupported input | implemented, verified |
| FR-07 | Load only SHA-256-verified model weights from the manifest; never download at runtime | implemented, verified |
| FR-08 | Run real YOLOX-Nano inference on CPU through ONNX Runtime | implemented, verified on real footage |
| FR-09 | Letterbox preprocessing, correct normalization, YOLOX decode, confidence filtering, per-class NMS, box restoration and clipping | implemented, verified |
| FR-10 | Filter to vehicle classes only (`car`, `motorcycle`, `bus`, `truck`) | implemented, verified |
| FR-11 | Multi-object tracking with ByteTrack-style two-stage association | implemented, verified |
| FR-12 | Track creation, update, lost/re-activation, expiration, configurable thresholds, reset | implemented, verified |
| FR-13 | Emit per-frame track observations (JSONL) with timestamps and stable per-source ids | implemented, verified |
| FR-14 | Optional annotated video output rendered from the processed frames | implemented, verified |
| FR-15 | Optional live preview (requires GUI OpenCV build) | implemented, **unverified** (headless wheel installed) |
| FR-16 | Headless operation by default; no window creation in server/benchmark mode | implemented, verified |
| FR-17 | Per-stage latency and throughput instrumentation, JSON export | implemented, verified |
| FR-18 | Reproducible benchmark command/script with warm-up exclusion | implemented, verified |
| FR-19 | CLI: `doctor`, `models`, `run`, `benchmark` | implemented, verified |
| FR-20 | Configuration file with validation and useful errors | implemented, verified |
| FR-21 | Graceful shutdown on Ctrl+C, closing writers and capture devices | implemented, verified |
| FR-22 | Bounded live buffering (drop-oldest) and bounded reconnect attempts | implemented, **unverified** (live paths) |

## 3. Non-functional requirements

| ID | Requirement | How it is addressed |
| --- | --- | --- |
| NFR-01 | Offline runtime | No network calls in the inference path; a test asserts inference works with `urllib.request.urlopen` forbidden. Weights acquired explicitly. |
| NFR-02 | CPU-first | ONNX Runtime CPU EP only; `device` accepts `cpu`/`auto`, and GPU providers are documented as future work rather than silently attempted. |
| NFR-03 | Windows 11 + Linux | Pure Python + cross-platform wheels; paths resolved via `pathlib`; CI matrix runs Ubuntu and Windows. |
| NFR-04 | Python 3.11 | `requires-python = ">=3.11"`; verified on 3.11.9. |
| NFR-05 | Reproducibility | Pinned dependency ranges, manifest-pinned weights with SHA-256, recorded benchmarks with hardware and sample counts. |
| NFR-06 | Testability | 100+ unit/integration tests, deterministic tracker fixtures, real-inference tests marked separately. |
| NFR-07 | Maintainability | Modular monolith, typed contracts, no placeholder modules, ADRs for every major choice. |
| NFR-08 | Predictable memory | Single frame in flight for files; bounded queue for live; streaming JSONL; measured peak RSS 100 MiB. |
| NFR-09 | Startup clarity | `doctor` reports environment, config, providers and weight integrity; missing weights produce an actionable error. |
| NFR-10 | Performance objective | Aim ≥10 processed FPS on suitable CPU hardware. **Measured 20.0 FPS** on the reference machine (4 cores, 416x416). |

## 4. Input and output contracts

### 4.1 Inputs

* Video source spec: a local path, a camera index (`"0"`), or an authorized
  network URL. Network sources are rejected without the explicit flag.
* Configuration: `configs/default.yaml` plus CLI overrides. Unknown keys and
  out-of-range values are rejected with a message naming the offending field.
* Model weights: `models/yolox_nano.onnx` matching `models/manifest.json`.

### 4.2 Outputs

* `tracks.jsonl`: one JSON object per confirmed track observation per processed
  frame. Required keys: `frame_id`, `source_id`, `video_time_s`, `track_id`,
  `bbox` `[x1,y1,x2,y2]` in original-frame pixels, `class_id`, `class_name`,
  `confidence`, `first_seen_s`, `last_seen_s`, `state`, `hits`, `age`.
* Annotated MP4: boxes + ids + class + confidence + HUD (FPS, active tracks,
  timestamp, source), written at `input_fps / sample_interval`.
* Metrics JSON: stage latencies (mean/median/p95/p99 when n≥100, min/max),
  processed FPS, input FPS, skipped/dropped frames, active/total tracks, peak RSS,
  CPU utilisation, plus hardware/model/runtime context in the benchmark file.
* Exit codes: `0` success, `1` handled error (config/model/source/pipeline),
  `130` keyboard interrupt.

### 4.3 Explicit non-outputs

* No violation labels, no fines, no plate/face data, no per-vehicle identity
  across cameras. P1 emits observations only.

## 5. Privacy requirements

| ID | Requirement | Implementation |
| --- | --- | --- |
| PR-01 | No deliberate face or plate recognition | Detector filter keeps only vehicle classes; no OCR, no face model, no crops saved |
| PR-02 | No re-identification embeddings | Tracker uses IoU/Kalman only |
| PR-03 | No telemetry, no analytics beacons | Zero network calls by default; verified by test |
| PR-04 | No cloud storage of footage | Annotated video written locally only |
| PR-05 | Redacted logging | RTSP/HTTP credentials masked in logs, errors, `source_id` and JSONL |
| PR-06 | Repository hygiene | No footage, no weights, no credentials committed |

## 6. Security boundaries

* **Trusted**: local OS account, repository contents, the model file after SHA-256
  verification, configuration authored by the operator.
* **Untrusted**: any video input (malformed containers, absurd resolutions),
  network stream payloads, camera metadata, anything on the wire.
* **Out of scope for P1**: multi-user auth, network services, dashboard access
  control — there is no server in P1, only a local CLI.
* The system never scans networks or enumerates cameras; opening a stream requires
  an explicit URL and an explicit authorization flag.

## 7. Assumptions (engineering, unconfirmed by organizer)

| ID | Assumption | Impact if wrong |
| --- | --- | --- |
| A-01 | Cameras are fixed (no pan/tilt/zoom) and reasonably stable | BoT-SORT with camera-motion compensation may be needed |
| A-02 | Yellow-line zone is visible in the frame and can be described as a polygon | P2 zone model changes (polyline + lane geometry) |
| A-03 | Frame rate ≥15 FPS at the camera | Stationarity estimates become noisier; sampling policy changes |
| A-04 | Vehicle classes in COCO are sufficient (car/truck/bus/motorcycle) | Need a custom-trained detector (out of P0/P1 scope) |
| A-05 | Vandalism/tampering of camera orientation is rare | Needs periodic calibration monitoring |
| A-06 | Pilot hardware is x86 CPU with ≥4 GB RAM | ARM support/quantization work required |
| A-07 | Legal review permits storing derived event data locally | Evidence/retention policy must change |
| A-08 | Timestamps come from the camera/container or are stable enough | Needs NTP-synced capture or explicit offset configuration |

## 8. Known limitations (P1)

1. Detector accuracy on night/glare scenes is poor (0 detections on the night clip
   we sampled). 24/7 operation is not demonstrated.
2. Small distant vehicles are missed at 416x416 on wide shots.
3. No ground-truth annotations were available, so **no accuracy metrics** (Precision,
   Recall, F1, MOTA, HOTA, IDF1) are reported.
4. Camera and RTSP paths are implemented but untested on real hardware.
5. Live preview is untested in this environment (headless OpenCV).
6. Tracking `max_lost_frames` is counted in processed frames; with frame sampling
   the wall-clock gap scales accordingly.
7. No lens distortion correction; boxes are in raw pixel coordinates.
8. Input resolution is fixed by the exported ONNX graph (416x416). Changing it
   requires re-export.

## 9. Acceptance criteria

P1 is COMPLETE when all of the following are verified on a machine with weights:

- [x] `python -m qorgau doctor` passes with `weights: OK (sha256 verified)`.
- [x] Real inference produces vehicle detections on a CC0 photograph (≥3 vehicles,
      classes within the vehicle set, boxes inside the frame).
- [x] End-to-end run on a real clip produces an annotated MP4 (frame count matches
      processed frames) and a valid JSONL with >0 observations.
- [x] Tracking keeps ids across short gaps and expires them after the configured
      window (tested deterministically).
- [x] Benchmark JSON records hardware, model SHA-256, providers, threads, sample
      count and full latency distribution.
- [x] `ruff check` and `ruff format --check` pass; test suite passes.
- [x] No footage/weights/credentials staged in git.

## 10. Dependencies on organizer-provided information

| ID | Missing input | Needed for |
| --- | --- | --- |
| D-01 | Actual CCTV camera specs (model, resolution, FPS, lens, mounting height) | Resolution/ROI strategy, calibration |
| D-02 | Authorization + access to real footage | Real-world validation, accuracy measurement |
| D-03 | Camera positioning/calibration data | Perspective mapping, ground-contact point |
| D-04 | Official judging rubric | Prioritising demo vs. documentation |
| D-05 | Target pilot hardware | Threads, quantization, model size decisions |
| D-06 | Legal definition of a "prohibited stop" and road-marking classification rules | P2 event thresholds, hysteresis, review workflow |
| D-07 | Retention/privacy policy from the customer | Storage and logging design in P3 |

Until D-06 is answered, P2 must treat every detection as a *potential* event
requiring human review. Nothing in this repository asserts a violation occurred.
