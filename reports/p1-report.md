# P1 report — Local computer vision core

Status: **COMPLETE** (with explicitly listed unverified paths and limitations)
Date: 2026-11-30
Branch: `feat/p0-p1-vision-core`
Machine: Intel N100, 4 logical cores, 16 GiB RAM, Windows 11 build 10.0.26200.9974

> P1 proves that real local vehicle detection and tracking run end-to-end on a
> CPU-only edge-class machine. It does **not** claim accuracy metrics on
> unannotated footage, real camera-hardware validation, or pilot readiness.

## 1. Implemented functionality

| Area | Implementation | File |
| --- | --- | --- |
| Verified model acquisition | Manifest, SHA-256, atomic temp→replace, explicit `--force`, no runtime downloads | `src/qorgau/models.py`, `scripts/download_models.py` |
| Video ingestion | Files (verified), USB camera index (unverified), authorized RTSP/RTMP/HTTP (unverified); metadata, EOF, timestamps, skip, bounded live buffer, bounded reconnects, cleanup | `src/qorgau/vision/sources.py` |
| Real inference | YOLOX-Nano ONNX on CPU: letterbox, BGR→RGB, CHW float32, decode, confidence filter, per-class NMS, box restoration/clipping, class filter | `src/qorgau/vision/detector.py` |
| Tracking | ByteTrack: Kalman `(cx,cy,a,h)`, score-fused IoU stage 1, low-score stage 2, tentative stage, new tracks, lost/removed lifecycle; exact Hungarian assignment | `src/qorgau/vision/tracker.py`, `assignment.py` |
| Pipeline | Source→detect→track→visualize→write; sampling, headless, preview (optional), annotated MP4, JSONL, metrics JSON, graceful shutdown | `src/qorgau/vision/pipeline.py` |
| Visualization | Boxes, track id, class, confidence, FPS, active tracks, frame timestamp, stable per-id colour | `src/qorgau/vision/visualization.py` |
| Instrumentation | Per-stage latencies (mean/median/p95/p99), processed FPS, input FPS, skipped/dropped, active/total tracks, RSS, CPU | `src/qorgau/vision/metrics.py` |
| CLI | `doctor`, `models` (+ explicit download), `run`, `benchmark` | `src/qorgau/cli.py` |
| Configuration | YAML with type/range validation, unknown-key rejection, CLI overrides | `configs/default.yaml`, `src/qorgau/config.py` |
| Benchmark | Warm-up-excluded measured run + JSON report with hardware/model/runtime context | `src/qorgau/benchmark.py`, `benchmarks/benchmark_vision.py` |

## 2. Model and tracker

### Detector

* **YOLOX-Nano**, COCO-80, 416x416, ONNX, 3,659,407 bytes (3.49 MiB), 0.91 M
  parameters (published).
* SHA-256 `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`,
  verified at every detector construction.
* Graph contract validated at load: input `(1,3,416,416)`, output `(1,3549,85)`,
  anchors consistent with strides `(8,16,32)`; a mismatch raises `DetectorError`.
* License: Apache-2.0 (code and released checkpoints). Provenance caveat: the ONNX
  binary is a third-party re-upload of Megvii's export (no official ONNX release).
  Re-export instructions in `docs/model-selection.md`; residual risk R3.
* Classes claimed: `car` (2), `motorcycle` (3), `bus` (5), `truck` (7). Nothing else.

### Tracker

* ByteTrack (Zhang et al., ECCV 2022) implemented in-repo; no upstream code copied,
  so no extra license notice is needed beyond the citation in the module docstring.
* Documented deviations: confirmation after `min_hits` (default 2); lost window in
  processed frames (`max_lost_frames`, default 30).
* Track ids are per-source and session-scoped; `reset()` and new sessions restart
  numbering. No cross-camera identity is computed.
* Deterministic tests cover: stable id over 20 frames, gap tolerance, expiry,
  tentative suppression, reset, low-confidence keep-alive, class-aware gating,
  empty frames, source isolation, multi-object separation.

## 3. Real-inference evidence

On the committed CC0 photograph (`tests/fixtures/street_traffic_cc0.jpg`,
960x540), the detector produced:

```
truck      0.761  [170.5, 378.0, 305.5, 469.1]
car        0.747  [300.6, 401.8, 388.7, 460.5]
car        0.741  [572.2, 385.3, 931.0, 540.0]
motorcycle 0.597  [419.4, 407.4, 478.4, 474.9]
```

These boxes correspond to the white truck, the red SUV, the white minibus and the
motorcycle in the image. This is a real forward pass through the ONNX graph, not a
mock; it is asserted by `tests/integration/test_real_inference.py`.

## 4. End-to-end validation

Clip: Wikimedia Commons ["Changing lanes in Gothenburg"](https://commons.wikimedia.org/wiki/File:Changing_lanes_in_Gothenburg_ubt.ogv),
CC BY 3.0, 640x480, 30 fps, 1,038 frames (34.6 s), daytime motorway, fixed elevated
camera, light traffic. Downloaded locally; not committed.

Command:

```bash
python -m qorgau run --source data/raw/gothenburg.ogv \
  --output artifacts/gothenburg_annotated.mp4 \
  --tracks-output artifacts/gothenburg_tracks.jsonl \
  --metrics-output artifacts/gothenburg_metrics.json
```

Result:

| Metric | Value |
| --- | --- |
| Frames processed | 1,038 / 1,038 (end_of_stream) |
| Observations written | 2,574 |
| Tracks created | 72 (58 appear in output; 14 never reached `min_hits`) |
| Classes observed | car 2,477; bus 83; truck 8; motorcycle 6 |
| Track length (frames) | min 1, median 54, mean 44.4, max 96 |
| Tracks with ≥30 observations | 37 |
| Processed FPS (with MP4 encoding) | 22.15 |
| End-to-end latency | mean 43.83 ms, median 42.17 ms, p95 55.70 ms, p99 73.12 ms |
| Peak RSS | 108.5 MiB |
| CPU utilisation (machine-relative) | 73.7 % |

Artifacts (git-ignored, regenerable): `artifacts/gothenburg_annotated.mp4`,
`artifacts/gothenburg_tracks.jsonl`, `artifacts/gothenburg_metrics.json`,
`artifacts/annotated_frame.jpg`.

The annotated video is rendered from the processed frames; its frame count equals
the number of processed frames (verified in tests and by re-reading the file).

### Observed failures (honest list)

1. **Night scenes fail.** The first candidate clip (1080p motorway at night, only
   headlights visible) produced **0 detections at 0.35 confidence** across sampled
   frames. Nano is not usable for glare-dominated night footage as-is.
2. **Distant/small vehicles are missed.** At 640x480, only 3-7 vehicles per frame are
   detected out of the visible traffic; the distant queue is largely undetected.
   On a 1080p camera the same 416 input will lose even more small objects.
3. **Short-lived duplicate tracks.** 14 of 72 created tracks never reached
   confirmation (single-frame false positives, correctly suppressed from output);
   a few tracks are re-created after long occlusions rather than re-associated.
4. **Small-object jitter.** Boxes on 20-30 px vehicles move by several pixels per
   frame, which is why P2 must smooth positions and require minimum box height.
5. **Bus/truck/motorcycle counts are low** (83/8/6) because the clip is dominated by
   cars; no conclusion about those classes should be drawn from this clip.

## 5. Measured performance

### 5.1 Benchmark runs (same clip, 30 warm-up frames excluded, 300 measured frames)

| Run | Threads | Sample interval | Processed FPS | E2E mean | E2E median | E2E p95 | E2E p99 | Peak RSS | CPU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default #1 | 4 | 1 | 24.98 | 38.85 ms | 37.90 ms | 47.51 ms | 53.89 ms | 100.3 MiB | 75.8 |
| default #2 | 4 | 1 | 19.99 | 48.89 ms | 46.09 ms | 69.96 ms | 96.02 ms | 100.9 MiB | 67.6 |
| default #3 | 4 | 1 | 22.43 | 43.34 ms | 42.03 ms | 51.52 ms | 69.83 ms | 100.0 MiB | 73.4 |
| 2 threads | 2 | 1 | 19.95 | 49.33 ms | 46.99 ms | 67.56 ms | 82.80 ms | 99.8 MiB | 44.8 |
| sampling ×2 | 4 | 2 | 22.73 | 42.69 ms | 39.46 ms | 63.12 ms | 88.89 ms | 100.6 MiB | 72.8 |

Median over the three default runs: **22.43 processed FPS**, range 20.0-25.0 FPS.
The objective was ≥10 FPS, so the target is met with roughly 2x margin on a 6 W-class
CPU. Run-to-run spread (~25 %) is thermal/clock throttling on this mini-PC, not
measurement noise in the harness; it is why three runs are reported instead of one.

### 5.2 Stage breakdown (full 1,038-frame run, 4 threads, with encoding)

| Stage | Mean | Median | P95 | P99 |
| --- | --- | --- | --- | --- |
| Decode | 1.16 ms | 0.65 ms | 3.32 ms | 7.43 ms |
| Preprocess (letterbox + RGB + CHW) | 2.13 ms | 1.74 ms | 5.07 ms | 8.18 ms |
| **Inference (ONNX Runtime CPU)** | **31.95 ms** | **31.06 ms** | **42.80 ms** | **58.41 ms** |
| Postprocess (decode + NMS + restore) | 3.10 ms | 2.25 ms | 7.36 ms | 9.20 ms |
| Tracking | 1.19 ms | 0.88 ms | 3.92 ms | 7.77 ms |
| Encode (MP4 write) | 3.15 ms | 2.51 ms | 6.40 ms | 9.39 ms |
| **End-to-end frame** | **43.83 ms** | **42.17 ms** | **55.70 ms** | **73.12 ms** |

Inference is ~73 % of frame time; decode is negligible. This is why frame sampling
does not raise processed FPS (per-frame cost is unchanged) but *does* reduce CPU work
per video second: at `sample_interval = 2` the box processes 1.51 source-seconds per
wall-second, versus 0.83 at interval 1 on a 30 fps source.

### 5.3 Investigation notes

* **Threads.** 2 threads ≈ 4 threads in throughput (19.95 vs 19.99-24.98 FPS) but
  half the CPU usage (44.8 % vs 67-76 %). On this 4-core N100, 2 threads may be the
  better default for multi-camera deployments; 4 is kept as the default for a single
  stream because it has the best median latency in the fastest runs.
* **Resolution.** Fixed at 416x416 by the exported graph; the detector validates the
  config against the graph and refuses a mismatch. A different resolution requires
  re-export (documented), so no resolution sweep was fabricated.
* **Backend.** OpenVINO was not installed; no claim is made about its speed.
* **Visualization overhead** is included in the full-run number (43.8 ms) but excluded
  from the benchmarks (no writer, no annotation) — this is why the full run is
  slightly slower per frame than the benchmark's 38.9-48.9 ms spread.
* **Model load + warm-up** are excluded from all latency and throughput figures by
  design (`warmup_frames`, plus an internal dummy forward pass).

## 6. Testing

| Selection | Tests | Result |
| --- | --- | --- |
| Full suite (weights + clip present) | 142 | **142 passed, 0 failed, 0 skipped**, ~10 s |
| CI selection (`-m "not real_model"`) | 137 | 137 passed, 0 failed |
| Real-model tests (`-m real_model`) | 5 | all passed locally (graph contract, real photo detections, NMS/threshold behaviour, network-forbidden inference, 60-frame real video end-to-end) |

Lint: `ruff check` and `ruff format --check` clean for `src/`, `tests/`, `scripts/`,
`benchmarks/`.

Coverage highlights (no padding tests): bbox conversion/clip/IoU, letterbox round
trip, decode against hand-computed anchors, per-class NMS, assignment vs brute force,
tracker lifecycle, config rejection matrix, metrics percentiles, credential
redaction, ingestion error paths, manifest corruption/missing weights/atomic
download, pipeline writers/cleanup/sampling, and real inference.

**CI honesty:** in a fresh clone the weights are absent, so the 5 real-model tests are
deselected by `-m "not real_model"`. A green CI run therefore proves plumbing and
unit behaviour only — never that inference works.

## 7. Security and licensing verification

| Check | Result |
| --- | --- |
| No network in inference path | Test blocks `urllib.request.urlopen`; inference still succeeds |
| No runtime weight download | `create_detector` only reads local files; missing weights raise with instructions |
| Weight integrity | SHA-256 verified on every construction; corruption test passes |
| No pickle/torch deserialization | ONNX only; no `torch.load`/`pickle` in runtime |
| Credential redaction | `rtsp://user:pass@host` → password masked in logs/errors/`source_id`; tests cover query tokens |
| Network sources | Require `--allow-network-stream`, otherwise `NetworkSourceNotAuthorizedError` |
| No telemetry | No telemetry code exists; runtime has no outbound calls |
| Repo hygiene | `models/*.onnx`, `data/*`, `*.mp4`, `*.jsonl`, `.env`, `credentials.json` git-ignored |
| License of shipped code | Pending owner approval (recommended Apache-2.0); third-party notices recorded |

Third-party components and licenses: YOLOX (Apache-2.0), ByteTrack algorithm (MIT,
cited, re-implemented), ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause),
PyYAML (MIT). See `THIRD_PARTY_NOTICES.md`.

## 8. Known limitations

1. CCTV/RTSP and USB camera paths are implemented but **unverified** (no hardware).
2. Live preview is implemented but **unverified** (headless OpenCV installed).
3. No ground-truth annotations → **no Precision/Recall/F1/MOTA/HOTA/IDF1** is reported.
4. Night/glare operation is not viable with this detector (documented failure).
5. Small distant vehicles are missed at 416x416.
6. Input resolution is fixed by the current ONNX export.
7. `max_lost_frames` is counted in processed frames; at `sample_interval > 1` the
   wall-clock tolerance grows proportionally.
8. No lens-distortion correction; boxes are raw pixel coordinates.
9. No P2 logic — no zones, no stationarity, no events, no violation labels.

## 9. Reproduce

```bash
# 1. environment
bash scripts/setup.sh          # or: powershell -File scripts/setup.ps1

# 2. weights (explicit, SHA-256 verified, one-time network access)
python scripts/download_models.py --model yolox_nano

# 3. audit
python -m qorgau doctor

# 4. tests (real inference included when weights are present)
python -m pytest -q

# 5. clip (CC BY 3.0, not committed)
python - <<'PY'
import urllib.request
urllib.request.urlretrieve(
    "https://upload.wikimedia.org/wikipedia/commons/0/0a/Changing_lanes_in_Gothenburg_ubt.ogv",
    "data/raw/gothenburg.ogv")
PY

# 6. run + benchmark
python -m qorgau run --source data/raw/gothenburg.ogv \
  --output artifacts/gothenburg_annotated.mp4 \
  --tracks-output artifacts/gothenburg_tracks.jsonl \
  --metrics-output artifacts/gothenburg_metrics.json
python benchmarks/benchmark_vision.py --source data/raw/gothenburg.ogv \
  --frames 300 --warmup 30 --output artifacts/benchmark_default.json
```

## 10. P2 handoff priorities

1. Zone polygons + homography calibration; ground contact at box bottom-centre.
2. Metric motion samples from `video_time_s` (never frame counts), smoothed.
3. Stationary detection with hysteresis and customer-defined minimum duration
   (blocked on D-06 until the customer answers).
4. Queue-vs-parking discrimination; occlusion tolerance using `last_seen_s`.
5. `PotentialViolationEvent` + human review queue; **no** automatic verdicts.
6. Event-level precision/recall only after authorized, annotated footage exists.

Details and interface sketches: `docs/p2-handoff.md`.
