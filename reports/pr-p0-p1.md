# Pull request: P0/P1 — Research foundation and autonomous local computer vision core

> This file is the ready-to-paste PR description. It is committed so the delivery
> text lives with the code. The branch could not be pushed from the build sandbox
> (no GitHub credentials were available); the exact publish commands are in §9.

**Title**

```
P0/P1: Research foundation and autonomous local computer vision core
```

**Base / head**

```
base: main  ←  head: feat/p0-p1-vision-core
```

## 1. Summary

Implements Phase 0 (research, requirements, architecture, threat model, ADRs,
repository foundation) and Phase 1 (local video ingestion → YOLOX-Nano ONNX
detection → ByteTrack tracking → annotated video / JSONL observations / metrics) of
QORGAU AI. P2 (violation reasoning) is deliberately **not** included.

## 2. Implemented functionality

* **Model management:** `models/manifest.json` (name, version, URL, license, size,
  SHA-256, backend, input size, class mapping) + `scripts/download_models.py` with
  progress, temp-file download, checksum verification and atomic placement. The
  runtime never downloads weights and fails with actionable instructions if they
  are missing or corrupt.
* **Video ingestion:** local files (verified), USB camera index and explicitly
  authorized RTSP/RTMP/HTTP streams (implemented, unverified — no hardware),
  metadata, EOF, container timestamps with documented fallback, skip-without-decode,
  bounded drop-oldest live buffer, bounded reconnect attempts, cleanup.
* **Detection:** real YOLOX-Nano ONNX inference on ONNX Runtime CPU; letterbox,
  BGR→RGB, CHW float32 (no 0-1 normalisation, matching YOLOX), stride-aware decode
  (`cx=(tx+gx)*stride`, `w=exp(tw)*stride`), per-class NMS, restoration to
  original-frame coordinates, clipping, vehicle class filter
  (`car`, `motorcycle`, `bus`, `truck`).
* **Tracking:** ByteTrack (Kalman `(cx,cy,a,h)`, score-fused IoU stage 1, low-score
  stage 2, tentative stage, new tracks, lost/expired lifecycle), exact Hungarian
  assignment implemented in-repo, per-source session-scoped ids, reset.
* **Pipeline:** sampling, headless by default, optional preview (GUI OpenCV only),
  annotated MP4 from real processed frames, JSONL observations, metrics JSON,
  graceful shutdown, bounded memory.
* **Instrumentation:** decode / preprocess / inference / postprocess / tracking /
  encode / end-to-end latency (mean, median, p95, p99 when n≥100), processed FPS,
  input FPS, skipped/dropped frames, active/total tracks, peak RSS, CPU.
* **CLI:** `doctor`, `models` (incl. explicit `--download`), `run`, `benchmark`;
  Windows and Linux paths; validated YAML configuration with CLI overrides.
* **Tests/docs:** 142 tests (unit, integration, real inference), CI on
  Ubuntu + Windows for Python 3.11, README, AGENTS.md, PROJECT_STATE.md,
  requirements, architecture, research, model selection, threat model, roadmap,
  P2 handoff, environment audit, P0/P1 reports.

## 3. Selected models and licensing

| Component | Selection | License (verified 2026-11-30) |
| --- | --- | --- |
| Detector | YOLOX-Nano, COCO-80, 416x416 ONNX, SHA-256 `c789161e…a0b7d` | Apache-2.0 (code + released checkpoints) |
| Tracker | ByteTrack (in-repo implementation) | MIT algorithm; no upstream code vendored |
| Inference | ONNX Runtime 1.20.1 CPU EP | MIT |
| Video | OpenCV 4.10 headless | Apache-2.0 |

Provenance note: no official Megvii ONNX binary exists; the artifact is an Apache-2.0
re-upload of the export produced by Megvii's `tools/export_onnx.py`. The manifest
records the observed SHA-256 and the limitation; re-export instructions are included
(residual risk R3 in the threat model).

Project license: **pending owner approval** (upstream repo had none; Apache-2.0
recommended). Third-party notices recorded in `THIRD_PARTY_NOTICES.md`.

## 4. Test results

```
python -m pytest -q                      -> 142 passed, 0 failed, 0 skipped (~10 s)
python -m pytest -m "not real_model"     -> 137 passed, 0 failed   (CI selection)
python -m pytest -m real_model           -> 5 passed               (requires weights)
ruff check src tests scripts benchmarks  -> All checks passed
ruff format --check ...                  -> 36 files already formatted
```

Real-inference tests assert actual vehicle boxes on a CC0 photograph (truck 0.76,
cars 0.75/0.74, motorcycle 0.60), graph contract `(1,3,416,416)→(1,3549,85)`,
threshold filtering, inference with HTTP blocked, and a 60-frame real-video
end-to-end run. CI without weights cannot prove inference works, and the docs say so.

## 5. Actual benchmarks

Intel N100 (4 logical cores), 16 GiB RAM, Windows 11, ONNX Runtime 1.20.1 CPU,
416x416, 640x480 CC BY 3.0 clip, 30 warm-up frames excluded, 300 measured frames.

| Config | Processed FPS | E2E mean | E2E p95 | Peak RSS |
| --- | --- | --- | --- | --- |
| 4 threads, every frame (3 repeats) | 20.0 / 25.0 / 22.4 | 38.9-48.9 ms | 47.5-70.0 ms | ~100 MiB |
| 2 threads, every frame | 19.9 | 49.3 ms | 67.6 ms | ~100 MiB |
| 4 threads, every 2nd frame | 22.7 | 42.7 ms | 63.1 ms | ~101 MiB |

Full 1,038-frame run with MP4 encoding: 22.15 FPS, mean 43.8 ms, p95 55.7 ms, peak
RSS 108.5 MiB. Objective of ≥10 FPS met; numbers are measured, not targets.

## 6. Known limitations

* Night/glare footage: 0 detections on a 1080p night clip (documented failure).
* Small/distant vehicles are missed at 416x416.
* USB camera and RTSP paths implemented but untested (no hardware).
* Live preview untested (headless OpenCV).
* No annotated ground truth → **no** Precision/Recall/F1/MOTA/HOTA/IDF1 reported.
* Input resolution fixed by the exported ONNX graph.
* Lost-track window is counted in processed frames (documented).
* P2 (zones, stationarity, events, review) not implemented by design.

## 7. Reproduction

```bash
bash scripts/setup.sh --models        # or scripts/setup.ps1 -Models on Windows
python -m qorgau doctor
python -m pytest -q
python -m qorgau run --source data/raw/gothenburg.ogv \
  --output artifacts/gothenburg_annotated.mp4 \
  --tracks-output artifacts/gothenburg_tracks.jsonl \
  --metrics-output artifacts/gothenburg_metrics.json
python benchmarks/benchmark_vision.py --source data/raw/gothenburg.ogv \
  --frames 300 --warmup 30 --output artifacts/benchmark_default.json
```

The validation clip is CC BY 3.0 and not committed; its URL is in `data/README.md`.

## 8. Remaining work (P2, not in this PR)

Zone polygons, homography calibration, ground-contact points, metric motion,
stationary state with hysteresis, queue-aware analysis, occlusion handling,
`PotentialViolationEvent` generation and human review — with event-level evaluation
only after authorized annotated footage exists. See `docs/p2-handoff.md`.

## 9. Publish commands (run from a machine with GitHub credentials)

```bash
cd qorgau-ai
git push -u origin feat/p0-p1-vision-core

# with GitHub CLI authenticated:
gh pr create \
  --base main \
  --head feat/p0-p1-vision-core \
  --title "P0/P1: Research foundation and autonomous local computer vision core" \
  --body-file reports/pr-p0-p1.md
```

Do not merge automatically; the PR is for review.
