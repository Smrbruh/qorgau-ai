# PROJECT_STATE

_Last updated: 2026-11-30 (P0/P1 delivery)_

## Objective

Autonomous spatio-temporal traffic violation detection for yellow-line zones
("Yellow Line Guard", Ulytau AI Hackathon 2026). Detection and tracking run locally;
no cloud AI, no fines, no personal-data collection.

## Current phase

* **P0 (research, architecture, foundation): COMPLETE**
* **P1 (local vision core): COMPLETE** — real detection + tracking + video pipeline
* **P2 (spatio-temporal violation engine): NOT STARTED** — see `docs/p2-handoff.md`

## Completed components

| Component | Path |
| --- | --- |
| Typed contracts (FramePacket, Detection, Track, protocols, metrics) | `src/qorgau/contracts.py` |
| Config dataclasses + validation (YAML + CLI overrides) | `src/qorgau/config.py`, `configs/default.yaml` |
| Model manifest, SHA-256 verification, atomic download | `src/qorgau/models.py`, `models/manifest.json` |
| Video ingestion: file / USB camera / authorized stream | `src/qorgau/vision/sources.py` |
| YOLOX-Nano ONNX detector (CPU) | `src/qorgau/vision/detector.py` |
| ByteTrack tracker + exact Hungarian assignment | `src/qorgau/vision/tracker.py`, `vision/assignment.py` |
| Pipeline (sampling, JSONL, annotated MP4, metrics, shutdown) | `src/qorgau/vision/pipeline.py` |
| Visualization (boxes, ids, HUD) | `src/qorgau/vision/visualization.py` |
| Metrics (latency percentiles, RSS, CPU, hardware) | `src/qorgau/vision/metrics.py` |
| CLI (`doctor`, `models`, `run`, `benchmark`) | `src/qorgau/cli.py` |
| Benchmark harness + script | `src/qorgau/benchmark.py`, `benchmarks/benchmark_vision.py` |
| Setup / model download / doctor scripts | `scripts/` |
| CI (Ubuntu + Windows, Python 3.11) | `.github/workflows/ci.yml` |

## Current model and tracker

* Detector: **YOLOX-Nano**, COCO-80, 416x416 ONNX, ONNX Runtime CPU.
  SHA-256 `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`.
  License Apache-2.0 (weights from Megvii's release; ONNX re-hosted, provenance
  documented in `models/README.md`).
* Tracker: **ByteTrack** (in-repo implementation), `min_hits=2`,
  `max_lost_frames=30`, class-aware association.

## Verified commands

```bash
python scripts/download_models.py --model yolox_nano   # verified: checksum OK
python -m qorgau doctor                                # weights: OK, sha256 verified
python -m qorgau models                                # status: verified
python -m pytest -q                                    # 142 passed (weights present)
python -m pytest -m "not real_model" -q                # 137 passed (CI equivalent)
python -m qorgau run --source data/raw/gothenburg.ogv \
  --output artifacts/gothenburg_annotated.mp4 \
  --tracks-output artifacts/gothenburg_tracks.jsonl \
  --metrics-output artifacts/gothenburg_metrics.json   # 1038 frames, 22.1 FPS
python -m qorgau benchmark --source data/raw/gothenburg.ogv \
  --frames 300 --warmup 30 --output artifacts/benchmark_default.json
ruff check src tests scripts benchmarks                # clean
ruff format --check src tests scripts benchmarks       # clean
```

## Test status

* Full suite: **142 passed, 0 failed, 0 skipped** (~10 s) with weights and the
  validation clip present.
* Real-model tests: **5 passed** (graph contract, real photograph detections,
  threshold filtering, network-forbidden inference, 60-frame real-video E2E).
* CI selection: 137 passed; the 5 `real_model` tests are deselected because weights
  are git-ignored. CI success does not prove inference works.

## Actual benchmark results

Intel N100 (4 logical cores), 16 GiB RAM, Windows 11, ORT 1.20.1 CPU, 416x416,
640x480 source, 30 warm-up + 300 measured frames.

| Config | Processed FPS | E2E mean | E2E p95 | Peak RSS |
| --- | --- | --- | --- | --- |
| 4 threads, every frame (3 runs) | 20.0 / 25.0 / 22.4 | 38.9-48.9 ms | 47.5-70.0 ms | ~100 MiB |
| 2 threads, every frame | 19.9 | 49.3 ms | 67.6 ms | ~100 MiB |
| 4 threads, every 2nd frame | 22.7 | 42.7 ms | 63.1 ms | ~101 MiB |

Full-run stage means (with MP4 encoding): decode 1.2 ms, preprocess 2.1 ms,
inference 31.9 ms, postprocess 3.1 ms, tracking 1.2 ms, encode 3.2 ms, total 43.8 ms.

## Known bugs

None that break the delivered paths. Open issues are limitations rather than bugs:

1. Night/glare footage yields no detections (model limitation, documented).
2. Small/distant vehicles are missed at 416x416.
3. Occasional track re-creation after long occlusions.
4. `max_lost_frames` is counted in processed frames (documented, affects sampling).
5. Live preview untested (headless OpenCV build installed).

## Blockers

| Blocker | Impact |
| --- | --- |
| No authorized real footage / camera specs (D-01, D-02, D-03) | Cannot validate on the actual yellow-line camera or measure accuracy |
| No legal definition of a prohibited stop (D-06) | P2 thresholds (duration, displacement) cannot be fixed |
| No pilot hardware spec (D-05) | Backend/quantization decisions deferred |
| No ground-truth annotations | No Precision/Recall/MOTA/HOTA/IDF1 reported |

## Pending tasks

* P2: zones, calibration, ground contact, stationary state, hysteresis, queue logic,
  `PotentialViolationEvent`, human review (`docs/p2-handoff.md`).
* P3: local storage + operator dashboard + retention policy.
* Verify USB camera and RTSP paths on authorized hardware.
* Decide the project license (recommended Apache-2.0) with the owner.

## Key paths

```
src/qorgau/{contracts,config,models,security,benchmark,cli}.py
src/qorgau/vision/{sources,detector,tracker,assignment,pipeline,visualization,metrics}.py
configs/default.yaml · models/manifest.json
tests/unit/* · tests/integration/* · tests/fixtures/street_traffic_cc0.jpg
docs/{requirements,architecture,research,model-selection,threat-model,roadmap,p2-handoff,testing}.md
docs/decisions/0001..0005 · reports/{environment,p0-report,p1-report}.md
```

## Git

* Branch: `feat/p0-p1-vision-core`
* Latest commit: see `git log -1 --format=%H` (the SHA is recorded in the PR /
  handoff message, not hardcoded here to avoid staleness)
* Remote: https://github.com/Smrbruh/qorgau-ai
* Publication: **not pushed yet** — the build sandbox had no GitHub credentials
  (`git push` failed at authentication). Publish commands and the ready-to-paste PR
  description are in `reports/pr-p0-p1.md`; no history was rewritten.

## Recommended next steps

1. Get authorized footage + camera calibration data; record them in `data/README.md`
   (locally, never committed).
2. Implement P2 geometry first (`geometry.py`, `calibration.py`) with synthetic
   tests, then stationarity + hysteresis, then events + review.
3. Re-run the benchmark after P2 to confirm the CPU budget still holds.
4. Verify camera/RTSP ingestion on the pilot device.
