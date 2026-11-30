# PROJECT_STATE

_Last updated: 2026-11-30 (P1.1 hardening + P2 AST-VDE delivery)_

## Objective

Autonomous spatio-temporal traffic violation detection for yellow-line zones
("Yellow Line Guard", Ulytau AI Hackathon 2026). Detection, tracking and event
reasoning run locally; no cloud AI, no automatic fines, no legal verdicts, no
face/plate recognition.

## Current phase

* **P0 (research, architecture, foundation): COMPLETE** (merged to main via PR #1)
* **P1 (local vision core): COMPLETE** (merged to main via PR #1)
* **P1.1 (vision hardening + audit): COMPLETE** — branch `feat/p1-hardening-p2-intelligence`
* **P2 (AST-VDE intelligence engine): COMPLETE** — same branch
* **P2 synthetic evaluation: COMPLETE** · **P2 real-world evaluation: BLOCKED**
* **P3 (storage/review/dashboard): NOT STARTED**

## Completed components (P2 additions)

| Component | Path |
| --- | --- |
| Polygon zones, membership, spatial hysteresis | `src/qorgau/intelligence/geometry.py` |
| Homography calibration (DLT, residuals, modes) | `intelligence/calibration.py` |
| Robust motion window | `intelligence/motion.py` |
| Stationarity hysteresis + duration accounting | `intelligence/stationarity.py` |
| Queue evidence + traffic context | `intelligence/queue.py`, `context.py` |
| Occlusion/gap handling | `intelligence/occlusion.py` |
| Quality scores and gates | `intelligence/quality.py`, `scoring.py` |
| Policy (metric vs uncalibrated, per-zone overrides) | `intelligence/policies.py` |
| Event contract (schema 1.0) | `intelligence/events.py` |
| Explicit FSM | `intelligence/state.py` |
| Engine orchestration | `intelligence/engine.py` |
| Event JSONL + track replay | `intelligence/serialization.py` |
| Local evidence (bounded, hashed) | `intelligence/evidence.py` |
| Zone/calibration config | `intelligence/zones.py` |
| 30-scenario suite, baselines, ablation, stress | `intelligence/evaluation/` |
| CLI: validate-zones, analyze-tracks, benchmark-intelligence | `src/qorgau/cli.py` |
| Zone/state visualization | `vision/visualization.py` |

## Current detector and tracker

* Detector: **YOLOX-Nano**, COCO-80, 416x416 ONNX, ONNX Runtime CPU.
  SHA-256 `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`.
  Apache-2.0; third-party ONNX re-export (risk R3).
* Tracker: **ByteTrack**-style in-repo implementation. Detector floor 0.1, reporting
  threshold 0.35, time-aware expiry 1.5 s.
* Event engine: AST-VDE with demonstration policy (`configs/demo_policy.yaml`).

## Verified commands

```bash
python -m qorgau doctor
python -m qorgau models --download yolox_nano
python -m pytest -q                       # 234 passed, 0 failed, 0 skipped
ruff check src tests scripts benchmarks   # clean
ruff format --check src tests scripts benchmarks
python -m qorgau validate-zones --zones configs/zones.example.yaml
python -m qorgau run --source data/raw/gothenburg.ogv \
  --zones configs/zones.example.yaml --policy configs/demo_policy.yaml \
  --output artifacts/demo/gothenburg_zones.mp4 \
  --tracks-output artifacts/demo/tracks.jsonl \
  --events-output artifacts/demo/events_real.jsonl --max-frames 300
python scripts/make_synthetic_demo.py --scenario stop_inside --seed 1002 --out-dir artifacts/demo
python -m qorgau analyze-tracks --input artifacts/demo/synthetic_tracks.jsonl \
  --zones configs/zones.synthetic-demo.yaml --policy configs/demo_policy.yaml \
  --output artifacts/demo/synthetic_events.jsonl
python -m qorgau benchmark-intelligence --output artifacts/evaluation
```

## Test status

**234 passed, 0 failed, 0 skipped** (17.1 s) with weights present. 92 tests are P2
specific; 8 are real-model tests. CI selection (`-m "not real_model"`) skips real
inference because weights are git-ignored — a green CI run does not prove inference.

## Actual measured results

Hardware: Intel N100, 4 cores, 16 GiB, Windows 11, ORT 1.20.1 CPU. The machine was
thermally throttled during final runs (inference 37 → 74–80 ms), so absolute FPS is
environment-dependent.

| Measurement | Result |
| --- | --- |
| P1 cool baseline (300 frames) | 21.34 FPS, mean 45.6 ms, P95 53.9 ms |
| P1.1 hardened (throttled) | 11.06 FPS, mean 88.8 ms, P95 139.7 ms, quality 2.79 ms |
| Integrated P1+P2 (throttled) | 10.36 FPS, mean 94.8 ms, P95 158.6 ms, RSS 103 MiB |
| Engine-only 10/50/100 tracks | 4.53 / 30.65 / 84.95 ms per frame |
| Synthetic B4 event F1 (held-out) | 1.000 (P=1.0, R=1.0) — **synthetic, optimism-biased** |
| Baselines F1 | B0 0.688, B1 0.730, B2 0.730, B3 0.906, B4 1.000 |
| Night detections | 1.58/frame vs 7.78 daytime; CLAHE +43 %, still poor |

## Known bugs

No known crashing defects. Open issues are limitations:

1. Night/low-light detection weak; quality-flagged, enhancement experimental/off.
2. 50+ simultaneous tracks exceed the 5 ms engine budget (O(n²) neighbours).
3. Spatial/temporal hysteresis show no measurable benefit in the synthetic ablation.
4. Ground contact is bottom-centre; calibration reduces but does not remove error.
5. Fragment association disabled; identity not recovered across long gaps.
6. No hard decode-resolution cap.

## Blockers

| Blocker | Impact |
| --- | --- |
| No authorized yellow-line footage (D-02) | Real-world event evaluation BLOCKED |
| No camera geometry (D-03) | Only uncalibrated mode demonstrable |
| No legal stop definition (D-06) | Thresholds are demonstration values |
| No pilot hardware (D-05) | Backend/quantization decisions deferred |
| No GitHub credentials in sandbox | Branch not pushed; PR description ready |

## Pending tasks

* P3: local storage, review workflow, operator API/dashboard, retention (`docs/p3-handoff.md`).
* Spatial index for neighbour queries (50+ tracks).
* Camera/RTSP verification and calibration on real hardware.
* Decide project license (Apache-2.0 recommended).

## Key paths

```
src/qorgau/intelligence/{geometry,calibration,motion,stationarity,queue,context,
  occlusion,quality,policies,scoring,events,state,engine,serialization,evidence,zones}.py
src/qorgau/intelligence/evaluation/{scenarios,baselines,harness}.py
configs/{default,intelligence.default,demo_policy,zones.example,zones.synthetic-demo}.yaml
docs/{ast-vde,mathematical-model,calibration-guide,zone-configuration,event-schema,
  evaluation-protocol,p3-handoff,architecture,requirements,threat-model,roadmap}.md
reports/{p1_1-baseline.json,p1_1-audit.md,p1_1-report.md,p2-report.md,p2-evaluation.md}
artifacts/demo/* · artifacts/evaluation/* · artifacts/benchmark_*.json
```

## Git

* Branch: `feat/p1-hardening-p2-intelligence`
* Base: `main` (`0574415`, P0/P1 merged)
* Latest commit: see `git log -1 --format=%H` (not hardcoded to avoid staleness)
* Publication: **not pushed** — no GitHub credentials in the sandbox. Commands and the
  PR body are in `reports/pr-p1_1-p2.md`.

## Recommended next steps

1. Push the branch and open the PR from a credentialed machine.
2. Obtain authorized footage/geometry/legal policy, then run the real-world protocol in
   `docs/evaluation-protocol.md` and calibrate.
3. Add a spatial index for neighbour queries before claiming multi-lane real-time.
4. Start P3 with the event JSONL ingestion contract and the review workflow (human-only
   status transitions, audit log, retention).
