# Pull request: P1.1/P2 — Vision hardening and AST-VDE intelligence engine

> Ready-to-paste PR description. The branch could not be pushed from the build sandbox
> (no GitHub credentials); publication commands are in §10.

**Title**

```
P1.1/P2: Vision hardening and adaptive spatio-temporal intelligence engine
```

**Base / head**

```
base: main  ←  head: feat/p1-hardening-p2-intelligence
```

## 1. Summary

Hardens the P1 vision core and implements the P2 AST-VDE engine: configured polygon
zones, optional ground-plane calibration, robust motion/stationarity estimation,
queue-aware context, occlusion handling, quality gating, an explicit event state
machine and explainable potential events for human review. Includes a 30-scenario
deterministic evaluation harness with baselines and ablation.

No fines, no legal verdicts, no cloud AI, no face/plate recognition, no cross-camera
identity. P3 (storage/dashboard) is out of scope.

## 2. P1.1 — audit and hardening

13 findings (1 HIGH, 4 MEDIUM, 7 LOW, 1 INFO), documented in
`reports/p1_1-audit.md`. Fixed:

* **HIGH** detector filtered at 0.35 while ByteTrack's low-score stage starts at 0.1 —
  48 % of detections were discarded before association. Added
  `model.low_confidence_threshold`; detector floor and reporting threshold are now
  distinct.
* **MEDIUM** track expiry counted in processed frames → sampling/FPS dependent. Added
  time-aware `tracker.max_lost_seconds`.
* **MEDIUM** no capture-session identity → id reuse across reconnect. Added session
  ids, tracker reset and engine session closure.
* **MEDIUM** unbounded latency samples. Bounded deque + config.
* **MEDIUM** Kalman state could emit non-physical boxes. Finite/clamped guards.
* LOW: 12 ms full-resolution quality statistics (now 2.8 ms), `cv2.polylines` crash,
  silent timestamp regressions, missing replay timeline, missing quality instrumentation.

Night/low-light: measured 1.58 detections/frame at night vs 7.78 daytime; CLAHE raises
it 43 % but does not solve night detection. Quality flags and optional (default-off)
enhancement are the mitigation. Model provenance unchanged (third-party ONNX export,
SHA-256 pinned; re-export procedure documented).

## 3. P2 — AST-VDE

New `src/qorgau/intelligence/` package:

* polygons with validation and spatial hysteresis; `NO_STOPPING` / `NO_PARKING` /
  `MONITOR_ONLY`;
* optional normalised-DLT homography with rank/horizon guards, fit and leave-one-out
  residuals, calibrated vs uncalibrated modes (metres never reported uncalibrated);
* robust motion window (net / half-drift / recent speed, displacement, MAD), jitter
  immune;
* stationarity hysteresis with separate observed / unobserved durations and coverage;
* queue evidence via longitudinal headway and flow direction; queue exemption;
* gap handling with conservative interruption, disabled-by-default fragment matching;
* heuristic quality scores and gates;
* explicit FSM with an enumerated transition table;
* mandatory gates + explainability score (`Z, M, D, Q − C, U`);
* typed `PotentialViolationEvent` (schema 1.0), deterministic ids, observed vs
  unobserved durations, lifecycle vs review status;
* bounded local evidence metadata with SHA-256, crops off by default;
* zone/policy YAML with strict validation;
* CLI: `run --zones`, `analyze-tracks`, `validate-zones`, `benchmark-intelligence`;
* pipeline visualization: zones, motion/context state, durations, degraded warnings.

Artifacts: real annotated demo with illustrative zones (0 potential events on a
motorway clip), synthetic replay demo producing a full event with explanation.

## 4. Models and licensing

Unchanged: YOLOX-Nano (Apache-2.0, SHA-256 `c789161e…a0b7d`), ByteTrack-style tracker
(MIT algorithm, in-repo), ONNX Runtime (MIT), OpenCV (Apache-2.0). P2 adds no model and
no new dependency. Project license remains pending owner approval (Apache-2.0
recommended).

## 5. Test results

```
python -m pytest -q                 -> 234 passed, 0 failed, 0 skipped (17.1 s)
ruff check src tests scripts benchmarks -> clean
ruff format --check ...             -> clean
```

92 of those tests are P2-specific (geometry, calibration, motion, stationarity,
engine/session/queue, zones/policy, serialization/replay, evaluation harness,
integrated pipeline). Real-model tests still pass with weights present.

## 6. Synthetic evaluation (held-out seeds)

| Method | P | R | F1 | FP | FN |
| --- | --- | --- | --- | --- | --- |
| B0 presence | 0.550 | 0.917 | 0.688 | 18 | 2 |
| B1 + duration | 0.590 | 0.958 | 0.730 | 16 | 1 |
| B2 + instantaneous motion | 0.590 | 0.958 | 0.730 | 16 | 1 |
| B3 robust motion + hysteresis | 0.828 | 1.000 | 0.906 | 5 | 0 |
| B4 full AST-VDE | 1.000 | 1.000 | 1.000 | 0 | 0 |

Ablation: removing robust motion costs 0.231 F1; context 0.077; occlusion 0.042;
quality 0.020; spatial/temporal hysteresis **no measurable effect on this suite**
(reported honestly, kept for boundary robustness with the caveat recorded).

**These are synthetic results and carry a documented optimism bias. Real-world
evaluation is BLOCKED** (no authorized annotated footage, no camera geometry, no legal
duration policy).

## 7. Performance

Engine-only: 4.53 ms/frame at 10 tracks, 30.6 at 50, 84.9 at 100 (objective <5 ms met
at 10; O(n²) neighbour scan is the documented next optimisation).
Integrated P1+P2: 10.36 FPS, 94.8 ms mean, 158.6 ms P95, 103 MiB RSS on the N100 in a
thermally throttled run; engine share ~0.4–0.5 ms/frame.

## 8. Known limitations

* Thresholds are demonstration values; legal policy D-06 unresolved.
* Real-world event accuracy unknown and unclaimed.
* Night detection weak; quality-flagged.
* 50+ tracks miss the real-time engine budget.
* Ground contact is bottom-centre; calibration reduces but does not remove error.
* Fragment association disabled by default; identity is not recovered across long gaps.
* No storage/dashboard/review UI (P3).

## 9. Reproduction

```bash
python scripts/download_models.py --model yolox_nano
python -m qorgau doctor
python -m pytest -q
python -m qorgau validate-zones --zones configs/zones.example.yaml
python -m qorgau run --source data/raw/gothenburg.ogv \
  --zones configs/zones.example.yaml --policy configs/demo_policy.yaml \
  --output artifacts/demo/gothenburg_zones.mp4 \
  --tracks-output artifacts/demo/tracks.jsonl \
  --events-output artifacts/demo/events_real.jsonl
python scripts/make_synthetic_demo.py --scenario stop_inside --seed 1002 --out-dir artifacts/demo
python -m qorgau analyze-tracks --input artifacts/demo/synthetic_tracks.jsonl \
  --zones configs/zones.synthetic-demo.yaml --policy configs/demo_policy.yaml \
  --output artifacts/demo/synthetic_events.jsonl
python -m qorgau benchmark-intelligence --output artifacts/evaluation
```

## 10. Publish commands (from a machine with GitHub credentials)

```bash
cd qorgau-ai
git push -u origin feat/p1-hardening-p2-intelligence

gh pr create --base main --head feat/p1-hardening-p2-intelligence \
  --title "P1.1/P2: Vision hardening and adaptive spatio-temporal intelligence engine" \
  --body-file reports/pr-p1_1-p2.md
```

Do not merge automatically; this PR is for review.
