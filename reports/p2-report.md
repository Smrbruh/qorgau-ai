# P2 report — AST-VDE intelligence engine

Status: **implementation COMPLETE.** Synthetic evaluation complete. Real-world event
evaluation **BLOCKED** (no authorized annotated footage, no camera geometry, no legal
duration policy).

## 1. What was built

New package `src/qorgau/intelligence/` (14 modules, no empty placeholders):

| Module | Responsibility |
| --- | --- |
| `geometry.py` | `Point`, `PolygonZone` (validation, even-odd membership, signed distance, spatial hysteresis) |
| `calibration.py` | normalised DLT homography, rank/horizon guards, fit + leave-one-out residuals, reliability |
| `motion.py` | bounded observation window, net / half-drift / recent speed, displacement, MAD, coverage |
| `stationarity.py` | hysteresis state machine, observed/unobserved duration accounting, degradation |
| `queue.py` | neighbour collection, longitudinal headway, queue evidence |
| `context.py` | `ISOLATED_STOP / QUEUE_LIKELY / TRAFFIC_MOVING / CONTEXT_UNKNOWN` |
| `occlusion.py` | gap classification, conservative closure, optional ambiguous-safe fragment matching |
| `quality.py` | heuristic geometry/observation/coverage/context scores + flags |
| `policies.py` | validated policy dataclasses, metric vs uncalibrated thresholds, per-zone overrides |
| `scoring.py` | mandatory gates and the explainability score |
| `events.py` | typed `PotentialViolationEvent`, lifecycle/review enums, deterministic ids |
| `state.py` | explicit FSM states, transition table, candidate episode |
| `engine.py` | frame-level orchestration, session handling, event emission/dedup |
| `serialization.py` | event JSONL writer, track/timeline replay, replay runner |
| `evidence.py` | bounded local evidence metadata + optional crops with SHA-256 |
| `zones.py` | zone/calibration configuration loading and validation |
| `evaluation/` | 30 deterministic scenarios, baselines B0–B2, harness, stress test |

Pipeline integration: `run --zones` builds the engine, feeds `FrameObservations` per
processed frame (including empty frames), writes event JSONL, records engine stats and
draws zones/states in the annotated video. Without `--zones` P1 behaviour is unchanged.

## 2. CLI (all verified)

```bash
python -m qorgau run --source data/raw/gothenburg.ogv --zones configs/zones.example.yaml \
  --policy configs/demo_policy.yaml --events-output artifacts/demo/events_real.jsonl \
  --output artifacts/demo/gothenburg_zones.mp4 --headless

python -m qorgau analyze-tracks --input artifacts/demo/synthetic_tracks.jsonl \
  --zones configs/zones.synthetic-demo.yaml --policy configs/demo_policy.yaml \
  --output artifacts/demo/synthetic_events.jsonl --summary artifacts/demo/synthetic_summary.json

python -m qorgau validate-zones --zones configs/zones.example.yaml [--json]

python -m qorgau benchmark-intelligence --output artifacts/evaluation
```

`analyze-tracks` auto-detects `<input>.timeline.jsonl`. Without a timeline it reports
that absent frames are treated as unprocessed, never as observed-empty.

## 3. Demonstration artifacts

| Artifact | Nature |
| --- | --- |
| `artifacts/demo/gothenburg_zones.mp4` | **Real** CC BY 3.0 footage, illustrative zones, 300 frames |
| `artifacts/demo/tracks.jsonl`, `tracks.timeline.jsonl` | Real P1 observations + timeline |
| `artifacts/demo/events_real.jsonl` | Real footage, **0 events** (no stopping in the zones) |
| `artifacts/demo/synthetic_tracks.jsonl` + timeline | **Synthetic** observation stream (`stop_inside`) |
| `artifacts/demo/synthetic_events.jsonl` | **Synthetic** event with full explanation and gates |
| `artifacts/demo/annotated_zone_frame.jpg` | Frame from the real annotated run |

The real run producing zero events is the correct behaviour on a motorway clip with
illustrative zones: no vehicle stops there. It is evidence of no false positives on
that clip, not evidence of detection accuracy.

A real-world event demonstration remains blocked: no authorized footage of a
prohibited stop exists in this environment.

## 4. Event semantics

One uninterrupted stopping episode → one event id. Queue-recognised episodes are exempt
and produce no event; an early event that is later retracted by queue context becomes
`INTERRUPTED` + `INCONCLUSIVE`. Durations separate observed and unobserved time. Track
expiry is never treated as proof of departure. Review status is human-only.

## 5. Testing

| Suite | Tests | Status |
| --- | --- | --- |
| Full project suite | **234** | 234 passed, 0 failed, 0 skipped (17.1 s) |
| P2-specific | 92 | geometry, calibration, motion, stationarity, engine, queue, sessions, zones, policies, serialization, replay, evaluation harness, integrated pipeline |
| Real-model tests | 5 | pass with weights present |

Invariants covered by tests: no negative durations, no NaN/inf, no metric speed without
calibration, one event per episode, no accepted/rejected by the engine, no state leak
across sessions, no observed-time accumulation during gaps, bounded histories.

## 6. Performance

Engine-only stress (`benchmark-intelligence`, 300 frames, one zone):

| Active tracks | Mean ms/frame | Median | P95 | Max |
| --- | --- | --- | --- | --- |
| 10 | **4.53** | 3.04 | 9.59 | 24.1 |
| 50 | 30.65 | 29.66 | 47.4 | 65.7 |
| 100 | 84.95 | 82.27 | 116.7 | 202.7 |

The stated objective (<5 ms/frame for a representative workload) is met at 10 tracks
and missed at 50/100. The remaining cost is the O(n²) neighbour scan; a spatial index
is the documented next optimisation. Optimization already applied: stationary-id index
(20× faster than the first implementation at 100 tracks).

Integrated P1+P2 on the reference machine: **10.36 FPS**, 94.8 ms mean, 158.6 ms P95,
103 MiB RSS during a thermally throttled run (plain P1 was 11.06 FPS in the same
state; cool-state P1 baseline was 21.3 FPS). Engine overhead in the integrated pipeline
is ~0.4–0.5 ms/frame.

## 7. Limitations

1. Thresholds are demonstration values, not the customer's legal policy (D-06).
2. No real-world event accuracy is claimed; real evaluation is blocked.
3. 50+ simultaneous tracks need a spatial index to stay real-time.
4. Ground contact is a bottom-centre approximation; calibration reduces but does not
   remove its error.
5. Night/low-light detection is weak (P1.1 finding F10); events inherit that risk and
   are quality-flagged.
6. Fragment association is implemented but disabled by default; identity is not
   recovered across long occlusions.
7. Evidence crops are optional and off by default; hashes are integrity checks only.
8. No dashboard, review UI or storage layer (P3).
