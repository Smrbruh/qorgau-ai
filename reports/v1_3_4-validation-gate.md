# V1.3.4 — Frozen diagnostic re-evaluation and release gate

**Decision: PARTIAL.** The frozen candidate improves detection quality and tracking
identity on a previously exposed scene, but this is **not independent validation**:
`seq_13_evening` was already evaluated in V1.2. The gate is also incomplete (one scene,
F1 slightly lower, candidate throughput not measured end-to-end). Production defaults
are retained; the candidate is recommended only as an opt-in experimental
configuration. See V1.3.5 for the corrected classification.

Branch `research/v1-3-4-validation-gate` from `5b63175`. Protocol frozen before fresh
access: `reports/v1_3_4-protocol.json`.

## 1. Development selection (exposed scenes only)

Scenes: V1.2 dev `seq_01/seq_04` + V1 private `seq_22/seq_26` (624 frames, internal
names seq_01/02/20/25). Preprocessing fixed to **BGR + centered**; default ByteTrack;
threshold sweep at IoU 0.5:

| Threshold | P | R | F1 | mAP50 |
| --- | ---: | ---: | ---: | ---: |
| 0.20 | .509 | .644 | .568 | .584 |
| 0.25 | .627 | .617 | .622 | .567 |
| **0.30** | **.733** | **.566** | **.639** | .533 |
| 0.35 | .780 | .514 | .620 | .495 |
| 0.40 | .838 | .475 | .605 | .463 |
| 0.45 | .899 | .443 | .589 | .429 |

Frozen rule (precision ≥ .55, then max F1): **threshold 0.30**. Tracker comparison at
that point:

| Tracker | IDF1 (global assignment) | Stationary coverage |
| --- | ---: | ---: |
| Default ByteTrack | .352 | .311 |
| **Persistent recovery** | **.419** | **.554** |

Frozen candidate: BGR centered, score 0.30, persistent-recovery tracker
(`reports/v1_3_4-candidate.json`).

## 2. Previously exposed held-out scene (frozen diagnostic re-evaluation)

Scene `seq_13_evening`, frames 45–191 (147 scored; 45-frame pre-roll excluded). It is
the V1.2 evaluation scene: V1.2 already reported results on it. This section is
therefore a **frozen diagnostic re-evaluation**, not independent validation. No
threshold, tracker or preprocessing tuning was performed after the protocol freeze;
the scene was read once in V1.3 after that freeze.

| Arm | P | R | F1 | mAP50 | mAP50-95 | small R | occluded R | IDF1 | coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen candidate (BGR, .30, persistent) | .761 | **.761** | .761 | **.761** | **.494** | n/a (0 GT) | 0/147 | **.745** | **.750** |
| Production (RGB, .35, default) | **.990** | .648 | **.783** | .643 | .434 | n/a | 0/147 | .543 | .375 |

Candidate gains **mAP50 +.118, mAP50-95 +.060, recall +.113, IDF1 +.202, stationary
coverage +.375**; precision falls from .990 to .761 (still above the frozen .55 floor)
and F1 falls .022. Small-object GT count is zero in the scored window; occluded-GT
recall is 0/147 in both arms, so no relative claim is made.

## 3. Control Center benchmark (N100, real video, preview + tracking + AST-VDE + polling)

Two repeated runs of a 120-frame real-video session with MJPEG preview, zone engine,
tracking and 5 Hz status/system polling:

| Run | Startup | Worker FPS | Wall | API p50/p95 | Peak RSS | Preview |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 3.32 s | 16.58 | 8.13 s | 9.75 / 29.55 ms | 128.2 MiB | 200, 47 kB |
| 2 | 3.32 s | 16.42 | 8.38 s | 8.42 / 32.74 ms | 128.2 MiB | 200, 47 kB |

Host was **not isolated** (Edge, OneDrive and other applications active). The 16.5 FPS
matches the P5.1 baseline (16.16 FPS), so no application regression is observed with
production defaults. The candidate uses the same ONNX graph and differs only in
preprocessing; a dedicated candidate control-center run was **not** performed, so the
throughput gate is incomplete.

## 4. Verification

* Coordinate restoration: center/top-left transforms tested; fresh metrics use the
  same restoration path (`test_v1_3_3_contract.py`).
* ONNX contract: production is raw centre/log-wh; V1.3.2 export is cxcywh; adapter
  corrected and tested.
* Evidence integrity, session isolation and API security: covered by the existing
  P5.4/API regression tests; full suite run below.
* Full regression: **324 selected, 0 failed, 1 skipped** (81 s).
* IDF1 is now global assignment (Hungarian over trajectory co-occurrence), tested
  (perfect/fragmented/no-prediction cases). Stationary coverage remains a heuristic.
* Event F1 and legal-violation accuracy are **not measured**: SVMOT has no zone/event
  annotations. No legal claim is made.

## 5. Release-gate reasoning

Frozen promotion rule: fresh mAP50 and IDF1 improve, precision ≥ .55, no >20 %
throughput regression, no security change.

| Criterion | Result |
| --- | --- |
| Fresh mAP50 improves | **PASS** (+.118) |
| Fresh IDF1 improves | **PASS** (+.202) |
| Stationary coverage improves | **PASS** (+.375) |
| Precision ≥ .55 | **PASS** (.761) |
| F1 not worse | **FAIL** (−.022) |
| Candidate throughput measured | **NOT MEASURED** |
| Security regression | none (no code path change) |

Because two mandatory checks are unmet/unverified, the gate is **PARTIAL**: retain the
production defaults and expose BGR-centered + persistent recovery only as an
experimental option. A second independent physical scene and a candidate control-center
timing run would close the gate.

## 6. Reproduce

```bash
python scripts/v1_3_4_validation.py --stage dev --work-root <work>
python scripts/v1_3_4_validation.py --stage fresh --work-root <work>
python scripts/bench_v1_3_4_control_center.py
python -m pytest -m "not real_model" -q
```

Raw metrics: `reports/v1_3_4-dev.json`, `reports/v1_3_4-fresh.json`,
`reports/v1_3_4-control-center.json`, `reports/v1_3_4-candidate.json`.
