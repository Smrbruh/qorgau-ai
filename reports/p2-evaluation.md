# P2 evaluation — synthetic scenario suite, baselines, ablation, performance

**All results below are SYNTHETIC.** They measure behaviour on a deterministic
observation-stream generator with known expected outcomes. They are **not** real-world
accuracy. Real-world evaluation is **BLOCKED** (no authorized annotated footage, no
camera geometry, no legal duration policy).

Raw data: `artifacts/evaluation/{baselines,ablation,performance}.json`.
Protocol: `docs/evaluation-protocol.md`.

## 1. Setup

* 30 scenario kinds, development seeds `0..29`, **held-out seeds `1000..1029`**.
* Demo policy: window 1.5 s, candidate delay 0.3 s, min observed duration 3 s,
  uncalibrated enter/exit 15/25 px·s⁻¹, queue radius 150 px, headway 70 px.
* Event matching: same track + zone, onset within 4 s; deduplicated by event id.
* 24 positive expectations, 6 negative (drive-through, stop outside, short stop,
  slow moving, queue, long-gap-before-threshold, distant noisy boxes, invalid
  calibration is skipped from matching).

## 2. Baseline ladder (held-out)

| Method | Precision | Recall | F1 | FP | FN | Mean onset error |
| --- | --- | --- | --- | --- | --- | --- |
| B0 polygon presence only | 0.550 | 0.917 | 0.688 | 18 | 2 | 2.46 s |
| B1 presence + duration | 0.590 | 0.958 | 0.730 | 16 | 1 | 2.40 s |
| B2 presence + instantaneous motion + duration | 0.590 | 0.958 | 0.730 | 16 | 1 | 1.97 s |
| B3 robust motion + hysteresis (no context/quality) | 0.828 | 1.000 | 0.906 | 5 | 0 | 0.29 s |
| **B4 full AST-VDE** | **1.000** | **1.000** | **1.000** | **0** | **0** | **0.29 s** |

Interpretation:

* Duration alone (B1) barely helps: the false positives are mostly *legitimate* stops
  (queues, stop-and-go), which a timer cannot distinguish.
* Robust motion + hysteresis (B3) removes most errors and cuts onset error 8×.
* Context and quality reasoning (B4) remove the remaining queue false positives.

## 3. Ablation (held-out, one component removed at a time)

| Variant | Precision | Recall | F1 | ΔF1 |
| --- | --- | --- | --- | --- |
| full | 1.000 | 1.000 | 1.000 | — |
| without robust motion | 1.000 | 0.625 | 0.769 | **−0.231** |
| without context reasoning | 0.857 | 1.000 | 0.923 | −0.077 |
| without occlusion handling | 0.958 | 0.958 | 0.958 | −0.042 |
| without quality gates | 0.960 | 1.000 | 0.980 | −0.020 |
| without spatial hysteresis | 1.000 | 1.000 | 1.000 | 0.000 |
| without temporal hysteresis | 1.000 | 1.000 | 1.000 | 0.000 |

Honest reading:

* **Robust motion** is the dominant component; replacing it with mean speed and
  first/last displacement loses 9 positives (jitter and slow approach).
* **Context** meaningfully reduces false positives (queues).
* **Occlusion** and **quality gates** help slightly (one event each).
* **Spatial and temporal hysteresis show no measurable benefit on this suite.** They
  remain implemented because they address boundary flicker and threshold chatter that
  this generator under-represents, but the ablation does **not** justify claiming they
  improve accuracy. They are cheap and are kept, with this caveat recorded.

## 4. Performance

Engine-only, 300 frames, one zone, 20 fps observation stream:

| Active tracks | Mean ms | Median | P95 |
| --- | --- | --- | --- |
| 10 | 4.53 | 3.04 | 9.59 |
| 50 | 30.65 | 29.66 | 47.36 |
| 100 | 84.95 | 82.27 | 116.68 |

* Objective (<5 ms/frame at a representative workload) met at 10 tracks.
* 50/100 tracks miss the objective because of the O(n²) neighbour scan; a spatial index
  is the documented next step. This is an engine stress test, not a claim that the
  detector can track 100 vehicles in this clip.

Integrated pipeline (real footage, 300 frames, zones enabled):
10.36 FPS, mean 94.8 ms, P95 158.6 ms, 103 MiB RSS, in a thermally throttled state.
Engine share is ~0.4–0.5 ms/frame. Plain P1 in the same thermal state: 11.06 FPS;
cool-state P1 baseline: 21.34 FPS.

## 5. Reproducibility

```bash
python -m qorgau benchmark-intelligence --output artifacts/evaluation
python benchmarks/evaluate_intelligence.py --output-dir artifacts/evaluation
```

The harness is deterministic for a given seed; the numbers above should reproduce
exactly on any machine (they are pure Python observation processing, no inference).

## 6. Optimism bias and overfitting caveats

1. The scenarios were written by the same engineer as the engine; they encode the
   intended behaviour, so a perfect B4 score is expected and not impressive.
2. Thresholds were tuned during development on the **development** seeds, but the
   scenario family is identical, so held-out seeds test parameter stability, not
   distribution shift.
3. Real cameras add motion blur, detection dropouts, perspective error, occlusion by
   poles, and non-planar ground — none of which this generator models faithfully.
4. Therefore: **do not cite B4 F1=1.0 as evidence of real-world performance.** It is a
   regression benchmark.

## 7. Real-world evaluation status: BLOCKED

Missing inputs (from `docs/requirements.md`): authorized footage (D-02), camera
geometry (D-03), legal stop definition (D-06), pilot hardware (D-05). Until they exist,
no real precision/recall/F1 is reported and no pilot-readiness claim is made.
