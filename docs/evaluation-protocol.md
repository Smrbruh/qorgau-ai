# Evaluation protocol (P2)

## 1. What is evaluated, and what is not

* **Evaluated**: event-level behaviour on a deterministic synthetic scenario suite
  (30 behaviours) and engine performance under load.
* **Not evaluated**: real-world violation accuracy. No authorized, annotated footage of
  a yellow-line stop exists. Real-world evaluation is **BLOCKED** until the customer
  provides footage, camera geometry and the legal duration policy (D-02, D-03, D-06).
* The Gothenburg clip is used for integration/demonstration only. It is a Swedish
  motorway, not a Zhezkazgan yellow-line camera, and it has no event annotations.

## 2. Scenario suite

30 deterministic scenario kinds, generated from seeds (`src/qorgau/intelligence/evaluation/scenarios.py`):

1 drive-through · 2 stop outside zone · 3 stop inside zone · 4 short stop ·
5 slow moving · 6 stationary with jitter · 7 boundary · 8 short occlusion ·
9 long occlusion · 10 track-id fragmentation · 11 queue · 12 stop-and-go ·
13 adjacent lane · 14 ambiguous queue · 15 multiple simultaneous stops ·
16 overlapping zones · 17 variable FPS · 18 frame sampling · 19 invalid timestamps ·
20 empty observation frames · 21 source disconnect · 22 reconnect/session change ·
23 session-id reuse · 24 low light · 25 invalid calibration · 26 perspective
(calibrated) · 27 distant noisy boxes · 28 truncated boxes · 29 state-growth stress ·
30 two separate stopping episodes by the same track.

Known expected outcomes are attached to each scenario at generation time.

## 3. Development vs held-out split

* **Development**: seeds `0..29` (one per kind) used while implementing.
* **Held-out**: seeds `1000..1029` (same kinds, different seeds), used for the
  reported numbers. Thresholds were **not** tuned on the held-out seeds.

Honesty caveat: both suites come from the same generator and were written by the same
engineer who wrote the engine. A perfect score therefore measures *consistency with
the specified behaviour*, not generalization to real traffic. Expect real-world
performance to be worse, especially for box jitter and detector dropouts.

## 4. Event matching (defined before evaluation)

A predicted event matches an expected event when:

* same `track_id` and `zone_id`;
* predicted `start_s` within `tolerance_s` (default 4.0 s) of the expected onset.

Matching is one-to-one. Counted metrics:

* **TP / FP / FN** at the event level (not frame level);
* **precision / recall / F1** (event-level);
* **duplicate predictions** — extra predictions overlapping an already matched event;
* **fragmentation** — extra events for one expected episode;
* **mean onset error** over matched events.

One episode with several JSONL updates counts once (dedup by `event_id`). Events the
engine retracted because a queue was recognised are `INCONCLUSIVE` and excluded from
pending-review predictions.

## 5. Baselines

| ID | Method |
| --- | --- |
| B0 | polygon presence only |
| B1 | presence + duration timer |
| B2 | presence + instantaneous motion + duration |
| B3 | robust motion + hysteresis, no context/quality/occlusion policy |
| B4 | full AST-VDE |

B0–B2 are separate reference implementations (`evaluation/baselines.py`), not engine
flags. B3/B4 are engine configurations.

## 6. Ablation

One component removed at a time from B4: context, quality gates, occlusion handling,
spatial hysteresis, temporal hysteresis, robust motion. Others held fixed.

## 7. Performance protocol

* Engine-only stress: 10/50/100 simultaneous tracks × 300 frames at 20 fps, one zone.
* Integrated: the P1 benchmark command with `--zones`, same clip and warm-up rules.
* Report mean/median/P95/max per frame, throughput, RSS, candidate retention.
* Hardware and thermal state are recorded; run-to-run variance on the N100 is large
  (~25 %), so repeated runs are reported rather than a best case.

## 8. Reproduce

```bash
python -m qorgau benchmark-intelligence --output artifacts/evaluation
python benchmarks/evaluate_intelligence.py --output-dir artifacts/evaluation
python -m qorgau benchmark --source data/raw/gothenburg.ogv --frames 300 --warmup 30 \
  --zones configs/zones.example.yaml --policy configs/demo_policy.yaml \
  --output artifacts/benchmark_integrated.json
```

Outputs: `artifacts/evaluation/{baselines,ablation,performance}.json`,
`reports/p2-evaluation.md`.

## 9. Real-world protocol (blocked)

When authorized footage exists:

1. Define the event annotation protocol with the customer (start/end, zone, vehicle,
   ambiguous cases).
2. Two independent annotators on a sample; report disagreement.
3. Freeze matching tolerances **before** evaluation.
4. Evaluate on held-out footage, not the footage used to pick zones.
5. Report event precision/recall with sample sizes and confidence intervals.
6. Never report MOTA/HOTA/IDF1 without tracking ground truth.

Until then, no real-world precision, recall or F1 is claimed anywhere.
