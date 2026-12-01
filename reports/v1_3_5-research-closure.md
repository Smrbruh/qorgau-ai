# V1.3.5 — Final research closure

**Decision: PARTIAL.** The frozen candidate remains an experimental configuration.
Production defaults are unchanged. No independent validation exists: the only held-out
scene was already evaluated in V1.2, so V1.3.4 is a **frozen diagnostic
re-evaluation**, not independent validation.

Branch `research/v1-3-5-research-closure` from `70728a9`.

## 1. Independence claim corrected

`seq_13_evening` was evaluated in V1.2. The V1.3.4 section is now titled and described
as a frozen diagnostic re-evaluation; README and PROJECT_STATE say the same. No
independence, population or field-accuracy claim is made from it.

## 2. Candidate exposed as explicit experimental configuration

* `configs/experimental_v1_3_4.yaml`: BGR input, score 0.30, persistent-recovery
  tracker, header marked **EXPERIMENTAL — NOT a production default**.
* `model.input_color` (default `"rgb"`) is the only preprocessing switch; the default
  path is byte-identical to production (tests assert default RGB/.35).
* The Control Center reads it only through the opt-in `QORGAU_CONFIG_PATH` env var.
  No API/default change; without the variable the worker uses `load_config()` exactly
  as before.
* Config validation rejects unknown colour values; experimental config tests pass.

## 3. Control Center benchmark, candidate vs production

Same source (`gothenburg.ogv`), zones, 120 frames, preview enabled, tracking and
AST-VDE active, 5 Hz status/system polling; order P-C-C-P to spread drift; host not
isolated.

| Run | Arm | Worker FPS | API p50/p95 | Peak RSS | Events |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Production | 17.55 | — / 34.46 ms | 128.1 MiB | 0 |
| 2 | Candidate | 15.79 | — / 30.39 ms | 129.1 MiB | 0 |
| 3 | Candidate | 15.34 | — / 57.78 ms | 128.5 MiB | 0 |
| 4 | Production | 15.92 | — / 52.29 ms | 129.8 MiB | 0 |

Medians: production **16.74 FPS**, candidate **15.57 FPS** (−7.0 %, within the 20 %
limit). API p95 varies with host load (30–58 ms); RSS identical within noise; no
security or functional change. Raw: `reports/v1_3_5-control-center.json`.

## 4. Metric correctness audit

| Metric | Finding | Action |
| --- | --- | --- |
| AP / mAP | Classes with GT but no predictions were omitted from the mAP average, inflating mAP | **Fixed**: such classes contribute AP=0 at every IoU; AP50 now always uses IoU .5; regression test added |
| mAP50-95 | Thresholds without predictions were skipped | **Fixed** by the same change |
| Global IDF1 | Greedy diagnostic replaced earlier; now Hungarian over trajectory co-occurrence counts | Tested: perfect identity 1.0, fragmented identity 0.25, no predictions 0.0; still not the MOTChallenge implementation (documented) |
| Coverage | Stationary-track coverage is a heuristic (GT motion < 8 px/1 s, matched to any prediction) | **Not** an annotated event metric; event/legal accuracy remains unmeasured |
| Detection matching | Hungarian at IoU .5, class-agnostic vehicle evaluation | Documented; matches dev/fresh protocol |

The V1.3.4 numbers were produced before the AP fix, but the SVMOT evaluation is
single-class (class-agnostic), so the fix does not change those reported values; it
matters for multi-class evaluations and future training validation.

## 5. Repository and release compatibility

* `origin/main` is at `610569e` (merge of V1.3.2). `git merge-tree --write-tree
  origin/main HEAD` completed with **no conflicts** (tree returned, exit 0); no merge
  performed.
* Release tag `v0.1.0` exists and was not modified; no competition-release files were
  touched.
* Full regression: **329 selected, 0 failed, 1 skipped** (`-m "not real_model"`).
  Focused tests: metric correctness, IDF1/selection, config defaults/experimental
  switch, coordinate restoration, API/security suite (part of full run).

## 6. Remaining blockers (honest)

1. **No independent validation scene.** All available physical scenes have been
   exposed (V1, V1.1, V1.2 dev/fresh). A new scene or a license for one is required.
2. **No event annotations.** Event F1, stationary-event recall and legal-violation
   accuracy cannot be measured; coverage is heuristic only.
3. Candidate throughput is 7 % lower in the Control Center (acceptable but not free);
   F1 on the re-evaluated scene is 0.022 lower than production despite higher mAP50
   and IDF1.
4. Small-object recall remains ≈0–0.4 %; preprocessing does not fix it.
5. The AP/IDF1 fixes are validated by unit tests, not by an external metric
   implementation comparison.

## 7. Recommendation

Retain production defaults (RGB/.35/default tracker). Keep
`configs/experimental_v1_3_4.yaml` as an opt-in experiment. Promotion to default
requires a genuinely independent physical scene plus annotated events, and a second
candidate throughput run. No GPU, training, downloads or architecture changes were
made.

## 8. Reproduce

```bash
python -m pytest -m "not real_model" -q          # 329 selected
python scripts/bench_v1_3_5_control_center.py    # interleaved P-C-C-P
python scripts/v1_3_4_validation.py --stage dev --work-root <work>
python scripts/v1_3_4_validation.py --stage fresh --work-root <work>
```

Raw: `reports/v1_3_5-control-center.json`, `v1_3_4-*.json`.
