# V1.3.3 — Preprocessing correction experiment

Status: **diagnostic experiment complete; production defaults unchanged.**
Branch `research/v1-3-3-preprocessing-validation` from `f690494`.

## 1. Question

Does the production preprocessing mismatch (RGB + centered letterbox) explain earlier
detection failures, compared with the official YOLOX preprocessing (BGR + top-left)?

## 2. Data and protocol

* Scenes (all previously exposed, diagnostic only): `seq_01_evening`,
  `seq_02_morning` (V1.2 development, 192 frames each) and `seq_20_morning`,
  `seq_25_evening` (V1 private, 120 frames each) = **624 frames**.
* The frozen V1.2 fresh scene was **not read**; no untouched evaluation data was used.
* Weights: production `models/yolox_nano.onnx` (SHA-256 pinned in the manifest).
  Thresholds: score ≥ 0.25, class-aware vehicle filter, NMS 0.45, IoU match 0.5.
  Tracker: default ByteTrack, identical settings in all four arms.
* Configurations: A RGB+centered (production), B BGR+centered, C RGB+top-left,
  D BGR+top-left (official).
* Metrics: detection P/R/F1 at IoU 0.5; mAP50/mAP50-95 via the V1.3.1 evaluator;
  small = min(w,h) < 32 px; occluded = annotated occlusion fraction ≥ 0.3; IDF1 is a
  greedy diagnostic mapping (not the MOTChallenge metric); stationary coverage uses
  GT tracks with < 8 px centre motion over 1 s. **Event F1 not measured**: SVMOT has
  no zone/event annotations.

## 3. Paired results (same weights, frames, thresholds)

| Arm | P | R | F1 | mAP50 | mAP50-95 | small R | occluded R | IDF1 | coverage | latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A RGB + centered (prod)** | .709 | .412 | .521 | .383 | .175 | .004 | .065 | .304 | .398 | 59.4 ms |
| **B BGR + centered** | .629 | .619 | **.624** | **.567** | **.276** | .000 | **.276** | **.386** | **.627** | 68.0 ms |
| C RGB + top-left | **.712** | .411 | .521 | .391 | .187 | .004 | .040 | .285 | .395 | 63.3 ms |
| D BGR + top-left (official) | .587 | .584 | .586 | .548 | .260 | .004 | .160 | .401 | .586 | 67.9 ms |

Deltas vs production A: **B: F1 +.103, mAP50 +.184, occluded recall +.211,
IDF1 +.082, stationary coverage +.228, precision −.080.** Padding alone (C vs A)
changes almost nothing (F1 0.0, mAP50 +.008), so **colour order is the dominant
factor**, not letterbox placement. D (official) also beats A, but B is better than D
here, meaning this particular exported graph pairs best with centered padding + BGR.

## 4. ONNX contract verification

Upstream (YOLOX 0.3.0, `yolox/models/yolo_head.py::decode_outputs`) adds the grid and
exponentiates w/h, producing **cxcywh**, not xyxy. Evidence in
`reports/v1_3_3-contract.json`:

| Artifact | Shape | Raw semantics | Evidence |
| --- | --- | --- | --- |
| Production ONNX | `1×3549×85` | raw centre offsets + log-wh, sigmoid scores | 28.1 % of rows have x2<x1 if read as xyxy; raw range −3.7..3.7; after grid+exp decode 82.3 % of boxes are in-frame |
| V1.3.2 decoded export | `1×3549×9` | decoded **cxcywh** | 87.7 % of rows have x2<x1 if read as xyxy; first row cx=14.99, w=31.8 |

The V1.3.2 adapter previously treated decoded output as xyxy; **fixed** to convert
cxcywh→xyxy (tested). Production decoding already converts via grid/exp, so its
coordinate restoration is correct.

## 5. Interpretation and recommendation

1. The mismatch explains a substantial share of the prior detection failure: switching
   only the colour order raises mAP50 by +0.18 and occluded recall by +0.21.
2. Centered padding is not the problem; official top-left padding is not better for
   this graph.
3. Production defaults were **not** changed. A validated switch to BGR input is the
   recommended next step, subject to independent evaluation; it is a one-line
   preprocessing change with a measurable diagnostic benefit.
4. Small-object recall remains ≈0–0.4 % — preprocessing does not fix small vehicles.
   This remains a detector/architecture/data issue.

## 6. Error analysis

* B increases recall by finding more low-confidence vehicles, lowering precision by
  8 points; at the same score threshold the operating point moves.
* B's gain is concentrated in occluded objects (.065 → .276) and stationary coverage
  (.398 → .627), consistent with colour-sensitive texture cues being restored.
* IDF1 remains low (≤.40) even with B: default tracking is fragile on 1080p traffic
  with 50–100 px vehicles; this is not a preprocessing-only problem.
* Small objects are still missed in all arms; no arm reaches the .85 target.
* Single ONNX graph, four scenes, exposed data: results may not transfer.

## 7. Tests

New/updated: 4 contract tests (channel/padding variants, coordinate restoration, raw
decode and cxcywh conversion) and the corrected adapter test. Full regression:

```
python -m pytest -m "not real_model" -q    # 319 selected, 0 failed, 1 skipped
```

## 8. Limitations

* Diagnostic, previously exposed scenes only; not independent validation.
* Event F1, stationary event recall and zone metrics are not measurable with SVMOT.
* IDF1 is a greedy approximation; coverage uses a heuristic stationarity threshold.
* Latency includes preprocessing and postprocessing but the host was not isolated.
