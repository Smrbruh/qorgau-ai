# V1.3.2 — Official YOLOX training integration

Status: **integration complete; CPU smoke/export verified; GPU readiness PARTIAL.**
Branch `research/v1-3-2-yolox-training` from `research/v1-3-1-training-audit`
(`242928c`).

## 1. What was integrated

* Pinned Apache-2.0 upstream: `third_party/yolox` submodule at YOLOX `0.3.0`,
  commit `419778480ab6ec0590e5d3831b3afb3b46ab2aa3`.
* Official architecture preserved: CSPDarknet-Nano + PAN + multi-scale
  stride-8/16/32 heads, SimOTA assignment, IoU-aware regression (official loss).
* Four-class experiment: `training/yolox_exp/qorgau_nano_4cls.py`
  (car/motorcycle/bus/truck, 416×416, depthwise Nano, AMP-compatible trainer).
* `scripts/v1_3_2_yolox.py` builds the 4-class model, transfers compatible tensors,
  runs a CPU optimizer step with the official loss, reloads the checkpoint, exports
  ONNX and verifies decode/NMS/class mapping.
* `scripts/v1_3_2_prepare_yolox.py` converts a QORGAU manifest to COCO JSON for the
  official trainer (label validation, cross-split SHA-256 dedup, scene-overlap abort).

## 2. Checkpoint transfer (verified)

Source: official `yolox_nano.pth`, SHA-256 recorded in the transfer report.

| Item | Result |
| --- | --- |
| Source tensors | 642 |
| Matched and loaded | **636** |
| Skipped | 6 × `head.cls_preds.{0,1,2}.{weight,bias}` (80-class → 4-class shape) |
| Tensor coverage | 636/642 = 99.07 % |
| Parameter coverage | 0.99915 of the 4-class model |
| Reinitialized | only the six 4-class classification output tensors |
| Backbone/PAN/reg/obj | fully transferred (shape-compatible) |

## 3. CPU training smoke (executed)

* One optimizer step, batch 2, 416×416, official YOLOX loss, CPU:
  **0.81 s**, total loss **13.49** (finite), `num_fg = 5`.
* Saved 4-class checkpoint; reloaded and verified a transferred tensor is bit-equal.
* ONNX export: shape **(1, 3549, 9)** (decoded `[x1,y1,x2,y2,obj,4 class scores]`),
  3.6 MB class model output, ONNX Runtime vs PyTorch **max abs 0.074 px**,
  **max relative 5.98e-4**, parity **PASS** at pixel precision.
* Adapter: NMS keeps 50 rows on synthetic scores; class indices valid and mapped
  `0→2 car, 1→3 motorcycle, 2→5 bus, 3→7 truck`.

## 4. Preprocessing finding (important, production unchanged)

| Path | Behavior |
| --- | --- |
| Official YOLOX `preproc` | BGR kept, **top-left** pad, 0–255, CHW |
| Production QORGAU detector | BGR→**RGB**, **centered** pad, 0–255, CHW |

`preprocess_yolox()` matches the official function exactly (tested array-equal). The
4-class model must use it. Production defaults were **not** changed; switching the
production detector's color order/padding needs a separate validated change because it
would alter current behaviour without measured accuracy evidence.

## 5. Data readiness — independent validation BLOCKED

Primary-source licenses: Open Images (images CC BY 2.0 corpus-level, annotations
CC BY 4.0) is usable only as a **supplement**; VisDrone (CC BY-NC-SA), UA-DETRAC
(research-only) and BDD100K (non-commercial) are not usable for a shipped model.
No permissively licensed **traffic-camera** dataset with physical-scene ids and
vehicle annotations was found. Therefore: **independent traffic-camera validation is
BLOCKED**; no accuracy run was performed and Open Images must not be presented as
surveillance footage. Details: `docs/v1_3_2-data-readiness.md`.

## 6. GPU readiness: PARTIAL

Ready: pinned upstream, isolated environment, transfer init checkpoint, 4-class exp,
COCO export, one-epoch measurement command, budget gate (`scripts/v1_3_1_budget.py`),
checkpoint/export commands, stop rules, artifact hashes. See
`docs/v1_3-gpu-runbook.md` §7.

Not verified/available: GPU execution (no instance provisioned), GPU epoch time,
actual GPU cost, independent annotated validation data.

Budget: $3–5 first pilot, hard stop $7 with owner approval; setup/storage included in
the gate by passing the hourly rate and epoch time. No provisioning was performed.

## 7. Tests

* New: 8 tests (ONNX adapter mapping/NMS, official preprocessing parity, COCO export,
  label validation, cross-split dedup, scene-leak rejection).
* Full regression (excluding real-model): **315 selected, 0 failed, 1 skipped**
  (95.8 s). Lint/format clean.
* Production defaults, AST-VDE semantics and security controls unchanged.

## 8. Limitations and next steps

1. Transferred model is untrained on traffic data; no mAP is claimed.
2. Official COCO trainer expects category ids 0–3 from the export; this must be
   validated on real data during the one-epoch pilot (stop rule: mAP 0 after 2 epochs).
3. Export uses YOLOX's decoded output; the runtime adapter is opt-in, not wired into
   the production detector.
4. Independent traffic-camera evaluation remains the blocking dependency.

Next: obtain licensed traffic-camera validation data, then execute the pilot and
evaluate with the V1.3.1 mAP/size-stratified metrics.
