# V1.3.1 — Pre-training scientific audit

Status: **audit complete; GPU pilot prepared but not executed; no accuracy claims.**
Branch `research/v1-3-1-training-audit` from `research/v1-3-training-foundation`
(`d13ba1b`).

## 1. Verdict

The V1.3 plan is **not ready to spend GPU credits on the fresh-head model**. The
audit found one blocking integration gap (official YOLOX-Nano weights cannot be
loaded by our trainer), two training-quality gaps (single-object-per-cell assignment,
non-IoU regression loss), and a dataset-licensing gap (no per-image or
scene-disjoint commercial-safe traffic corpus). The recommended pilot is a
four-class fine-tune of the **official pretrained YOLOX-Nano**; the fresh MobileNetV3
head is a fallback only.

## 2. Findings

| ID | Severity | Finding | Status |
| --- | --- | --- | --- |
| F1 | **BLOCKER** | `v1_3_train.py` cannot fine-tune YOLOX-Nano: checkpoint has CSPDarknet/PAN/80-class heads (642 tensors, `head.cls_convs`, `head.reg_convs`) and our model is MobileNetV3. Loading requires the Apache-2.0 YOLOX training code. | Decision: use official YOLOX trainer; not integrated here |
| F2 | HIGH | Target assignment allowed one object per cell and silently dropped overlaps. | **Fixed**: smallest box wins, collisions counted, tested |
| F3 | HIGH | Model selection used validation **loss**; loss cannot rank detectors. | **Fixed**: selection by validation mAP50 (mAP50-95 tie-break); resume restores best mAP |
| F4 | HIGH | No detection metrics existed (`mAP`, size recall). | **Fixed**: tested mAP50, mAP50-95, P/R, size-stratified recall |
| F5 | MEDIUM | Box regression is SmoothL1 on ltrb; no IoU/GIoU loss. | Open; documented stop rule |
| F6 | MEDIUM | Objectness BCE over all negatives, fixed positive weight 4; no focal/hard-negative mining. | Open; documented in config |
| F7 | MEDIUM | Fresh head stride-8 is slower (30.6–55 ms) than stride-16 (23.9 ms), so stride-8 is not a free small-object win. | Measured; rejected |
| F8 | MEDIUM | Open Images has **no per-image license field** and no physical scenes; image-level splits only. | Planner marks `image_level_license_verified=false`, `scene_disjoint=false` |
| F9 | LOW | Checkpoint resume path/`TORCH_HOME` were brittle in sandboxes. | Fixed: weights cache in `artifacts/torch-cache`; resume verified |
| F10 | LOW | `--output-dir` was ignored in synthetic smoke; summary overwritten. | Fixed; verified 2-epoch + resume run |

## 3. Architecture comparison (untrained, ONNX, N100)

Protocol: same 416×416 input, ORT CPU 4 threads, 3 interleaved rounds × 15 runs after
3 warm-up runs. Accuracy is **not** measured; untrained models cannot detect.

| Model | Params | Size | Mean latency | FPS | Session RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOX-Nano pretrained (multi-scale 8/16/32) | 904 481 | 3.66 MB | 44.8 ms | 22.3 | +15.0 MiB |
| QORGAU s16 w64 untrained | 1 061 905 | 4.28 MB | **23.9 ms** | **41.9** | +7.1 MiB |
| QORGAU s8 w64 untrained | 1 098 769 | 4.43 MB | 30.6 ms | 32.6 | +8.3 MiB |
| QORGAU s16 w96 untrained | 1 218 865 | 4.91 MB | 24.1 ms | 41.5 | +7.8 MiB |
| QORGAU s32 w128 untrained | 1 283 793 | 5.17 MB | 22.2 ms | 45.1 | +7.5 MiB |
| QORGAU s8 w128 untrained | 1 578 705 | 6.35 MB | 55.0 ms | 18.2 | n/a |

Caveat: YOLOX-Nano measured **20.2 ms / 49.6 FPS** in an isolated run and 44.8 ms in
the interleaved run under host load; the honest range is 20–45 ms. Fresh-head numbers
are also load-sensitive. The decision therefore rests on *known pretrained accuracy*
and *training risk*, not on this table alone.

## 4. Verified training configuration

Full details: [`docs/v1_3_1-training-config.md`](../docs/v1_3_1-training-config.md).

| Item | Verified result |
| --- | --- |
| Pretrained MobileNetV3 loads | pretrained vs fresh parameters differ (test) |
| Official YOLOX checkpoint | 642 tensors, 80-class head, ≈0.93 M params incl. BN scalars |
| Assignment | centre-cell ltrb; smallest-box collision policy; stats surfaced per epoch |
| Overlapping objects | 5-image smoke: 12 assigned, up to 96 batch-summed collisions/epoch |
| Augmentation labels | flip/small-object/occlusion/perspective/low-light tested |
| mAP module | perfect/near-IoU/false-positive/class-mismatch/size tests pass |
| Checkpoint selection | by mAP50; loss only logged |
| Resume | restored epoch and best mAP in a 2+1 epoch CPU run |
| ONNX parity | max abs diff 4.3–5.7e-06 |
| CPU epoch | 1.0–1.9 s for 5 images incl. mAP evaluation |

## 5. Dataset acquisition pipeline

`scripts/v1_3_openimages.py` (tested) plans a vehicle subset from official Open
Images annotations:

* filters Car/Motorcycle/Bus/Truck boxes by confidence and size;
* writes a download plan (no bulk download; `--execute` requires
  `--i-have-license-review`);
* records `images_license: CC BY 2.0` (corpus-level claim), **not per-image**;
* marks `scene_disjoint: false` and states that generic web images are **not**
  traffic-camera footage;
* image-level limits: no physical-scene metadata exists, so the V1.3 scene-disjoint
  guarantee does not apply. Sequence datasets with per-scene ids (VisDrone/UA-DETRAC)
  are non-commercial/research-only; no commercial-safe traffic corpus was acquired.

## 6. GPU pilot (prepared, not provisioned)

Exact commands and stop rules: [`docs/v1_3-gpu-runbook.md`](../docs/v1_3-gpu-runbook.md).
`scripts/v1_3_1_budget.py` refuses a run whose projected cost exceeds the budget
(example measured gate: $0.61 for 20×90 s epochs at $0.85/h). Pilot:

1. Provision L4/A10G only with owner approval; no automatic provisioning.
2. Measure **one** GPU epoch with official YOLOX-Nano + a 4-class head; record seconds.
3. Re-run the budget gate; only then launch 20 epochs with `last`/`best` checkpoints.
4. Verify resume, copy checkpoints + mAP JSON off-instance, record hours/cost, stop
   and delete. Hard stop $7 without written approval.
5. Fallback (fresh head, stride-16/w64) only if YOLOX integration blocks progress.

## 7. Tests

* 19 new tests: mAP/IoU/size strata, overlap assignment, license-gated planner,
  pretrained weight loading, official checkpoint structure.
* Full regression: **307 selected, 0 failed, 1 skipped** (non-real-model selection).

## 8. Unmet targets / blocked claims

All accuracy targets remain **BLOCKED**: no annotated, physical-scene-disjoint
evaluation set and no trained model. The architecture table is a latency/memory
comparison only. No dataset was downloaded and no GPU was used.

## 9. Recommended next step

Approve the YOLOX-Nano pilot and provide (or authorize acquisition of) a
commercial-safe annotated evaluation corpus. Without it, even a successful GPU run
cannot produce defensible precision/recall/F1.
