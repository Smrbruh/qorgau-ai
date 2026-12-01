# Verified training configuration (V1.3.1 audit)

This documents exactly what the repository trains today, what was verified, and what
is deliberately not claimed. It is the configuration the GPU pilot must start from.

## 1. Models

| Candidate | Backbone | Head | Status |
| --- | --- | --- | --- |
| QORGAU-Vision-Nano s16/w64 | MobileNetV3-Small, ImageNet-pretrained | anchor-free, stride 16, 9 channels, 4 classes | implemented, smoke-tested, **no accuracy** |
| QORGAU-Vision-Nano s8/s16/s32 | same | same, configurable stride/width | implemented, latency-only |
| YOLOX-Nano (official) | CSPDarknet-Nano + PAN, COCO-pretrained | decoupled heads, stride 8/16/32, 80 classes | checkpoint audited; **training integration not implemented** |

Architecture decision: `docs/decisions/0009-detector-architecture.md`.

## 2. Verified properties

| Item | Result |
| --- | --- |
| ImageNet backbone weights actually load | verified: pretrained vs fresh params differ (test) |
| Official YOLOX checkpoint structure | verified: 642 tensors, 80-class head, ≈0.93 M tensors-with-BN scalars, `head.cls_convs`/`reg_convs` present |
| Target assignment | centre-cell, ltrb/stride; collisions resolved to the smallest box and counted |
| Overlap handling | one prediction per cell; 60 synthetic objects → up to 96 collisions/epoch batch-sum in the smoke (dense overlap) |
| Box regression | SmoothL1 on ltrb in stride units, positives only |
| Negative sampling | all cells are negatives with BCE; positive weight 4.0; no focal loss or hard-negative mining |
| Augmentation labels | tested for flip, small-object, occlusion, perspective, low-light; boxes clipped and ≥2 px |
| Validation metrics | COCO-style mAP50, mAP50-95, P/R, size-stratified recall (new, tested) |
| Checkpoint selection | **validation mAP50** (mAP50-95 tie-break); loss is never used |
| Resume | `--resume auto` restores model/optimizer/scheduler/epoch/best mAP (verified) |
| ONNX export parity | max abs diff 4.3–5.7e-06 (tested) |
| CPU epoch (5 images, batch 2, incl. mAP) | 1.0–1.9 s |

## 3. Loss and metrics

```
loss = BCE(objectness, weight=4 for positives)
     + (SmoothL1(ltrb) + BCE(classes)) / positives
```

* Objectness is class-agnostic; classes are independent sigmoids (multi-label).
* Validation loss is a diagnostic; checkpoint selection uses mAP only.
* mAP matching: greedy by score, IoU ≥ threshold; AP with 101-point interpolation;
  mAP50-95 over 0.50:0.05:0.95.
* Size strata: small < 32², medium 32²–96², large > 96² (areas in original pixels
  after mapping back from letterbox).

## 4. Known gaps (must be fixed before trusting a trained model)

1. **YOLOX transfer not wired**: the primary architecture needs the Apache-2.0 YOLOX
   training code. This is the largest integration risk for the GPU pilot.
2. **Single-object-per-cell**: two vehicles whose centres fall in the same cell
   collapse to one (smallest wins). Dense traffic will under-label; stride-8/multi-
   scale YOLOX mitigates this.
3. **Loss is not IoU-based**: no GIoU/CIoU regression loss; localisation quality may
   lag a modern YOLO loss.
4. **No focal loss / hard-negative mining**: ~676 cells per image with few positives;
   the fixed positive weight is unvalidated at scale.
5. **mAP on synthetic smoke is zero** (untrained); this proves plumbing, not quality.
6. **Dataset licensing**: Open Images cannot be verified per image from official
   metadata; VisDrone/UA-DETRAC/BDD100K are non-commercial/research-only. No
   commercial-safe *traffic-camera* corpus has been acquired.

## 5. Stop rules for the pilot

Stop and report if any of these occur:

* projected cost exceeds the approved budget (`scripts/v1_3_1_budget.py`);
* validation mAP stays 0 after 2 epochs (likely label/metric bug);
* checkpoint cannot be resumed or best checkpoint is selected by loss;
* GPU epoch time makes 20 epochs exceed the budget;
* dataset license or scene-disjointness cannot be verified.
