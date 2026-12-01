# ADR 0009 — Detector architecture for V1.3.1 training

* Status: accepted (training-plan decision; no production promotion)
* Date: 2026-12-01
* Context: pre-training scientific audit, `research/v1-3-1-training-audit`

## Context

The V1.3 foundation proposed a MobileNetV3-Small backbone with a fresh stride-16
head. Before spending GPU credits we compared it with the official pretrained
YOLOX-Nano detector (Apache-2.0, 904 481 parameters) and with stride-8/16 variants.

Measured on the N100 with ONNX Runtime (4 threads, 416×416, 3 interleaved rounds ×
15 runs after warm-up; accuracy not measured):

| Model | Params | ONNX size | Mean latency | FPS |
| --- | ---: | ---: | ---: | ---: |
| YOLOX-Nano, pretrained | 0.90 M | 3.66 MB | 20.2 ms isolated / 44.8 ms interleaved | 22–50 (load-dependent) |
| QORGAU s16 w64, untrained | 1.06 M | 4.28 MB | 23.9 ms | 41.9 |
| QORGAU s8 w64, untrained | 1.10 M | 4.43 MB | 30.6 ms | 32.6 |
| QORGAU s16 w128, untrained | 1.43 M | 5.76 MB | 35.3 ms | 28.3 |
| QORGAU s8 w128, untrained | 1.58 M | 6.35 MB | 55.0 ms | 18.2 |

Audit findings that drive the decision:

1. The fresh-head models are **untrained**; they have no detection accuracy, while
   YOLOX-Nano has measured COCO-derived vehicle detection (V1.2: precision .575,
   recall .575 on the research scene) and multi-scale strides 8/16/32.
2. The current training script cannot load the official YOLOX checkpoint: the
   checkpoint uses CSPDarknet + PAN + decoupled heads (642 tensors, 80-class head).
   Loading it requires the Apache-2.0 YOLOX model/training code, not our MobileNet
   wrapper.
3. Stride 8 is **slower**, not better, for this head design: the 52×52 head with 128
   channels costs 55 ms vs 24 ms at stride 16/w64. Small-object gains would have to
   justify a 2.3× inference cost; that is a training-time question, not an
   architecture win.
4. Target assignment drops overlapping objects (smallest box wins per cell); at
   stride 16 two vehicles whose centres fall in the same 16 px cell collapse to one.
   This is worse for dense traffic and argues for keeping stride-8/16 multi-scale as
   in YOLOX, not for a single coarse head.

## Decision

* **Primary:** fine-tune the **official pretrained YOLOX-Nano** with a 4-class head
  using the Apache-2.0 YOLOX training code, initialized from `yolox_nano.pth`
  (backbone + neck; head re-initialized for 4 classes). Two-stage transfer:
  frozen backbone for the first epoch(s), then full fine-tune.
* **Fallback:** QORGAU-Vision-Nano **stride-16, width-64** with a verified
  ImageNet-pretrained MobileNetV3 backbone, only if YOLOX integration is blocked by
  time; it is the fastest fresh-head variant and the smallest.
* **Rejected:** stride-8 fresh head (2.3× slower), stride-32 (weak for small
  vehicles), and any claim that an untrained architecture has accuracy.

## Consequences

* The GPU pilot must include a YOLOX training environment (official repo pinned to a
  commit, Apache-2.0) in addition to the pinned PyTorch stack.
* Success is judged solely by held-out detection mAP50/mAP50-95 and size-stratified
  recall on physical-scene-disjoint data, never by loss or by this latency table.
* The YOLOX fine-tune must exclude its COCO head weights and train a 4-class head;
  class mapping is car/motorcycle/bus/truck → 0/1/2/3.
* If the YOLOX environment cannot be reproduced within the $3–5 pilot budget, fall
  back to stride-16/w64 and report it as an unvalidated fresh-head experiment.
