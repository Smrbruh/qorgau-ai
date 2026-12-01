# Model selection â€” P1 vision core

Decision date: 2026-11-30. Owner: engineering (P0/P1). Status: **accepted**.

## Decision

| Layer | Selection | Exact artifact |
| --- | --- | --- |
| Detector | **YOLOX-Nano**, 416x416, COCO-80 | `yolox_nano.onnx`, 3,659,407 bytes, SHA-256 `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d` |
| Tracker | **ByteTrack**, in-repo implementation (MIT-compatible, no copyleft dependency) | `src/qorgau/vision/tracker.py` |
| Inference | **ONNX Runtime 1.20.1**, `CPUExecutionProvider`, 4 intra-op threads (auto) | `src/qorgau/vision/detector.py` |
| Video I/O | **OpenCV 4.10** (`opencv-python-headless`) | `src/qorgau/vision/sources.py` |
| Runtime | Python 3.11, fully offline after weight acquisition | `pyproject.toml` |

## Why YOLOX-Nano

1. **License**: Apache-2.0 for both code and released checkpoints. Compatible with
   a government pilot and with redistribution; no AGPL/GPL contamination.
2. **Size and CPU fit**: 0.91 M parameters, 3.5 MiB ONNX. Measured on the
   reference machine (4 logical cores, no GPU): **20.0 processed FPS** at 416x416
   with every frame processed, mean end-to-end 48.9 ms (`reports/p1-report.md`).
   That exceeds the 10 FPS objective with ~2x headroom while leaving CPU for P2
   spatio-temporal reasoning.
3. **Accuracy is adequate for the task's scale**: the case is about vehicles
   stopping in a yellow-line zone, seen by a fixed camera at tens of metres. Nano's
   published COCO AP (25.8 @416, *reported by the authors*) is low, and it does miss
   small/distant cars â€” measured and documented in the P1 report. It detects the
   near-field vehicles that matter for a stop event, and it is the variant that can
   run on unknown low-end hardware.
4. **Clean export and integration**: single NCHW input, single `(1, 3549, 85)`
   output, no anchors, no dynamic shapes, official ONNX Runtime demo. Decode
   constants (`strides 8/16/32`, `exp(tw)`, `obj*cls`) are validated against the
   graph at load time, so a wrong artifact fails loudly instead of silently
   producing garbage boxes.

## Why not the alternatives

| Alternative | Reason not selected |
| --- | --- |
| YOLOX-Tiny (5.06 M) | Higher accuracy (32.8 AP reported) but ~5x parameters. It is the documented fallback if pilot footage shows Nano misses too many vehicles; the manifest and detector already support adding it. |
| YOLOX-S (9.0 M, 640) | Too heavy for CPU-first unknown hardware; 640 input roughly doubles inference cost. |
| RT-DETR | Higher accuracy class but far heavier, Paddle-based export, not CPU-first. Kept as an optional comparison only. |
| Ultralytics YOLOv8n/YOLO11n | **AGPL-3.0** â€” unacceptable for a closed government deployment without a commercial license. |
| PP-YOLOE / YOLOv5 | Either Paddle toolchain or GPL-adjacent licensing (YOLOv5 is GPL-3.0 in its Ultralytics lineage); both add integration risk. |

## Why ByteTrack

* MIT, no copyleft dependency, and an implementation we can test and audit locally.
* Uses only IoU + Kalman + optimal assignment â€” **no appearance embeddings**, so the
  system does not build a re-identification capability it does not need (privacy).
* Second-stage association on low-score detections is exactly what stops id churn
  when the detector's confidence dips (measured: 1.38 ms mean tracking cost/frame).
* Per-source, session-scoped ids. No cross-camera identity is inferred or stored.

The implementation follows the paper's two-stage design (Zhang et al., ECCV 2022,
arXiv:2110.06864) and adds two documented deviations: confirmation after
`min_hits` observations, and a lost window counted in processed frames. See
`docs/decisions/0002-tracker.md` and the module docstring.

## Class mapping

`yolox_nano` outputs COCO-80 in the standard YOLOX order (`detector.COCO80_CLASSES`).
The project filters to:

| COCO id | Name | Used in P1 |
| --- | --- | --- |
| 2 | car | yes |
| 3 | motorcycle | yes |
| 5 | bus | yes |
| 7 | truck | yes |

No other class is claimed. Vans are detected as `car`/`truck` depending on
appearance; there is no `van` class in COCO and the system does not pretend there
is.

## Known detector limitations (measured, not assumed)

* **Night footage with headlights only**: 0 detections on the 1080p night clip we
  first sampled (`data/raw/avtocesta.webm`, since deleted). Nano was not trained for
  glare-dominated night scenes; this is a real limitation for 24/7 operation.
* **Small distant objects**: at 640x480 the highway traffic in the validation clip
  yields 3-7 detections/frame; distant queue tail-back is largely missed. A 416
  input on a 1080p camera view will lose small objects. Mitigation options for P2:
  crop/ROI-zoom on the yellow-line zone, higher input resolution, or YOLOX-Tiny.
* **NMS and dense queues**: vehicles that overlap heavily in a queue can merge or
  drop. Not resolved in P1; P2's queue-aware analysis must tolerate missing boxes.

## If the decision must change

1. Add the new artifact to `models/manifest.json` with license, URL, SHA-256, input
   size and class mapping (do not hardcode paths).
2. Implement the decode only if the model family differs; YOLOX Tiny/S reuse the
   same detector with a different `input_size` and manifest entry.
3. Re-run `python -m qorgau benchmark` and update `reports/p1-report.md`; never
   copy upstream numbers into our tables.

### Official ONNX and checkpoint export

P5.1 verified the published `0.1.1rc0` ONNX asset byte-for-byte against the prior
manifest. The downloader now uses that official release. The tag resolves to
`e1052df71842031413f6030723c3607b839c80ce`. The official `yolox_nano.pth` downloaded
from the same release has SHA-256
`cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b`.
[Megvii release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)

An independent CPU rebuild is still pending. The tagged exporter uses the
historical private `torch.onnx._export` entry point and optional ONNX simplification.
Use a separately pinned CPU export environment. For a modern PyTorch toolchain,
port that call to the public legacy export path and record all dependency versions.
Use YOLOX-Nano at 416Ã—416, a static batch of one, opset 11, and
`model.head.decode_in_inference = False`. First produce a graph with
`--no-onnxsim` to isolate exporter and simplifier effects. Export dependencies
belong outside the application environment.
[Tagged exporter](https://github.com/Megvii-BaseDetection/YOLOX/blob/e1052df71842031413f6030723c3607b839c80ce/tools/export_onnx.py)

Keep both artifacts and compare the single float32 NCHW input and raw
`(1, 3549, 85)` output. Compare numeric outputs on the same preprocessed real
frames, compare post-NMS detections and event replay, and run real-model tests
before accepting new graph bytes. Record both SHA-256 values, even if output
quality matches across exporter versions.

## V2.4 competition profiles

Legacy remains the default YOLOX-Nano detector. V2.4 adds three opt-in learned
profiles from V2.2/V2.3 fine-tuning. They use static BGR float32 input and a
decoded four-class output with the same runtime vehicle IDs. Performance is the
recommended competition profile after authorized provisioning. The learned
validation split was reused, and municipal accuracy remains blocked.
[Profile contracts](../models/README.md#v24-learned-profiles) · [Research](competition-research.md) · [Edge measurements](competition-validation.md#controlled-edge-benchmark)
