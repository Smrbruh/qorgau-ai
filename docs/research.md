# Technical research — component selection for P0/P1

Status: research completed 2026-11-30. Every license and repository fact below was
checked against the upstream source on that date; nothing here is inferred from
memory without saying so. Performance numbers quoted from upstream are marked
*reported by the authors* and were **not** re-measured by this project. The only
numbers measured by this project are in `reports/p1-report.md` and
`artifacts/benchmark_*.json`.

## 1. Method

* Candidate components were limited to free, openly licensed projects that can run
  fully offline on CPU.
* Code license and model-weight license were checked **separately**: a permissive
  repository does not automatically license its checkpoints, and vice versa.
* Deployment target matters: a government pilot in Kazakhstan must be able to
  install and run the system without paid licenses or cloud calls. Copyleft
  licenses (GPL/AGPL) are therefore treated as a deployment risk, not just a
  legal footnote.
* Verified via GitHub REST API (`/repos/{owner}/{repo}`: `license.spdx_id`,
  `pushed_at`) and the projects' own README/LICENSE files, plus PyPI metadata for
  installed packages.

## 2. Vehicle detectors

| Candidate | Params | Reported COCO AP | ONNX / CPU fit | Code license | Weights | Maintenance (last push) |
| --- | --- | --- | --- | --- | --- | --- |
| **YOLOX-Nano** | 0.91 M | 25.8 @416 (YOLOX model zoo) | Official `tools/export_onnx.py`; single 416x416 forward; 3.5 MiB ONNX | Apache-2.0 | Released in the same repo (`0.1.1rc0` tag) | Active, 2025-06-08 |
| YOLOX-Tiny | 5.06 M | 32.8 @416 | Same export path, still CPU-viable | Apache-2.0 | Same repository | Active |
| YOLOX-S | 9.0 M | 40.5 @640 | Same export path, ~2-3x Nano compute | Apache-2.0 | Same repository | Active |
| RT-DETR (R18/R34/R50) | ~20 M+ | Higher accuracy class | DETR-style, heavier; not CPU-first; export via Paddle/ONNX is multi-step | Apache-2.0 (PaddleDetection) | PaddleDetection model zoo | Active, 2026-05-28 |
| Ultralytics YOLOv8n | ~3.2 M | ~37 AP | Easy export, good CPU speed | **AGPL-3.0** | Distributed under AGPL | Active |

Notes and reasoning:

* **YOLOX** is anchor-free, decoupled-head, with a clean single-tensor output and a
  maintained ONNX Runtime demo (`demo/ONNXRuntime`). Apache-2.0 removes deployment
  friction for a government pilot. The Nano variant is the only one in the family
  that comfortably fits an unknown low-power CPU box.
* **RT-DETR** is technically attractive (no NMS, strong accuracy) but is 1.5-2
  orders of magnitude heavier than Nano, its reference implementation is tied to
  PaddlePaddle, and the ONNX route adds toolchain risk. It stays an *optional
  comparison*, not a P1 dependency. (The Ultralytics RT-DETR implementation is
  AGPL-3.0 and was excluded.)
* **Ultralytics YOLOv8/YOLO11** was excluded on licensing grounds: AGPL-3.0 is
  incompatible with a closed-source government deployment without a commercial
  license. This is a deliberate, recorded exclusion, not an oversight.
* YOLOX's COCO classes do include `car`, `motorcycle`, `bus` and `truck`, which is
  exactly the vehicle set the case needs. No class is claimed that the model does
  not have (no "van", no "minibus", no license-plate class).

## 3. Multi-object trackers

| Candidate | License | Association | CPU cost | Appearance model | Maintenance (last push) |
| --- | --- | --- | --- | --- | --- |
| **ByteTrack** | MIT | Two-stage: high-score then low-score IoU, Kalman + optimal assignment | ~1-2 ms/frame for tens of tracks (measured: 1.38 ms mean) | Not required | 2024-06-19 |
| SORT | **GPL-3.0** | Single-stage IoU + Kalman | Very low | No | 2023-11-28 |
| BoT-SORT | MIT | ByteTrack-style + camera-motion compensation + optional ReID | Higher (CMC + ReID network) | Optional | 2024-08-08 |

* **ByteTrack** is selected: MIT, no appearance embeddings (which also keeps the
  privacy surface small — no re-identification features of people or vehicles are
  computed), and its second association stage is precisely what keeps ids stable
  when a detector briefly drops confidence.
* **SORT** is a fine baseline but GPL-3.0 makes it a poor fit for a product that a
  government department may redistribute or integrate. It was rejected on
  licensing, not on quality.
* **BoT-SORT** would help with a moving camera (pan/tilt/zoom), which we do not
  have evidence for yet. It is deferred until camera specifications are known; the
  added ReID model would roughly double CPU cost and introduce biometric-adjacent
  feature extraction we do not need for stationary-vehicle detection.

## 4. Inference runtimes

| Runtime | License | Windows | Linux | Notes |
| --- | --- | --- | --- | --- |
| **ONNX Runtime 1.20.1** | MIT | wheels | wheels | Single dependency, CPU EP, thread control, no model conversion step; verified locally |
| OpenVINO | Apache-2.0 | yes | yes | Often faster on Intel CPUs, but adds a second runtime and a model-conversion step; deferred as an optional backend |
| PyTorch CPU | BSD-3-Clause | yes | yes | Needed only to *export* weights, not to run the product; ~200 MB+ dependency and slower inference |

ONNX Runtime is the primary backend. The detector is written against ONNX Runtime
only; a different backend would be a new `Detector` implementation behind the same
contract, never a silent fallback.

## 5. Video I/O

| Option | License | Role |
| --- | --- | --- |
| **OpenCV `VideoCapture`/`VideoWriter`** (via `opencv-python-headless`) | Apache-2.0 | Decode files/cameras/streams, write annotated MP4, resize/letterbox |
| FFmpeg CLI | LGPL-2.1+ (GPL if built with GPL components; the dev machine has a GPL `full_build`) | Optional offline transcoding/verification only; **not** a runtime dependency and never bundled |

`opencv-python-headless` ships its own FFmpeg build and works on servers without a
display. A GUI build (`opencv-python`) is needed only for the optional live
preview; the code detects its absence and raises a clear error instead of crashing.

## 6. License matrix (code vs weights vs data)

| Artifact | License | Commercial / government use | Redistribution |
| --- | --- | --- | --- |
| YOLOX source + Nano/Tiny/S checkpoints | Apache-2.0 | Permitted with NOTICE | Permitted with NOTICE |
| This ONNX export (HF `hr16/yolox-onnx`) | Apache-2.0 (repository tag) | Permitted | Permitted; provenance caveat in `models/README.md` |
| ByteTrack source | MIT | Permitted | Permitted with copyright notice |
| ONNX Runtime | MIT | Permitted | Permitted |
| OpenCV / opencv-python | Apache-2.0 | Permitted | Permitted |
| NumPy | BSD-3-Clause | Permitted | Permitted |
| COCO dataset (training data of the weights) | Annotations CC BY 4.0; images per-image Flickr licenses | Used indirectly through the pretrained weights; not redistributed | Not redistributed by this project |
| Validation clip "Changing lanes in Gothenburg" | CC BY 3.0 | Usable with attribution | Permitted with attribution; **not committed** |
| Test fixture `street_traffic_cc0.jpg` | CC0 1.0 | Permitted | Permitted (committed, credited) |

Our own code in this repository: **license pending owner approval** (the upstream
repository had no LICENSE file). Recommended: Apache-2.0, to match the model and
avoid mixed-license friction. See `README.md` and `THIRD_PARTY_NOTICES.md`.

## 7. Rejected / deferred options

| Option | Why not now |
| --- | --- |
| Ultralytics YOLO (AGPL-3.0) | AGPL contaminates a proprietary/government deployment |
| SORT (GPL-3.0) | Copyleft on the tracking implementation |
| BoT-SORT | Adds CMC + ReID cost; no evidence of moving/PTZ cameras yet |
| DeepSORT / ReID trackers | Appearance embeddings cost CPU and create a re-identification capability we do not need |
| YOLOX-S/Tiny as default | More accurate, but 5-10x the parameters; Nano leaves headroom for P2 reasoning on the same CPU |
| OpenVINO backend | Second runtime to maintain; revisit after pilot hardware is known |
| TensorRT / CUDA | No GPU available on the reference machine; optional acceleration only |
| Cloud inference (any) | Prohibited by project constraints |

## 8. Sources (accessed 2026-11-30)

* YOLOX — https://github.com/Megvii-BaseDetection/YOLOX (Apache-2.0; latest release 0.3.0, 2022-04-22; last push 2025-06-08); paper arXiv:2107.08430.
* YOLOX ONNX demo — https://github.com/Megvii-BaseDetection/YOLOX/tree/main/demo/ONNXRuntime.
* YOLOX-Nano ONNX artifact — https://huggingface.co/hr16/yolox-onnx (license tag `apache-2.0`).
* ByteTrack — https://github.com/ifzhang/ByteTrack (MIT; last push 2024-06-19); paper arXiv:2110.06864.
* SORT — https://github.com/abewley/sort (GPL-3.0).
* BoT-SORT — https://github.com/NirAharon/BoT-SORT (MIT).
* ONNX Runtime — https://github.com/microsoft/onnxruntime (MIT); PyPI metadata for 1.20.1.
* OpenVINO — https://github.com/openvinotoolkit/openvino (Apache-2.0).
* OpenCV — https://github.com/opencv/opencv (Apache-2.0).
* PaddleDetection / RT-DETR — https://github.com/PaddlePaddle/PaddleDetection (Apache-2.0).
* PyTorch — https://github.com/pytorch/pytorch (BSD-3-Clause).
* COCO — https://cocodataset.org/#termsofuse.
* Validation clip — https://commons.wikimedia.org/wiki/File:Changing_lanes_in_Gothenburg_ubt.ogv (CC BY 3.0).
* Test fixture — see `tests/fixtures/README.md` (CC0 1.0).
