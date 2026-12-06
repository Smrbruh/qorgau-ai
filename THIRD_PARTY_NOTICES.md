# Third-party notices

QORGAU AI is built on the following open-source components and uses the following
media/data artifacts. Licenses were verified on **2026-11-30** from the upstream
repositories and installed package metadata. This file must be updated whenever a
dependency, model or media asset is added.

## V3 research dependencies

The optional offline research tooling pins ONNX 1.17.0 (Apache-2.0),
pycocotools 2.0.10 (BSD-2-Clause) and TrackEval 1.3.0 (MIT). TrackEval is
optional and its full installation brings in the OpenCV GUI wheel. Use the
separate tracking evaluation environment in the runbook. Dataset, upstream
checkpoint and derived-weight rights are recorded separately in the
[V3 sources manifest](research/v3/sources.json).

## Runtime dependencies

| Component | Version | License | Source |
| --- | --- | --- | --- |
| Python | 3.11.9 | PSF-2.0 | https://www.python.org |
| NumPy | 2.1.3 | BSD-3-Clause | https://github.com/numpy/numpy |
| OpenCV (opencv-python-headless) | 4.10.0.84 | Apache-2.0 | https://github.com/opencv/opencv-python |
| ONNX Runtime | 1.20.1 | MIT | https://github.com/microsoft/onnxruntime |
| PyYAML | 6.0.2 | MIT | https://github.com/yaml/pyyaml |

OpenCV wheels bundle an FFmpeg build; see the OpenCV wheel license files for the
exact FFmpeg configuration. FFmpeg is **not** linked or invoked directly by this
project; the standalone `ffmpeg` binary found on the development machine is used only
for manual media inspection and is not a runtime dependency.

## Development / test dependencies

| Component | Version | License |
| --- | --- | --- |
| pytest | 8.3.3 | MIT |
| Playwright (optional browser verification) | 1.65.2 | Apache-2.0 |
| ruff | 0.7.4 | MIT |

## Models

| Model | Version | License | Provenance |
| --- | --- | --- | --- |
| YOLOX-Nano (COCO-80, 416x416, ONNX) | weights tag `0.1.1rc0` | Apache-2.0 | Official Megvii ONNX release at https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0. Copyright Megvii Inc. See https://github.com/Megvii-BaseDetection/YOLOX/blob/e1052df71842031413f6030723c3607b839c80ce/LICENSE |
| RT-DETRv2-R18 (opt-in pilot annotation) | ONNX revision `936f90b6a476c6da4dfe053fc521af55285976ba` | Apache-2.0 | [Upstream code](https://github.com/lyuwenyu/RT-DETR), [Peking University weights](https://huggingface.co/PekingU/rtdetr_v2_r18vd), [ONNX Community export](https://huggingface.co/onnx-community/rtdetr_v2_r18vd-ONNX/tree/936f90b6a476c6da4dfe053fc521af55285976ba) |
| OpenCV frontal-face cascade | OpenCV wheel data | Intel Open Source Computer Vision Library license | [Asset and license header](https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_frontalface_default.xml) |
| OpenCV Russian plate cascade | OpenCV wheel data | OpenCV distribution terms | [Asset](https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_russian_plate_number.xml), [OpenCV license](https://github.com/opencv/opencv/blob/4.x/LICENSE) |

The standalone ONNX files are acquired separately. The manifests under `models/`
record their expected SHA-256 and provenance.

## Algorithms (implemented, not vendored)

| Algorithm | Reference | License | Notes |
| --- | --- | --- | --- |
| ByteTrack | Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022, arXiv:2110.06864 | MIT (reference implementation) | Re-implemented from the paper/design in `src/qorgau/vision/tracker.py`; no upstream code copied |
| Hungarian / shortest augmenting path assignment | Kuhn-Munkres / Jonker-Volgenant (classical) | Public domain algorithm | Implemented from the algorithm description in `src/qorgau/vision/assignment.py` |
| YOLOX decode / letterbox conventions | Megvii YOLOX `demo/ONNXRuntime` | Apache-2.0 | Conventions re-implemented; no source copied |

## Media and data

| Asset | License | Redistributed? | Attribution |
| --- | --- | --- | --- |
| `tests/fixtures/street_traffic_cc0.jpg` | CC0 1.0 Universal | **Yes**, in this repository | Wikimedia user Eminence190 ("Own work"), credited in `tests/fixtures/README.md` |
| Validation clip "Changing lanes in Gothenburg ubt.ogv" | CC BY 3.0 | **No** (downloaded locally, git-ignored) | © 2009 Wikimedia user Tsca, https://commons.wikimedia.org/wiki/File:Changing_lanes_in_Gothenburg_ubt.ogv |
| COCO dataset (training data of the pretrained weights) | Annotations CC BY 4.0; images under their original Flickr licenses | No | https://cocodataset.org/#termsofuse |

The parking-lot gallery captures contain frames from Supercircuits' automated
camera demonstration. Wikimedia Commons labels the source as public domain.
The V2.4 still includes QORGAU overlays and privacy masks. The raw video file
is provisioned locally. [Media provenance](https://commons.wikimedia.org/wiki/File:BLK-HDPTZ12_Security_Camera_Parking_Lot_Surveillance_Video.webm)

UVH-26 was used for four-class fine-tuning. AIM at the Indian Institute of
Science lists the dataset under CC BY 4.0. QORGAU filtered and mapped labels to
its runtime taxonomy. UVH-26 data and learned weights are excluded from the
showcase, and underlying image and derived-weight rights remain under review.
[Dataset card](https://huggingface.co/datasets/iisc-aim/UVH-26) · [Technical report](https://arxiv.org/abs/2511.02563)

## Project license

This repository currently has **no license file**. The upstream repository
(`Smrbruh/qorgau-ai`) did not contain one at the start of this work, and adding a
license is an owner decision, not an engineering one. Recommended: **Apache-2.0**,
which is compatible with the model and all dependencies above.

Until a license is chosen, the code is "all rights reserved" by its authors, while
the third-party components above remain under their respective licenses.
