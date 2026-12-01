# V2.4 research overview

[Project overview](../README.md) · [Validation and reproduction](competition-validation.md) · [Model provisioning](../models/README.md)

## Detector specialization

Bakdaulet Sotsial fine-tuned pretrained YOLOX-Nano for four traffic vehicle classes. The work covered data preparation, taxonomy design, experiment configuration and execution, checkpoint selection, resolution and non-maximum suppression (NMS) studies, ONNX export, artifact hashing and CPU integration. YOLOX is Megvii's upstream architecture. [Upstream YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) · [Detector architecture decision](decisions/0009-detector-architecture.md)

![Separate GPU research and local CPU deployment, from four-class data preparation through SHA-256-verified ONNX](assets/diagrams/training-pipeline.svg)

## Dataset and class mapping

UVH-26 was released by AIM at the Indian Institute of Science. Its dataset card lists CC BY 4.0 and describes Bengaluru Safe City camera frames. QORGAU selected an image-level subset and converted labels into a four-class YOLOX training set. The preserved pilot manifest records 1,200 training and 300 validation selections, with eight cross-split near-duplicates removed (six training, two validation). Final counts were **1,194 training images** and **298 validation images**. Camera IDs were unavailable and physical-scene independence was unverified. [UVH-26 dataset card](https://huggingface.co/datasets/iisc-aim/UVH-26) · [Dataset technical report](https://arxiv.org/abs/2511.02563)

| Learned class | UVH-26 source labels in the final pilot manifest | Runtime class ID |
| --- | --- | ---: |
| Car | Hatchback, Sedan, SUV, MUV, Van | 2 |
| Motorcycle | Two-wheeler | 3 |
| Bus | Bus, Mini-bus | 5 |
| Truck | Truck, LCV | 7 |
| Excluded | Three-wheeler, Tempo-traveller, Bicycle, Other | — |

The final archive preserves annotations and experiment records. The source images are absent. No raw imagery, annotations or learned weights are distributed with the showcase. Redistribution and municipal use require further review of the underlying image and derived-weight rights. [Third-party notices](../THIRD_PARTY_NOTICES.md)

## Self-managed GPU infrastructure

![Author-managed research instance with NVIDIA L4, 24 GB VRAM, PyTorch and CUDA, with a separate ONNX CPU deployment](assets/diagrams/training-infrastructure.svg)

The author provisioned and managed a rented NVIDIA L4 environment. The pilot log identifies the L4, the integration record reports 24 GB of GPU memory, and the archived package inventory records PyTorch 2.5.1 with CUDA 12.1. The submission records **8 vCPU and 32 GiB RAM**. The preserved package inventory does not independently establish the host CPU or RAM allocation. The deployed application uses ONNX Runtime's CPU provider and requires no training instance or cloud inference. [Integration record](../reports/v2_4-competition-readiness.md)

| Experiment | Completed epochs | Role |
| --- | ---: | --- |
| V2.1.1 | 20 | Executable transfer-learning pilot |
| V2.2 | 100 | Fine-tuning run selected for 416 and 640 deployment |
| V2.3 | 50 | Refinement run selected for 768 deployment |
| Total | **170** | Three separate experiments |

The three local research archives matched their accompanying SHA-256 files. Training logs show completion of the listed epochs. The deployed artifacts are static decoded ONNX, opset 17. The model manifest pins the selected files and byte counts. [Model manifest](../models/manifest.json)

## Detector validation

![Reused-split validation metrics grouped by Performance, Balanced and Precision](assets/diagrams/learned-validation.svg)

| Profile | Checkpoint | Input | NMS IoU | mAP@50 | mAP@50–95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Performance | V2.2 | 416 × 416 | 0.65 | 70.6% | 48.5% |
| Balanced | V2.2 | 640 × 640 | 0.65 | 77.6% | 55.7% |
| Precision | V2.3 | 768 × 768 | 0.50 | **78.6%** | **57.8%** |

These are PyTorch validation measurements. Checkpoint and parameter selection reused the validation split. Independent camera-disjoint V2.2/V2.3 test accuracy and real-video event accuracy remain unverified. ONNX load, shape and provider checks passed. V2.2 has an archived parity check, while final real-input PyTorch/ONNX numerical parity across the three selected artifacts remains unverified. [Integration record](../reports/v2_4-competition-readiness.md)

<details>
<summary>Complete resolution and NMS sweeps</summary>

Paired cells show mAP@50 / mAP@50–95, in percent. Values were transcribed from the final COCO summary in each preserved experiment log. These are separate sweeps on the same reused split.

| Input | V2.2 resolution sweep | V2.3 resolution sweep |
| ---: | ---: | ---: |
| 416 | 70.6 / 48.5 | 68.5 / 46.6 |
| 512 | 74.9 / 53.5 | 74.1 / 52.7 |
| 640 | 77.6 / 55.7 | 77.1 / 56.6 |
| 768 | 77.4 / 56.3 | 78.1 / 57.8 |
| 832 | 76.5 / 55.9 | 77.8 / 57.5 |
| 960 | 74.7 / 54.1 | 76.6 / 55.8 |

| NMS IoU at 768 | V2.2 NMS sweep | V2.3 NMS sweep |
| ---: | ---: | ---: |
| 0.40 | 77.8 / 56.2 | 78.2 / 57.7 |
| 0.50 | 77.9 / 56.3 | 78.6 / 57.8 |
| 0.55 | 77.7 / 56.2 | 78.4 / 57.8 |
| 0.60 | 77.6 / 56.3 | 78.2 / 57.8 |
| 0.65 | 77.4 / 56.3 | 78.1 / 57.8 |
| 0.75 | 76.3 / 56.4 | 77.0 / 57.7 |

</details>

## Deployment trade-off

![Three learned profiles plotted by reused-split mAP@50 and separately measured Intel N100 application FPS](assets/diagrams/deployment-tradeoff.svg)

Performance is the recommended opt-in demo profile after authorized weights are provisioned. Balanced and Precision increase validation mAP and decrease measured CPU throughput. Legacy remains the default. The plot excludes Legacy because this validation protocol has no comparable Legacy mAP. [Controlled edge benchmark](competition-validation.md#controlled-edge-benchmark)

## Historical vision and AST-VDE

Two separate research lines measured different outcomes. P5.1 improved controlled Intel N100 application throughput from **10.84 to 16.16 FPS**. For event reasoning, P5.2 measured B4 **F1 0.690** on held-out synthetic stress cases. The fresh locked P5.2.1 synthetic comparison measured **0.711 B4 vs 0.854 experimental event F1**, with a paired gain of **+0.143** and a 95% CI of **[0.109, 0.179]**. Original B4 remains default. [P5.1 optimization](../reports/p5_1-optimization.md) · [P5.2 stress study](../reports/p5_2-scientific-hardening.md) · [P5.2.1 locked context study](../reports/p5_2_1-context.md)

[![Historical paired N100 throughput comparison](assets/diagrams/throughput.svg)](../reports/p5_1-optimization.md)

[![Historical locked synthetic comparison of B4 and experimental event F1](assets/diagrams/synthetic-context.svg)](../reports/p5_2_1-context.md)

<details>
<summary>Earlier studies and evidence trail</summary>

- [V1 independent recording study](../reports/v1-real-world-validation.md) and [V1.1 failure attribution](../reports/v1_1-root-cause.md) document limited recorded evaluation and observation censoring.
- [V1.2 detector and tracker recovery](../reports/v1_2-vision-recovery.md) measures one fresh SVMOT scene for an earlier recipe.
- [V1.3.1 training audit](../reports/v1_3_1-training-audit.md), [YOLOX transfer pilot](../reports/v1_3_2-yolox-training.md) and [V1.3.5 research closure](../reports/v1_3_5-research-closure.md) describe architecture selection and the earlier exposed-scene diagnostics.
- [P5.5 release gate](../reports/p5_5-validation.md) documents an earlier bounded recording and the municipal data blocker.

</details>
