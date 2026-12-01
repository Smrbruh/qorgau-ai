# V2.0 — Real data and pretrained vision recovery readiness

**Status: data readiness PARTIAL; model replacement BLOCKED; YOLOX fine-tuning is the
only viable next step.** Branch `research/v2-0-data-engineering`. No GPU, no training,
no bulk downloads. Raw data and weights remain outside Git.

## 1. Upstream verification

| Source | License (primary) | Size / content | Verdict |
| --- | --- | --- | --- |
| **UVH-26** ([dataset](https://huggingface.co/datasets/iisc-aim/UVH-26), [models](https://huggingface.co/iisc-aim/UVH-26)) | Dataset **CC BY 4.0**; models **Apache-2.0** | 26,646 1080p frames from ≈2,800 Bengaluru Safe City CCTV cameras; 14 classes; ≈1.8 M boxes; MV and STAPLE consensus; ≈82 GB full images (estimate from sampled 2–4.5 MB files) | **Primary training source.** Underlying police-camera imagery rights are not independently documented beyond IISc's CC BY grant; legal review still advised |
| **HVSD** ([Mendeley](https://data.mendeley.com/datasets/zdgmdg7p25/1)) | **CC BY 4.0** (DataCite) | Highway videos (sunny/night/rain) + annotations "processed by the new Geo-Heinz Mean Corner Detection Algorithm" | **Temporal evaluation BLOCKED as independent**: labels are algorithm-generated, not human-validated. Usable only as a diagnostic |
| **NDISPark** ([Zenodo](https://zenodo.org/records/6560823)) | **ODC-BY 1.0** | 118.2 MB, ~250 images, 7 cameras, manual masks/boxes, day+night parking | Usable; parking not highway, secondary |
| **MetaPKLot** ([HF](https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset)) | `license: other` (unverified) | 2.27 M samples, parking occupancy | Not cleared; excluded |
| **MRTMD** ([GitHub](https://github.com/OVD-Labs/MRTMD)) | **MIT** | 3,733 images, 70,506 objects, visible license-plate labels; repo ≈24 GB | Not used: plate labels are privacy-sensitive and data is large |

UVH-26 camera metadata: the annotation JSON exposes only `id/file_name/width/height/license`.
There is **no camera id**, so camera-disjoint spliting is not possible from official
metadata; only image-level splits are defensible. The full dataset was **not**
downloaded (5.53 GB disk free).

## 2. Frozen UVH-26 evaluation subset

`scripts/v2_0_uvh_eval.py` deterministically selected 40 validation images (438 boxes)
by SHA-256 of image id, downloaded only those images (129.8 MB), and froze
`reports/v2_0-uvh-eval-manifest.json` with per-image SHA-256 before inference. This is
an image-level subset of UVH-26's own validation split; it is independent of
production training (COCO), but not camera-disjoint.

Production YOLOX-Nano measured once on it (RGB/centered, no tuning):

| Metric | Value |
| --- | --- |
| mAP50 | **0.220** |
| mAP50-95 | **0.116** |
| P / R / F1 at score 0.05 | .267 / .370 / .310 |
| P / R / F1 at production 0.35 | .658 / .114 / .195 |
| Small-object recall (min side <32 px) | **0/10 = 0.0** |
| Occluded recall (GT ≥30 % covered by another GT box; proxy) | 0.034 (4/119) |
| Latency (mean / p95, host loaded) | 80.4 / 112.1 ms |

The low recall and small-object result confirm a large **domain gap** between
COCO-pretrained YOLOX-Nano and Indian CCTV traffic; preprocessing alone will not close it.

## 3. DAMO-YOLO-T screening (BLOCKED)

Downloaded the official checkpoint (69.3 MB, Apache-2.0 models): 8,630,001 parameters,
14-class GFL head across 3 scales (`head.gfl_cls.*` 14 channels, `head.gfl_reg.*` 68),
PyTorch state dict only. No ONNX file is published; running it requires the
DAMO-YOLO/PyTorch architecture and export code. Its preprocessing is not documented in
the model repository (config fetch 404). **Runtime/ONNX comparison is BLOCKED**, and
direct replacement is risky on CPU: 9.5× YOLOX-Nano parameters (8.63 M vs 0.90 M) and
69 MB vs 3.66 MB, with no measured N100 latency.

## 4. Decision: fine-tune, do not replace

1. **YOLOX-Nano fine-tuning on UVH-26 is the recommended path.** It reuses the existing
   verified trainer, the smallest CPU model, and a measured 4-class mapping.
2. **Direct DAMO-YOLO-T replacement is BLOCKED** until ONNX export, preprocessing parity
   and N100 latency are verified; its size also threatens the 15 FPS budget.
3. **Distillation is second-stage only**: it needs a trained teacher, more GPU time and
   a validated evaluation scene; not justified before a fine-tune baseline exists.

## 5. YOLOX trainer preparation

* `scripts/v2_0_convert_uvh.py`: UVH-26 COCO → 4-class COCO for the official trainer.
  Mapping: car←{Hatchback,Sedan,SUV,MUV,Van}; motorcycle←{Two-wheeler,Three-wheeler};
  bus←{Bus,Mini-bus,Tempo-traveller}; truck←{Truck,LCV,Other}; Bicycle excluded.
  Verified on the full UVH val JSON: 5,297 images, **62,746** kept boxes
  (car 13,642; motorcycle 40,678; bus 2,339; truck 6,087), 751 bicycles excluded.
* `training/yolox_exp/qorgau_uvh26_4cls.py`: official YOLOX-Nano 4-class experiment,
  416 px, depthwise, AMP-ready.
* Manifest `reports/v2_0-uvh26-conversion.json`; converter tests verify mapping,
  bicycle exclusion, license propagation and the explicit `camera_disjoint: false`.
* Camera-disjoint splits: **not possible** with UVH-26 metadata; do not claim them.

## 6. GPU plan (not provisioned)

Budget first pilot **$3–5**, hard stop $7. One-epoch timing gate before the full run:

```bash
python -m yolox.tools.train -f training/yolox_exp/qorgau_uvh26_4cls.py \
  -d 1 -b 16 --fp16 -o -c artifacts/v1_3_2/yolox_nano_4cls_init.pth --epochs 1
python scripts/v1_3_1_budget.py --epoch-seconds <measured> --epochs 20 \
  --hourly-rate <rate> --budget 3.00
```

Then 20 epochs, export ONNX, evaluate on the frozen UVH subset (different images from
training), and only then consider DAMO or distillation. No instance was created.

## 7. Blockers and limits

1. **HVSD cannot be used as independent temporal validation** (algorithm-generated labels).
2. **No camera metadata** in UVH-26 → no camera-disjoint split; physical-scene leakage
   remains possible within the image-level split.
3. UVH-26 underlying police-camera rights require legal review; CC BY 4.0 is IISc's grant.
4. DAMO-YOLO-T ONNX/CPU compatibility unverified; no latency measured.
5. Only 40 evaluation images (438 boxes); mAP is diagnostic with wide uncertainty.
6. Full UVH-26 (~82 GB) was not downloaded; disk free is 5.53 GB.
7. No GPU/training; accuracy claims beyond this diagnostic are not made.

## 8. Reproduce

```bash
python scripts/v2_0_uvh_eval.py --limit 40
python scripts/v2_0_convert_uvh.py --coco artifacts/v2_0/uvh_val_mv.json \
  --output-dir artifacts/v2_0/uvh26_yolox --data-root UVH-26-Val/data --split val
python -m pytest tests/unit/test_v2_0_uvh.py -q
```
