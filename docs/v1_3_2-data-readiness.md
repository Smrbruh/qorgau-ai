# V1.3.2 data readiness (audit)

Primary-source license review is in [`v1_3-dataset-inventory.md`](v1_3-dataset-inventory.md).
This page records the V1.3.2 verdict against the two training needs.

## 1. Training corpus (vehicle detection)

| Source | License status | Usable for a shipped model? |
| --- | --- | --- |
| Open Images V7 | images CC BY 2.0 (corpus-level), annotations CC BY 4.0 | **Supplement only**: no per-image license field; generic web images |
| VisDrone DET/VID | CC BY-NC-SA 3.0, academic use only | No (non-commercial) |
| UA-DETRAC | research-only, registration | No |
| BDD100K | non-commercial; commercial requires permission | No |
| COCO | annotations CC BY 4.0; per-image Flickr licenses vary | Per-image review required |

Bounded acquisition is implemented by `scripts/v1_3_openimages.py`: it selects
vehicle images, writes a plan with URLs and license status, and refuses to download
without `--i-have-license-review`. No dataset was downloaded for this phase.

## 2. Independent traffic-camera validation

**BLOCKED.** No dataset found with (a) permissively licensed traffic-camera imagery,
(b) physical-scene identifiers, and (c) usable vehicle/stationary annotations. Open
Images cannot substitute: it has no scenes, no temporal stationarity, and no
traffic-camera viewpoint guarantee. Reporting event/detection accuracy from Open
Images alone would be misleading, so no accuracy run was performed.

## 3. What is ready

* `scripts/v1_3_2_prepare_yolox.py` converts a QORGAU manifest to COCO JSON for the
  official YOLOX trainer, validates labels, deduplicates image bytes across splits and
  aborts on train/val scene overlap.
* License gate and physical-scene split machinery from V1.3/V1.3.1 remain enforced.
* Attribution fields (`license`, `source_url`, per-image status) are written into the
  plan and COCO report.

## 4. Unblock requirements

Authorized traffic-camera footage with written permission and scene identifiers, or a
commercial license for VisDrone/UA-DETRAC/BDD100K. Until then, GPU training may use
Open Images only as a pretraining supplement, and must not be evaluated as if it were
surveillance footage.
