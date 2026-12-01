# V1.3 dataset and license inventory

Scope: choose training/evaluation data for QORGAU-Vision-Nano that is legally usable
for a hackathon prototype and, where possible, a later municipal pilot. Licenses were
read from primary sources; where a primary page could not be fetched, the entry says so
and the dataset is **not** cleared for training.

## 1. Decision rule (enforced in code)

`scripts/v1_3_dataset.py` requires a dataset manifest with:

```json
{"name": "...", "license": "...", "commercial_use": true|false,
 "source_url": "...", "retrieved": "YYYY-MM-DD"}
```

Training refuses manifests with `commercial_use: false` unless `--research-only` is
passed, and records the flag in the output manifest. Evaluation-only use is recorded
separately. This prevents silently mixing non-commercial data into a shipped model.

## 2. Inventory

| Dataset | Content fit | Annotation | License / terms | Commercial use | Decision |
| --- | --- | --- | --- | --- | --- |
| **Open Images V7** | Road scenes, cars/trucks/buses, some small objects; no tracking/stationary labels | Boxes, `IsOccluded`, `IsTruncated`, `IsGroupOf` | Images CC BY 2.0 per Google; annotations CC BY 4.0 | **Yes** (attribution required) | Primary commercial-safe source for vehicle pretraining; occlusion flags are useful |
| **COCO 2017** | General road scenes, vehicles are a small subset | Boxes, `iscrowd` | Annotations CC BY 4.0; images are Flickr images under their own licenses (not uniform) | **Per-image only** | Secondary; use only images whose Flickr license is verified per-image, or accept as research |
| **VisDrone DET/VID** | Dense small vehicles, occlusions, stationary cars from UAV | Boxes, tracks | CC BY-NC-SA 3.0, academic use only ([data protection page](https://aiskyeye.com/data-protection/)) | **No** | Research-only benchmark for small-object stress; must not ship |
| **UA-DETRAC** | Dense urban traffic, occlusion, stationary vehicles in some sequences | Boxes, tracks | Research-only, request/registration required ([portal](https://detrac-db.rit.albany.edu/)) | **No** | Research-only evaluation; requires registration |
| **BDD100K** | Dashcam traffic, weather/night, stationary vehicles | Boxes, drivable area, weather | Non-commercial; commercial use needs separate permission ([license notice](https://huggingface.co/datasets/karthik789338/BDD100K-Images/blob/main/LICENSE_NOTICE.md)) | **No** (members only) | Not used; night evaluation blocked without permission |
| **MOT17/20** | Pedestrians/cars in crowded scenes | Tracks | CC BY-NC-SA 3.0 | **No** | Not used |

## 3. Physical-scene-disjoint splits

Splits are by **physical scene**, never by image, because frames from one sequence
leak near-duplicates. `scripts/v1_3_dataset.py split` groups images by an explicit
scene key (top-level directory or `--scene-regex` capture), deduplicates by SHA-256 of
the image bytes, then assigns whole scenes to train/val/test with a fixed seed.
Evaluation scenes are never used for training and their hashes are stored in the
manifest for audit.

## 4. Evaluation protection

* The manifest records scene ids and file hashes per split.
* A training run refuses to start if the resolved training manifest overlaps the
  evaluation scene set (`--eval-manifest`).
* The untouched final evaluation set is stored outside Git (data/ is ignored) and is
  only referenced by hash.

## 5. Download policy

No dataset is downloaded automatically. Only the smallest needed subset should be
fetched, and no raw data is committed. For this phase, local tests use synthetic
fixtures and the existing CC BY 3.0 validation clip; no large training corpus was
downloaded (disk free: ~2.1 GB).

## 6. Small/occluded/stationary coverage

* Open Images `IsOccluded` and `IsTruncated` give occlusion supervision, but not
  temporal stationarity.
* Small-object coverage requires downscaling/augmentation and tile sampling, because
  full-resolution boxes are not "small" after letterboxing.
* Stationary coverage is a temporal property; the detection dataset cannot supply it.
  It must be measured on QORGAU tracks/events, and the V1.2 scene is too small for
  population claims.
