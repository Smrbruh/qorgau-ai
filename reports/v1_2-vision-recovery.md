# V1.2 vision recovery research

## Design

The exposed V1 scenes and the V1.1 long extension remain diagnostic history.
Development used the first 192 frames from publisher scenes 01 and 02. The
first 45 frames warm the tracker and engines before scoring 147 frames per
scene. The first 24 frames per scene served as a separate development screen.
The scorer uses publisher ROI, vehicle IoU ≥ .50, independent stopped-occupancy
labels, and the V1 identity and event matchers. It does not infer a legal
parking restriction. [Design](v1_2-design.md) · [SVMOT publisher, CC BY-NC 4.0](https://zenodo.org/records/19468203)

The two development windows occupy 269,740,572 selected archive bytes.
206,185,536 archive bytes were transferred after reusing verified V1.1
development members. Raw files and model weights were kept outside Git.
The benchmark uses Windows, Intel N100, four CPU threads and local ONNX
Runtime. OpenVINO CPU was screened using the prior local 2026.4.1 install.

## Artifact and processing audit

| Family | Artifact and interface | Disposition |
| --- | --- | --- |
| YOLOX | Publisher 0.1.1rc0 Nano and Tiny at 416, S at 640, Apache-2.0. Static float graphs with raw COCO heads. RGB upper-left letterbox and existing source-coordinate inverse. Screened both raw 0–255 and tagged-demo normalization for Tiny/S. | Measured. [Publisher release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) |
| NanoDet | OpenCV Zoo export, pinned publisher revision, Apache-2.0. 416 FP32 and publisher INT8 with float input. BGR mean/std normalization, centered zero padding, distribution regression at strides 8/16/32 and inverse projection. Adapter uses QORGAU bilinear resize and vehicle-only class-aware NMS. | Measured. Published LFS SHA-256 matched both files. [Publisher model card](https://huggingface.co/opencv/object_detection_nanodet) · [Reference adapter](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) |
| YOLOv10-N | Official v1.1 ONNX, published from the AGPL-3.0 repository. RGB/255 centered letterbox, embedded 300 × 6 box/score/class output. | Offline research screen only. No upstream code imported and no inclusion in candidate selection. [Release](https://github.com/THU-MIG/yolov10/releases/tag/v1.1) · [License](https://github.com/THU-MIG/yolov10/blob/main/LICENSE) |
| RTMDet-Tiny | OpenMMLab lists the official 640 COCO checkpoint. The separately posted ONNX did not document a complete checkpoint-to-export lineage and inference contract. | Blocked from execution. No checkpoint or converter downloaded. [Primary config and checkpoint](https://github.com/open-mmlab/mmdetection/tree/main/configs/rtmdet) |

All executed files passed the SHA-256 allowlist. For OpenCV artifacts the
digest is publisher-supplied. For GitHub assets without a published digest,
the hash identifies the actual bytes from the versioned release URL.
[Bytes, provenance and hashes](v1_2-models.json)

The production detector chooses the best class before filtering to COCO
car, motorcycle, bus and truck. Scoring remains class agnostic over the
publisher's broader vehicle labels. Confidence strata record empirical
correctness, not calibrated probabilities. Localization is also tested at
IoU .75. The class-agnostic NMS ablation suppresses cross-class overlap at
.45. Selective tiling runs at most one current-frame upper-center crop every
third frame when the full frame has fewer than three confident small
upper-field detections. Crop detections are remapped and deduplicated. The
tracker receives actual detections only.

## Development screen

These rates cover frame quality plus detector work after JPEG decoding.
They are neither application FPS nor repeated measurements.

| Recipe | Precision | Recall | F1 | Vision FPS | Small recall | Occluded recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOX-Nano ORT | .796 | .385 | .519 | 21.44 | .145 | .091 |
| Nano class-agnostic NMS | .917 | .385 | .542 | 22.80 | .145 | .091 |
| Nano selective tile | .797 | .398 | .531 | 25.07 | .145 | .091 |
| Nano OpenVINO FP32 hint | .796 | .385 | .519 | 19.18 | .145 | .091 |
| YOLOX-Tiny 416 | .899 | .497 | .640 | 6.57 | .169 | .241 |
| YOLOX-S 640 | .922 | .698 | .795 | 2.05 | .277 | .433 |
| NanoDet FP32 | .755 | .634 | .689 | 11.15 | .386 | .444 |
| NanoDet INT8 | .796 | .615 | .694 | 5.17 | .325 | .439 |
| YOLOv10-N 640 | .950 | .612 | .745 | 5.55 | .217 | .321 |

Tagged-demo normalization produced zero reported detections for YOLOX-Tiny
and S. Higher resolution and alternate architectures improved coverage but
missed the 15 FPS vision-stage gate. INT8 did not improve this NanoDet graph's
measured ORT speed. No OpenVINO comparison for the alternative graphs was
performed. Nano OpenVINO reproduced baseline detection counts at lower speed.
The baseline, NMS and tile recipes advanced to longer confirmation.

## Longer development confirmation and freeze

| Detector recipe | Precision | Recall | F1 | Vision FPS | Small recall | Occluded recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano | .843 | .280 | .421 | 27.03 | .016 | .065 |
| Nano class-agnostic NMS | .849 | .280 | .421 | 26.95 | .016 | .065 |
| Nano selective tile | .787 | .304 | .439 | 15.46 | .030 | .090 |

The short tile screen overstated sustained throughput. On the longer
windows, the additional work reduced vision-stage FPS by 43% while improving
small and occluded coverage modestly. Cross-class NMS alone preserved
recall and offered only a slight precision increase.

| Tracker on identical tiled detections | IDF1 | Stationary track coverage | B4 TP/FP/FN | Experimental TP/FP/FN |
| --- | ---: | ---: | --- | --- |
| Default ByteTrack | .225 | .092 | 1/0/10 | 0/0/11 |
| Persistent confirmation | .498 | .442 | 3/0/8 | 1/0/10 |
| Persistent + wider recovery | .500 | .448 | 3/0/8 | 2/0/9 |
| Persistent + class-flexible association | **.518** | **.455** | 3/0/8 | 1/0/10 |
| Lightweight observed IoU | .460 | .380 | 3/0/8 | 2/0/9 |

Persistent variants admit detections at .30 for the high association pass,
allow track creation at .35 and require three observed hits before exposing
a track. The recovery variant tests looser matching and up to 2.5 seconds
retention of identity state. The class-flexible variant changes association
over the existing vehicle classes. The alternative IoU tracker retains
identity for short absences and emits only measured current boxes. No arm
adds boxes from unmatched predictions to AST-VDE. The engine policy and
human review gates are identical across arms.

The tile recipe had the highest longer-development detection F1 among
confirmed recipes above 15 **vision-stage** FPS. Its class-flexible tracker
had the highest IDF1 and stationary coverage in that comparison, although
another tracker recovered one additional experimental-engine event. These
criteria selected a research candidate. Commit `172643f` froze it before
the fresh sequence fetch. [Candidate lock](v1_2-candidate-lock.json)

The repeated tile confirmation reproduced detection, IDF1, coverage and event
counts exactly on the same 384 decoded development inputs. The mean vision
rate varied from 15.46 to 26.62 FPS, so neither pass establishes a stable
throughput gain. There were 74 additional tile calls across the 294 scored
development frames. At IoU .75, tile recall was .127 and .120 by scene.

The fresh archive directory showed 183,364,760 bytes of selected members
before any scene payload was read. Commit `18611db` raised only the transfer cap
from 170 to 195 MB. The candidate, scene, frame range and scoring were frozen.

## Repeated end-to-end API timing

Fresh process per run. The same 192-frame development scene was converted to
temporary MJPEG for all four timing runs. The service used its real intake,
decode, tracking, zone, database and preview pipeline. It received loopback
status and system-metrics requests during processing. The candidate was
scoped to the benchmark child process. A paced archive transfer overlapped
the runs. The order and input match, but host load and temperature were not
independently controlled.

| ABBA run | FPS | Sampled peak working set MiB | Status API p95 ms |
| --- | ---: | ---: | ---: |
| Application baseline 1 | 7.69 | 166.0 | 23.69 |
| Candidate 1 | 8.31 | 164.4 | 16.29 |
| Candidate 2 | 5.29 | 165.9 | 35.89 |
| Application baseline 2 | 6.99 | 165.3 | 25.68 |

Both candidate runs missed the 15 FPS minimum and one missed the 30 ms API
target. Sampled memory passed 350 MiB in both runs. Rates varied enough that
the runs do not establish a relative application speedup. The vision-stage
screen isolates the high cost of larger graphs and additional crops. The
gap from vision-only to API throughput is unresolved. Profile decode,
preview and processing overhead under idle-host repetitions before signing
off a timing budget.

## Frozen independent result

After the freeze, the downloader verified 197 members for scene 03,
`seq_13_evening`, using exact HTTP ranges. Selected member spans total
183,364,760 bytes. The first 45 frames are pre-roll and 147 are scored.
This physical scene is disjoint from both V1 exposed scenes and both V1.2
development scenes. There is one physical scene, with eight left-censored
stationary targets. It cannot support scene-population intervals or onset
accuracy claims.

| Fresh metric | Baseline Nano + default ByteTrack | Frozen tile + flexible persistent tracker | Target | Candidate |
| --- | ---: | ---: | ---: | --- |
| Detection precision | .885 | .843 | .93 | Miss |
| Detection recall | .575 | .606 | .90 | Miss |
| Detection F1 | .697 | .705 | .915 | Miss |
| IDF1 | .539 | .682 | .90 | Miss |
| Stationary track coverage | .375 | .681 | .95 | Miss |
| Stationary event F1, each engine | .545 | .800 | .90 | Miss |
| Stationary event recall, each engine | .375 | .750 | .95 | Miss |
| Small-object recall | 0/1 | 0/1 | .80 | Miss; one label |
| Occluded-object recall | .446 | .488 | .75 | Miss |
| End-to-end FPS, development service | 6.99–7.69 | 5.29–8.31 | 20, minimum 15 | Miss |
| Peak sampled process working set | 166.0 MiB | 165.9 MiB | ≤350 MiB | Pass |
| Status API p95 | 23.69–25.68 ms | 16.29–35.89 ms | ≤30 ms | One miss |

Detector TP/FP/FN changed from 687/89/507 to 724/135/470. At IoU .75,
recall rose from .405 to .445. Among candidate predictions, 93 of 175
scores below .50 were correct at IoU .50, compared with 513 of 565 scores
at .60 or above. The bins are descriptive and depend on the target scene.
Extra tiles increased detection coverage at a precision cost.

| Held-out ablation | IDF1 | Stationary coverage | TP/FP/FN, each engine |
| --- | ---: | ---: | --- |
| Full baseline | .539 | .375 | 3/0/5 |
| Tracker change alone | .652 | .681 | 6/2/2 |
| Detector change alone | .660 | .500 | 4/0/4 |
| Frozen combined candidate | .682 | .681 | 6/1/2 |

For both engines, baseline misses were publisher IDs **3, 4, 6, 7 and 8**.
Tile alone missed **3, 4, 7 and 8**. The persistent tracker alone and the
combined candidate both missed **3 and 8**, with zero matched coverage for
either target in the combined arm. Combined target 7 had 66 of 147 matched
frames. Target 2 was matched to two identities. The candidate added one
unmatched event on track 8 in unknown context. Track 8 is a predicted
identity and is distinct from publisher ID 8. All per-scene misses, false
alarms, IDs and counts are in the [machine-readable metrics](v1_2-metrics.json).

Most of the event recovery came from the tracker changes tested together
for initialization, confirmation and class-flexible association. Tiling improved identity and
removed one unmatched event relative to the tracker-only ablation, with no
extra event recall on the fresh scene. The current experiment does not
support promotion. The tracker-only comparison is a lower-compute candidate
for a later fresh study. Investigate absent detector coverage and verify
recovery against independently annotated occlusion and small-object strata
before considering bigger graphs. Municipal field accuracy and pilot
deployment remain blocked.

## Reproduction

Provision the pinned Nano using the repository's model downloader. For
other screening artifacts, use the URLs in [the model manifest](v1_2-models.json),
store the exact filenames in a private directory and compare each SHA-256
before execution. The script repeats that verification before creating the
runtime session. OpenVINO is optional and uses an external install directory.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/fetch_v1_2_svmot.py development ..\svmot-v1-2-dev --reuse-development ..\svmot-v1-1-private
& $py scripts/vision_v1_2.py screen ..\svmot-v1-2-dev ..\v1-2-models --openvino-path ..\p51-openvino --output ..\v1-2-screen.json
& $py scripts/vision_v1_2.py confirm ..\svmot-v1-2-dev ..\v1-2-models --recipes nano nano_tile nano_agnostic_nms --output ..\v1-2-confirm.json
& $py scripts/vision_v1_2.py confirm ..\svmot-v1-2-dev ..\v1-2-models --recipes nano_tile --output ..\v1-2-repeat.json
& $py scripts/fetch_v1_2_svmot.py evaluation ..\svmot-v1-2-fresh
& $py scripts/vision_v1_2.py evaluate ..\svmot-v1-2-fresh ..\v1-2-models --output ..\v1-2-fresh.json
& $py scripts/bench_v1_2_api.py ..\svmot-v1-2-dev ..\v1-2-models nano_tile persistent_class_flexible --output ..\v1-2-api.json
```

Development acquisition can run without the optional V1.1 cache. The evaluator
and API harness use only local inputs. The fresh fetch requires the committed
candidate lock.

51 focused tests passed, including the new observed-only dropout/reassociation
and tile coordinate tests.
