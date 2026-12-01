# V1.3 — Specialized vision training foundation

Status: **runtime optimization + dataset/training foundation complete; real-world
accuracy targets BLOCKED (no annotated evaluation data); 25 FPS target MISSED.**
Cloud training prepared but **not provisioned**.

Base: `research/v1-2-vision-recovery` @ `d9311c6` · Branch:
`research/v1-3-training-foundation` · Host: Intel N100, 16 GB, Windows 11.

## 1. Runtime profiling and optimization (measured)

Method: `scripts/bench_v1_3_runtime.py`, 180 scored frames + 30 warm-up of the CC BY
3.0 clip, arms interleaved round-robin with 4 s rests, 3 repeats, headless (no video
output, no preview), 4 ORT threads. The host was **not fully idle** (Edge, OneDrive);
run-to-run spread is reported rather than a best case.

| Arm | Median FPS | Min–max FPS | Frame total |
| --- | ---: | ---: | ---: |
| Baseline (default ByteTrack) | **23.77** | 23.65–24.34 | 39.6 ms best |
| Tracker-only recovery | 22.51 | 21.94–23.31 | 41.5 ms best |
| Combined (recovery + runtime opts) | 22.57 | 22.48–24.14 | 39.9 ms best |

Best-run stage breakdown (baseline): decode 1.5 ms, preprocess 1.9 ms, inference
31.7 ms, postprocess 2.2 ms, tracking 1.8 ms, quality 1.4 ms → 39.6 ms.
RSS peak 105.8 MiB. Preview path (annotation + JPEG at 640×480) costs **12.4 ms/frame**,
which is why the control center caps preview encoding at 10 fps.

Optimizations implemented and verified output-equivalent:

1. **Decode prefilter**: rows whose best class score is below
   `low_confidence_threshold` are dropped before anchor decoding. Post-process fell
   from 5.2–7.6 ms to **2.0–2.5 ms**.
2. **Cached anchor grid** (`_grid_for`, bounded cache): removes meshgrid/concat per
   frame.
3. **Reusable letterbox canvas** in the detector: removes per-frame allocation.
4. **OpenCV thread cap was rejected**: `opencv_threads=1` lowered throughput
   (median 18.6 → 22.6 FPS without it). It stays an opt-in config field, default 0.
5. Preview encoding interval already existed (P5); verified 12.4 ms cost and kept at
   10 fps for the control center.

ORT thread sweep (detector-only, same run): 1 thread **10.1 FPS**, 2 threads
**18.8 FPS**, 4 threads **22.3 FPS** (a second sweep reached 29.1 FPS; thermal noise).
Keep 4 threads; no benefit from more on this 4-core CPU.

## 2. Tracker-only recovery

`configs/`-level ByteTrack overrides from V1.2 `persistent_recovery`
(`track_thresh .30`, `new_track_thresh .35`, `min_hits 3`, `match_thresh .85`,
`max_lost_seconds 2.5`, `max_lost_frames 75`) are now benchmark-addressable. On the
same detections:

| Arm | Tracks | Mean observations/track | Tracks/frame |
| --- | ---: | ---: | ---: |
| Baseline | 16 | 31.5 | 2.82 |
| Recovery | 18 | 38.2 | 3.86 |

Recovery retains more observed tracks for longer, at ~5 % throughput cost. **No IDF1
or accuracy claim is made**: there is no ground truth for this clip, and V1.2's IDF1
values (.225–.518) came from its own evaluated sequence. Event counts are identical
(0 on this motorway clip).

## 3. Stretch targets — actual vs target

| Target | Result | Status |
| --- | --- | --- |
| Detection precision ≥ .95 | not measured | **BLOCKED** — no annotated eval set |
| Detection recall ≥ .93 | not measured | **BLOCKED** |
| Detection F1 ≥ .94 | not measured | **BLOCKED** |
| IDF1 ≥ .93 | not measured | **BLOCKED** — no tracking GT |
| Stationary coverage ≥ .97 | not measured | **BLOCKED** |
| Event F1 ≥ .95 | not measured | **BLOCKED** |
| Small/occluded recall ≥ .85 | not measured | **BLOCKED** |
| Throughput ≥ 25 FPS | median **23.77**, max 24.34 | **MISS** (≈5 %) |
| Minimum 15 FPS | 22.5–24.3 | **PASS** |
| RAM ≤ 350 MiB | 105.8 MiB peak | **PASS** |

The 25 FPS gap is dominated by ONNX inference (31.7 ms best, 63 ms when throttled).
No quantization/pruning was attempted; that is the documented next lever.

## 4. Dataset engineering

Inventory and license verification: [`docs/v1_3-dataset-inventory.md`](../docs/v1_3-dataset-inventory.md).

* Commercial-safe primary: **Open Images** (images CC BY 2.0, annotations CC BY 4.0).
* **VisDrone** (CC BY-NC-SA 3.0), **UA-DETRAC** (research-only registration),
  **BDD100K** (non-commercial) are **not** usable for a shipped model; the converter
  rejects them unless `--research-only`.
* `scripts/v1_3_dataset.py` converts COCO-style annotations to 4-class YOLOX labels,
  deduplicates by SHA-256, splits by **physical scene** (never by frame), writes
  train/val/test lists and a manifest with license + hashes, and `verify` aborts on
  scene or hash overlap with an evaluation manifest.
* No dataset was downloaded: no suitable commercial-safe annotated traffic set was
  obtained within the disk/time budget, and raw data must stay out of Git. Evaluation
  data protection is enforced by the manifest checks, not by convention.

## 5. QORGAU-Vision-Nano training foundation

`src/qorgau/training/` + `scripts/v1_3_train.py`:

* ImageNet-pretrained **MobileNetV3-Small** backbone (BSD-3) + anchor-free stride-16
  head (objectness, ltrb, 4 vehicle classes) → 1×9×26×26 at 416 px.
* Augmentations (torch-free, tested): flip, scale/translate crop, small-object
  downscale+paste, occlusion rectangles, perspective warp, low-light (gamma/noise).
* Training: BCE objectness + SmoothL1 ltrb + BCE classes, AMP on CUDA, gradient
  clipping, cosine schedule, `last.pt`/`best.pt`, resume (`--resume auto`), early
  stopping, ONNX export with numerical parity check.
* Local CPU smoke (executed): 6 synthetic images, batch 2, **1.09 s/epoch**,
  ONNX `1×3×416×416 → 1×9×26×26`, **max abs parity 4.29e-06**.
* No full training run: GPU access and a licensed annotated corpus are not available;
  a random-weight smoke is not a model and no accuracy is claimed.

## 6. GPU readiness (not executed)

[`docs/v1_3-gpu-runbook.md`](../docs/v1_3-gpu-runbook.md) contains the exact Brev CLI
commands, pinned CUDA 12.1 requirements, startup script, stop/delete steps and budget
gates. First experiment planned at $3–5 (hard stop $7 with owner approval), L4/G6
preferred, A10G fallback. Cost is **projected**: CPU epoch time (1.09 s / 5 images)
only gives a floor; GPU epoch duration must be measured before spending. No instance
was provisioned and hackathon compliance for external compute is still to be confirmed.

## 7. Tests and preservation

* New: 19 tests (augmentations, license gate, conversion/dedup/scene-disjoint splits,
  decode-prefilter parity, canvas reuse, thread config, model head shape).
* Full regression (excluding real-model): **288 selected, 0 failed, 1 skipped**
  (85.6 s). Lint/format clean.
* All changes are opt-in or numerically output-equivalent; v0.1.0 defaults, security
  controls and evidence integrity are untouched. Weights, data, checkpoints and
  caches remain outside Git.

## 8. Honest limitations

1. No annotated evaluation set → all accuracy targets remain blocked; nothing here
   proves real-world improvement.
2. Runtime gains are modest (post-process −60 %, ~5 % end-to-end) because inference
   dominates; 25 FPS was not reached.
3. Tracker recovery increases retained tracks, but IDF1/coverage were not measurable.
4. Dataset choice is a recommendation, not a delivered corpus; the license gate is
   enforced in code.
5. The detector is a fine-tuning foundation with a fresh head; it has not been trained
   beyond a smoke test.
6. Host load was not fully controlled; interleaved repeats mitigate but do not remove
   variance.

## 9. Recommended next steps

1. Confirm hackathon compute rules and dataset licensing, then run the first Brev
   experiment (measure GPU epoch time, update the cost table, stop at budget).
2. Obtain an annotated, physical-scene-disjoint evaluation set and freeze the protocol
   before training on the same classes.
3. Quantize/export the trained detector (INT8) and re-run this benchmark; inference is
   the only path to 25 FPS.
4. Re-measure IDF1/stationary coverage on an authorized sequence; do not reuse V1.2
   numbers.
