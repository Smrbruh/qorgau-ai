# QORGAU V3.0 experimental protocol

Protocol version `qorgau-v3-data-v1` was frozen on 2026-12-05 before real V3
training and before independent test access. Real partition membership is pending
data authorization and provenance. A new protocol version is required after any
change to taxonomy, grouping, evaluation scope or selection rules.

## Partitions and custody

1. A dataset custodian records publisher revisions, rights, exposed scenes and
   an audit trail for camera, sequence and physical site IDs. Use stable,
   pseudonymous IDs. Reuse camera and scene IDs across sources for known aliases.
   Assign every previously exposed historical validation scene to development.
2. Group across physical scene, camera, source-local sequence, byte SHA-256 and
   64-bit dHash within Hamming distance 4. Resolve links transitively and reject
   explicit cross-partition conflicts. For a source with incomplete scene
   metadata the implementation joins the complete dataset into one conservative
   component. The default role for that component is train. A dHash match is
   evidence for quarantine or manual review. It cannot establish independence.
3. Declare test scenes, evidence and lack of prior exposure before freezing.
   A deterministic hash of seed and group ID assigns unassigned known groups to
   validation with probability 0.20, otherwise train. Real test groups require
   explicit reservation. Use the lock's scene/camera coverage flags in every
   independence claim. Keep the test partition, media and custodian report
   physically separate from the training job and research team. Supply only
   train/validation manifests, assets and the lock digest to development.
4. Deduplicate exact static copies after checking annotations. Remove near-copy
   static training items only within the same source and with identical
   annotations and dimensions. Keep video timepoints intact and keep
   non-identical validation/test near copies in their shared resampling group.
   Freeze the COCO files and lock on write-once storage. Training verifies the
   lock digest, partition bytes and each accessed image digest.
5. Select checkpoints by highest validation AP50–95, resolving ties in favor
   of the earliest epoch. Compare all candidates using the same manifest,
   preprocessing contract per artifact, evaluation code, dataset scope,
   thresholds and test custody. Predeclare seeds and comparisons. Choose a
   candidate from the accuracy/CPU tradeoff using validation, record the
   rationale and seal its ONNX digest and operating-point settings. The
   custodian runs the locked test once and keeps the receipt. Subsequent tuning
   invalidates independence for that test set. The seal verifies consistency;
   access control and the one-evaluation rule are responsibilities of the custodian.

## Detection and dataset diagnostics

* Canonical categories use COCO IDs 1–4 in the order car, motorcycle, bus,
  truck. Preserve original labels and explicit ambiguous/ignore rows. The
  UVH convention follows the competition mapping for positives. DETRAC
  `car` and `van` map to car, `bus` maps to bus and `others` are ignored.
  VisDrone DET maps IDs 4/5 to car, 6 to truck, 9 to bus and 10 to motorcycle.
  Its region/ambiguous/other classes 0/7/8/11 and score-0 boxes are ignored.
  Pedestrian, person and bicycle are excluded. Validate decoded dimensions,
  clip partial boxes, count discarded invalid boxes and check unmapped labels.
  Report source class counts, clipping, duplicate labels, occlusion coverage,
  canonical class counts and small/medium/large counts. Training covers ignored
  pixels with the pad value and restores labelled positive regions before resize.
* Use pycocotools bbox AP50, AP50–95 and AP Small/Medium/Large in original-frame
  pixel areas. AP uses maxDets 100 per image/category and an upstream score
  floor of .001 after objectness times class probability. Report the pre-NMS
  per-class cap of 3,000 and model-specific input size. The fixed initial
  operating threshold is .25, and NMS IoU is .65. Give per-class TP/FP/FN,
  precision and recall at IoU .50, and retain per-image FP/FN records.
  Class-agnostic ignored regions act as COCO crowd regions for each class.
  Unmatched detections with intersection over their own area at least .50
  inside an ignored region are suppressed at the operating threshold.
* Report recall by supplied occlusion label, including unknown. Report labelled
  night and adverse-weather AP only where metadata exists. Compare support and
  semantics before pooling categories or subsets across datasets. Undefined
  measurements are represented as null.
* Bootstrap AP50–95 by resampling physical scene components with replacement,
  including all their images and relabeling duplicate draws. Report percentile
  95% intervals, seed, group count and usable draws. Default 1,000 draws with
  seed 20261205. Treat intervals from few scenes as exploratory.

## Tracking, events and edge performance

* Score exhaustive, consecutive tracking windows with stable sequence-local
  identities using TrackEval HOTA, IDF1 and MOTA. HOTA uses the official
  overlap grid. IDF1 and MOTA use IoU .50. Report the class-agnostic four-vehicle
  scope, .50 intersection-over-tracker-area ignore rule, and per-scene
  bootstrap. This is a normalized QORGAU tracking comparison. Official
  publisher leaderboard scores require the publisher's full evaluation protocol.
* Score human-annotated event intervals on fully annotated scenes only.
  Match within scene, zone and type by maximizing one-to-one matches at
  temporal IoU ≥ .50. Report precision, recall and F1 with scene bootstrap.
  Keep detection, tracking and event outputs separate. Event evaluation concerns
  potential observations for human review. Use a separately frozen, sealed
  evaluation bundle for the tracker and AST-VDE recipe before any independent run.
* Benchmark on the Intel N100 with 16 GB RAM, same ordered image list, fixed ORT
  thread count, batch one, warmup, and three interleaved runs per candidate.
  Report CPU FPS, p50/p95/p99, lifetime peak process RSS, ONNX bytes and image
  hashes. The CLI scope includes preprocessing, local CPU inference and NMS,
  and excludes disk decode and tracking. Use the existing competition
  benchmark for application-pipeline FPS as a separately named metric.
* Keep authorized real-data results separate from synthetic fixture reports.
  Synthetic outputs demonstrate contract behavior and establish no field accuracy.
