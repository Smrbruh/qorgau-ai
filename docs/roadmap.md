# Roadmap

Scope discipline: each phase ends with a verifiable artifact and a separate commit
series. Nothing in a later phase is implemented early.

## P0 — Research, architecture, foundation — **COMPLETE**

* Environment audit, component research, license verification.
* Requirements (confirmed vs assumed), architecture with contracts, STRIDE threat
  model, ADRs, repository skeleton, CI, setup scripts, reports.

## P1 — Local computer vision core — **COMPLETE**

* Verified model acquisition (manifest + SHA-256 + atomic placement).
* Video ingestion: files (verified), camera/RTSP (implemented, unverified).
* Real YOLOX-Nano ONNX inference on CPU; ByteTrack tracking.
* Pipeline with JSONL observations, annotated video, metrics, benchmark.
* Tests (unit + integration + real-inference), CLI, docs, handoff.

## P2 — Adaptive spatio-temporal violation engine — **COMPLETE** (synthetic evaluation; real-world BLOCKED)

Goal: turn observations into *potential* stop/parking events inside yellow-line
zones, with human review, and nothing more.

Planned work (see `docs/p2-handoff.md` for interfaces):

1. Zone model: polygon zones with per-camera configuration, `in_zone` membership
   using a stable reference point (ground contact).
2. Perspective calibration: homography from 4 image points to a metric plane;
   inverse-perspective ground-contact estimation for each vehicle box.
3. Motion estimation: displacement and speed in metric units per track using video
   timestamps (never frame counts).
4. Stationary-state estimation: windowed displacement below a threshold with
   confidence, hysteresis and minimum-duration rules from the customer (D-06).
5. Queue-aware and occlusion-tolerant logic: distinguish a traffic queue from a
   prohibited stop; survive detection gaps using track history.
6. Event generation: `PotentialViolationEvent` with evidence (track ids, timestamps,
   zone id, metric displacement), explicitly labelled *potential*.
7. Human review workflow: local review queue, accept/reject, no automatic fines.
8. Evaluation: annotation of a small authorized clip for per-event precision/recall,
   reported honestly with the annotation protocol.

Exit criteria: a reproducible demo on authorized footage, event precision/recall
measured against annotated ground truth, false-positive analysis, no automatic
enforcement action.

## P3 — Local storage, operator dashboard, deployment — COMPLETE

Delivered as the local control center: SQLite persistence, FastAPI backend, background
worker, human review, RBAC/audit, evidence access, retention-ready schema.

## P4 — Operator dashboard — COMPLETE

Delivered as the React/TypeScript control center: overview, live monitoring, sources,
zone editor, events/review, analytics/health, KK/RU/EN. See
`docs/control-center.md`.

## P5 — Pilot hardening — NOT STARTED

* Real-world evaluation on authorized footage; calibrated pilot.
* Multi-camera scalability, quantization/OpenVINO on pilot hardware.
* Retention jobs, TLS/reverse-proxy deployment, browser E2E tests.
* Calibration drift monitoring, camera-tamper detection.
* Operational runbooks, legal/privacy review with the customer. See
  `docs/p5-handoff.md`.

## Explicitly out of scope (all phases)

Smart Parking, automatic fines, plate/face recognition, cloud AI inference,
network scanning, cross-camera vehicle identity.
