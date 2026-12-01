# Changelog

## Unreleased

- Prepared the V2.4 competition showcase with a research index, full detector
  sweeps, separate pipeline and manual validation records, and an offline
  operator runbook. [Candidate notes](docs/releases/v2.4-candidate.md)

- Adopted the supplied QORGAU AI shield and banner across the control center,
  favicons, documentation and release artwork.
- Rebuilt the offline frontend, recaptured the Edge gallery and refreshed the
  README layout and workflow GIF.
- Redesigned the repository overview and documentation index for technical
  reviewers, operators and competition judges.
- Added the six-view Edge gallery, workflow GIF, brand artwork, architecture
  diagrams, evidence charts and citation metadata.
- Prepared the release covers and owner checklist for repository presentation.

## 0.2.0 — Competition candidate (unreleased)

Candidate prepared 2026-12-01; **not tagged or released**. v0.1.0 remains the released
edition. No new model, architecture, training, dataset or GPU work.

- Fixed mAP aggregation for classes with ground truth but no predictions (now AP=0 at
  every IoU instead of being omitted); added regression coverage.
- Added global-assignment IDF1 for evaluation and documented heuristic stationary
  coverage as a non-event metric.
- Exposed the V1.3.4 frozen preprocessing candidate only as
  `configs/experimental_v1_3_4.yaml` via opt-in `QORGAU_CONFIG_PATH`; production
  defaults (RGB, 0.35, default tracker) unchanged.
- Added `model.input_color` (default `rgb`) and validation for the experimental path.
- Verified compatibility with `origin/main` (`610569e`) by conflict-free merge-tree.
- Rebuilt the offline frontend and passed Edge browser workflows (two viewports,
  security center, inference, crash recovery) and the full regression suite.
- Added release notes, demo runbook, technical defense notes, pitch outline and the
  V1.4 readiness report; corrected the V1.3.4 independence claim.

## 0.1.0 — Competition Edition

Prepared 2026-12-01. Publication requires owner approval.

- Added local CPU vehicle detection and tracking with YOLOX-Nano, ONNX Runtime
  and ByteTrack-compatible association. Playback preserves source timestamps.
- Added AST-VDE potential stopping and parking events, polygon zones,
  calibration and mandatory human review. Original B4 is default. Experimental
  context intelligence remains a local opt-in.
- Added a trilingual video-first control center with source registration,
  live monitoring, editable zones, event inspection and distinct synthetic replay.
- Improved bounded CPU inference and measured paired synthetic engine behavior
  on held-out scenarios. Recorded benchmark scope and uncertainty.
- Hardened loopback authentication, source handling, role and origin checks,
  evidence retention and integrity, audit chaining and local backup.
  Optional Ed25519 checkpoints and trusted configuration baselines are available.
- Verified the local demonstration and included Windows instructions, SBOM,
  security findings and release gates.

Municipal accuracy and pilot deployment remain blocked. See the
[competition release notes](docs/releases/v0.1.0.md) for measured results and
publication prerequisites.
