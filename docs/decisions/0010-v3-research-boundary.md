# 0010 — Separate offline research from serving

**Status** Accepted 2026-12-05.

V3 adds an opt-in research package with its own CLI. The existing release
keeps its serving entry points, model registry, application profiles and
ByteTrack/AST-VDE configuration. Dataset acquisition is an explicit research
command. Training, evaluation and inference use local files.

Freeze datasets as hash-pinned COCO partitions plus a lock. Give selection
jobs development data only. This keeps the release deployable offline and
allows a custodian to retain withheld data and independently reproduce scores.

Reuse official YOLOX model and SimOTA loss from the pinned submodule. Own the
single-device experiment loop for explicit split loading, accumulation,
epoch-level deterministic resume, validation checkpoint selection and export.
Use COCOeval and TrackEval for interoperable metrics. Keep detection, tracking
and event scoring distinct.

Nano, Tiny and S share the model factory and decoded export contract. RTMDet
Tiny/S have official configs and checkpoints, and introduce a separate
MMDetection/MMCV compatibility and export matrix. Implement their backend only
after testing the compatible environment and weight rights. The model factory
and frozen partition protocol are extension points for new architectures and
losses. Future distillation and domain adaptation require separate recipes.
Error receipts can seed later hard-example mining on development scenes.
INT8 requires its own calibration provenance and validation/CPU gates.
