# Technical defense notes

[Competition research](competition-research.md) · [Validation matrix](competition-validation.md) · [Pitch](pitch-outline.md)

| Question | Evidence-backed answer |
| --- | --- |
| What was built independently? | Domain-specific YOLOX-Nano fine-tuning, class mapping, experiment execution and ONNX integration, alongside the local operator and evidence system. Megvii developed the upstream model architecture. |
| What does 78.6% measure? | Precision mAP@50 from PyTorch on the reused 298-image validation split, at 768 × 768 and NMS IoU 0.50. Municipal and legal-event accuracy remain unmeasured. |
| Does it run offline on a CPU? | Yes, after dependency, model and media provisioning. The controlled benchmark measured 18.49 FPS on Legacy and 16.42 FPS on Performance on one Intel N100. |
| Why recommend Performance for the demo? | Performance is the fastest learned configuration evaluated. Balanced and Precision trade throughput for higher reused-split detector mAP. Legacy remains the default and rollback. |
| Can the real-video session prove event accuracy? | The latest Full HD session completed 1,800 frames with zero potential events. The separate synthetic positive control exercised event, evidence and review. |
| What do the hashes prove? | They verify artifact bytes against a declared digest. Audit verification checks continuity. Independent checkpoint custody adds a reference outside the host. |
| Is offline audit signing active? | It is optional. The manual instance verified 17 chain records and two evidence hashes. Signing was unverified for that instance, which also lacked a configuration baseline. |
| Can an external user load the learned models? | Only when compatible, permitted weights have been independently provisioned and match the manifest. Public redistribution awaits a rights decision. |
| What would unblock a pilot? | Authorized, independently annotated and representative footage, calibrated fixed-camera geometry, an approved operational policy, privacy review and sustained deployment testing. |

## Measurement boundaries

Detector mAP, controlled application-pipeline FPS, manual live telemetry and synthetic event F1 answer different questions. ONNX graph/load checks establish compatibility. A full real-input numerical comparison with PyTorch remains outstanding across the final profiles. [Validation protocol](competition-validation.md) · [Detector and AST-VDE results](competition-research.md)
