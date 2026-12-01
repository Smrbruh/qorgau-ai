# Yellow Line Guard competition pitch

[Competition candidate](releases/v2.4-candidate.md) · [Technical defense](defense-notes.md)

## 0:00–0:40 — The problem

A vehicle within a yellow-line zone may be driving through, queueing or stopped. A presence alert gives an operator little basis for deciding which case warrants review.

## 0:40–1:30 — The approach

QORGAU AI runs on a local CPU. A four-class detector and ByteTrack feed polygon, motion, dwell and context gates. Potential events carry evidence and an explanation for the operator. The system keeps inference local and assigns the review decision to a human. [Application architecture](assets/diagrams/architecture.svg)

## 1:30–2:40 — The application

1. Show the authorized recording and draw a demonstration zone. Select **Save all zones**, start a new **Real video** session and show tracks and telemetry.
2. Run the separately labeled **Synthetic replay**. Open the generated event and compare evidence revisions.
3. Record a review reason. Verify model, evidence and audit status in the administrative Security Center. [Demo runbook](demo-runbook.md)

## 2:40–3:40 — Engineering evidence

Three NVIDIA L4 experiments fine-tuned YOLOX-Nano for the four vehicle classes. Precision reached 78.6% mAP@50 on the reused detector validation split. Separately, Performance measured 16.42 pipeline FPS on an Intel N100. The manual Full HD run completed 1,800 frames with zero potential events. [Research](competition-research.md) · [Validation](competition-validation.md)

## 3:40–5:00 — Trust and readiness

Show authenticated review, file digests, the transactional audit chain and the optional offline checkpoint trust boundary. The synthetic control verifies the application workflow. Municipal accuracy and pilot deployment remain blocked pending independent annotated site data, calibrated geometry and agreed operating controls. [Trust boundaries](assets/diagrams/security.svg) · [Readiness](competition-validation.md#readiness-boundaries)
