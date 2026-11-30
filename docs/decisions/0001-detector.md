# ADR 0001 — Detector selection: YOLOX-Nano

* Status: accepted
* Date: 2026-11-30
* Deciders: engineering (P0/P1)
* Related: `docs/research.md`, `docs/model-selection.md`

## Context

The system must detect cars, trucks, buses and motorcycles from fixed surveillance
cameras, fully offline, on an unknown CPU-first edge box. Licenses must permit a
government pilot. No training from scratch is allowed in P0/P1. The detector must
have a credible ONNX export path and a checkable output layout.

## Decision

Use **YOLOX-Nano** (COCO-80, 416x416, ONNX) as the only P1 detector, through ONNX
Runtime's CPU execution provider, with a per-class NMS and a vehicle class filter.

## Alternatives considered

| Alternative | Why rejected |
| --- | --- |
| YOLOX-Tiny / YOLOX-S | Higher accuracy, 5-10x parameters; Nano leaves CPU headroom for P2. Kept as documented fallback. |
| Ultralytics YOLOv8n / YOLO11n | AGPL-3.0 — incompatible with a closed government deployment without a commercial licence. |
| RT-DETR (Paddle) | Heavy, not CPU-first, multi-step export; optional comparison only. |
| YOLOv5 | GPL-3.0 lineage; same licence concern. |
| Custom-trained detector | Forbidden in P0/P1 (no training from scratch) and no authorized footage yet. |

## Consequences

* Positive: Apache-2.0 code and weights, 3.5 MiB artifact, single-tensor output,
  ~20 FPS measured on 4 CPU cores, simple integration, verifiable graph contract.
* Negative: low COCO AP (25.8 @416 reported) means small/distant and night vehicles
  are missed. Documented as a real limitation, with mitigation options (ROI crop,
  larger input, Tiny) deferred to P2/pilot hardware.
* Reversibility: high — the `Detector` protocol isolates the implementation; adding
  a model requires a manifest entry plus, at most, a new decode function.
