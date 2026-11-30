# ADR 0003 — Inference backend: ONNX Runtime CPU

* Status: accepted
* Date: 2026-11-30
* Related: `docs/research.md` §4, `src/qorgau/vision/detector.py`

## Context

The product must run offline on Windows 11 and Linux, CPU-first, with optional GPU
later. The chosen detector must be loadable without training code and without
arbitrary code execution risk from deserializing Python objects.

## Decision

Use **ONNX Runtime 1.20.x** with `CPUExecutionProvider` as the only inference
backend in P1. Weights are ONNX files verified by SHA-256. Graph facts (input shape,
output shape, anchor count implied by strides) are validated at load time.

## Alternatives considered

| Alternative | Why rejected for P1 |
| --- | --- |
| OpenVINO | Often faster on Intel CPUs, but adds a second runtime, a model conversion step and another failure mode. Revisit after pilot hardware is known. |
| PyTorch CPU | Large dependency, slower inference, and `torch.load` deserialization of arbitrary checkpoints is a security risk we do not need at runtime. Kept only as an export-time tool. |
| TensorRT / CUDA | No GPU on the reference machine; optional acceleration only. |
| ONNX Runtime with `AzureExecutionProvider` | Not used: cloud execution would violate the offline constraint. Only `CPUExecutionProvider` is requested explicitly. |

## Consequences

* Positive: one dependency, MIT license, cross-platform wheels, explicit thread
  control (`intra_op_num_threads`), no code execution via model files, simple
  deployment. Measured 20 FPS on 4 cores.
* Negative: less peak performance than OpenVINO on Intel; static input shape in the
  current artifact (416x416) means changing resolution requires re-export.
* Reversibility: high — a backend swap is a new `Detector` implementation behind the
  same protocol.
