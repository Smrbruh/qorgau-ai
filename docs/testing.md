# Testing

```bash
python -m pytest                 # everything present on this machine
python -m pytest -m "not real_model"   # what CI runs
python -m pytest -m real_model -v      # real weights + real imagery
```

## Test layers

| Layer | Location | Needs weights | What it proves |
| --- | --- | --- | --- |
| Unit | `tests/unit/` | no | geometry, decode, NMS, config validation, assignment, tracker lifecycle, metrics, redaction, ingestion errors, manifest integrity |
| Integration (mechanics) | `tests/integration/test_pipeline_synthetic.py` | no | pipeline flow, writers, metrics, cleanup, sampling; uses a **test-only mock detector** |
| Real inference | `tests/integration/test_real_inference.py` | yes | actual ONNX inference on a CC0 photograph and on the CC BY 3.0 clip |
| Benchmark | `benchmarks/benchmark_vision.py` | yes | measured throughput and latency, written as JSON |

## Honesty rules

* A green CI run **proves nothing about inference**: weights are git-ignored, so
  `-m "not real_model"` deselects every real-model test. The CI log shows those
  tests as skipped, and the README/report say so explicitly.
* Synthetic videos test plumbing only. They cannot establish detection accuracy.
* No Precision, Recall, F1, MOTA, HOTA or IDF1 is reported because the available
  footage has no ground-truth annotations.
* `-m real_model` tests assert concrete properties (vehicle classes found,
  boxes inside the frame, annotated video frame count, JSONL validity), not a
  particular confidence value that could silently drift.
