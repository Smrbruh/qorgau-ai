# Artifacts

Generated outputs live here: annotated videos, track JSONL, metrics and benchmark
JSON, test reports. Everything in this directory is git-ignored except this file.

Typical contents after a validation run:

```
artifacts/
  gothenburg_annotated.mp4     # annotated video rendered from real processed frames
  gothenburg_tracks.jsonl      # one JSON object per confirmed track per frame
  gothenburg_metrics.json      # latency/throughput/memory snapshot
  benchmark_default.json       # reproducible benchmark report
  annotated_frame.jpg          # convenience still extracted from the above
```

Artifacts are reproducible from the commands recorded in `reports/p1-report.md`.
They are not committed because they contain derived video frames of third-party
footage (CC BY 3.0 requires attribution and is better served by regeneration).
