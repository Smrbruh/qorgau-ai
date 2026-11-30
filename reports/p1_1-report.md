# P1.1 report — Vision hardening and technical audit

Status: **COMPLETE** (night accuracy and camera hardware remain explicitly open)
Date: 2026-11-30 · Branch: `feat/p1-hardening-p2-intelligence`
Base: `origin/main` @ `0574415` (P0/P1 already merged via PR #1)

## 1. Baseline reproduction

Recorded in `reports/p1_1_baseline.json` (raw: `artifacts/pytest-baseline.xml`,
`artifacts/benchmark_p11_baseline.json`).

| Item | Result |
| --- | --- |
| Tests before changes | 142 passed, 0 failed, 0 skipped |
| Benchmark (same clip, 300 frames, 30 warm-up) | 21.34 processed FPS, mean 45.6 ms, p95 53.9 ms, RSS 100.6 MiB |
| Inference mean | 36.98 ms |
| Environment | Intel N100, 4 cores, 16 GiB, Windows 11, ORT 1.20.1 CPU |

The previously reported P1 numbers were reproduced independently and are **not**
reused as measured facts in this report.

## 2. Audit outcome

13 findings: 1 HIGH, 4 MEDIUM, 7 LOW, 1 INFO. Full evidence and fixes in
`reports/p1_1-audit.md`. Headline fix: the detector filtered at 0.35 while ByteTrack's
low-score stage starts at 0.1, discarding **48 %** of detections before association.

## 3. Changes

| Change | File(s) |
| --- | --- |
| `low_confidence_threshold` (detector floor), reporting threshold unchanged | `config.py`, `detector.py`, `pipeline.py`, `configs/default.yaml` |
| Time-aware track expiry (`max_lost_seconds`) | `tracker.py`, `config.py` |
| Capture session ids, tracker reset on session change, engine session closure | `sources.py`, `contracts.py`, `tracker.py`, `intelligence/engine.py` |
| Bounded latency samples | `metrics.py`, `config.py` |
| Kalman numerical guards | `tracker.py` |
| Frame quality assessment + optional bounded enhancement | `vision/quality.py`, `contracts.py`, `pipeline.py` |
| ROI crop inference (opt-in) | `detector.py`, `config.py`, CLI `--roi` |
| Frame timeline sidecar for replay | `pipeline.py`, `intelligence/serialization.py` |
| Out-of-order timestamp accounting | `tracker.py`, `intelligence/engine.py` |
| Dimension diagnostics script | `scripts/diagnose_conditions.py` |

## 4. Night / low-light investigation

Measured, 120 frames per clip, detector floor 0.1 (raw JSON in `artifacts/diagnostics_*.json`):

| Clip | Quality flag | Detections/frame | ≥0.35/frame | Mean confidence |
| --- | --- | --- | --- | --- |
| Gothenburg (day) | `normal` | 7.78 | 3.53 | 0.365 |
| Avtocesta (night) | `low_light` (120/120) | 1.58 | 0.30 | 0.249 |
| Avtocesta + CLAHE | `low_light` | 2.26 (+43 %) | — | — |

Conclusion: enhancement helps but night support is **not solved**; it stays
experimental (`quality.enhance_low_light: false`). The `LOW_LIGHT` flag is propagated
to P2, which lowers geometry/observation quality and can block confirmation.

## 5. Small/distant vehicle (ROI) investigation

ROI `[0.15, 0.35, 0.70, 0.60]` on the daytime clip, 120 frames:

| Mode | Detections/frame inside the ROI |
| --- | --- |
| Full-frame, counted inside ROI | 5.54 |
| ROI crop inference | **7.38 (+33 %)** |

ROI crop keeps full-frame geometry (offset restored, clipped) but discards everything
outside the crop and does not measure faster. It remains opt-in
(`model.inference_roi`), full-frame stays the default. Tiling was not implemented: no
resource measurement justified the added complexity.

## 6. Model provenance

No official Megvii ONNX binary exists; the artifact is an Apache-2.0 re-upload. The
SHA-256 pins the exact bytes and every load verifies it. Re-exporting from the official
`.pth` requires a PyTorch+ONNX toolchain (~1 GB) against 7.6 GB free disk; it was not
executed. The reproducible procedure is documented in `docs/model-selection.md`; risk
R3 remains open and is recorded in the threat model.

## 7. Performance after hardening

Same clip, 300 measured frames, 30 warm-up, 4 threads. **Thermal caveat:** the N100 was
already throttled during the final runs (inference itself rose from 37 to 74 ms), so
absolute FPS is not a clean before/after comparison. Per-stage numbers isolate the
software cost.

| Run | FPS | E2E mean | E2E p95 | Inference mean | Quality | Engine | RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (before hardening) | 21.34 | 45.6 ms | 53.9 ms | 37.0 ms | — | — | 100.6 MiB |
| Hardened P1 (no zones) | 11.06 | 88.8 ms | 139.7 ms | 74.4 ms | 2.79 ms | — | 103.3 MiB |
| Integrated P1+P2 (zones, demo policy) | 10.36 | 94.8 ms | 158.6 ms | 80.1 ms | 2.73 ms | ~0.5 ms | 103.0 MiB |

Added software cost: **≈3.3–4.6 ms/frame** (quality 2.8, engine 0.5, tracking +1.3),
i.e. ~4–7 % of frame time at the observed clock. The remaining FPS drop is throttling,
not algorithm cost. The ≥10 FPS objective is still met even in the throttled state
(11.06 plain, 10.36 integrated), and was ~21 FPS in the cool baseline.

## 8. Testing

| Selection | Tests | Result |
| --- | --- | --- |
| Full suite | **234** | 234 passed, 0 failed, 0 skipped, 17.1 s |
| New P2 unit/integration tests | 92 | included above |
| Real-model tests | 5 | passed (weights present) |
| Lint/format | — | `ruff check` / `ruff format --check` clean |

Regression tests specifically cover F1 (low-score widening), F2 (time-aware expiry),
F3 (session identity), F4 (bounded samples), F8 (timestamp regressions).

## 9. Commands verified

```bash
python -m qorgau doctor
python -m qorgau models --download yolox_nano
python -m qorgau run --source data/raw/gothenburg.ogv --headless
python -m qorgau run --source data/raw/gothenburg.ogv \
  --zones configs/zones.example.yaml --policy configs/demo_policy.yaml \
  --events-output artifacts/demo/events_real.jsonl --output artifacts/demo/gothenburg_zones.mp4
python -m qorgau validate-zones --zones configs/zones.example.yaml
python -m qorgau analyze-tracks --input artifacts/demo/synthetic_tracks.jsonl \
  --zones configs/zones.synthetic-demo.yaml --policy configs/demo_policy.yaml \
  --output artifacts/demo/synthetic_events.jsonl
python -m qorgau benchmark --source data/raw/gothenburg.ogv --frames 300 --warmup 30 \
  --zones configs/zones.example.yaml --policy configs/demo_policy.yaml
python -m qorgau benchmark-intelligence --output artifacts/evaluation
```

## 10. Open items

1. Night detection remains unreliable (documented, quality-flagged, enhancement off).
2. Camera/RTSP/live preview still unverified on hardware.
3. Third-party ONNX provenance (R3) unchanged.
4. No hard cap on decode resolution (deferred).
5. Thermal throttling makes absolute FPS environment-dependent; per-stage costs are the
   reliable comparison.
