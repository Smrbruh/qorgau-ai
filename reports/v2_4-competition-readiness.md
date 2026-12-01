# V2.4 — Competition finalization: learned model integration

**Decision: PASS for model integration and edge validation; field/violation accuracy
remains BLOCKED.** Branch `feat/v2-4-competition-finalization` from `3e26152`
(origin/main). Existing v0.2.0 behaviour and the legacy model remain the production
default and rollback. No training, new architecture, weights committed, or push/merge.

## 1. Acceptance gates

| Gate | Result |
| --- | --- |
| 1. All available models load | **PASS** — legacy + V2.2/416, V2.2/640, V2.3/768 on `CPUExecutionProvider` |
| 2. Pre/post-processing contract | **PASS** — BGR, float32 0–255, top-left pad 114, NCHW static, decoded cx/cy/w/h, obj×class, inverse letterbox, clipping |
| 3. Existing application functional | **PASS** — CLI runs with legacy and performance profiles; backend/frontend build |
| 4. No security regression | **PASS** — 337 backend tests incl. auth/RBAC/CSRF/evidence/audit; no API change |
| 5. Reproducible CPU benchmark | **PASS** — alternating 3-round application pipeline benchmark |
| 6. Mandatory regression tests | **PASS** — 337 selected, 0 failed, 1 skipped; 8 real-model passed |
| 7. Stable rollback | **PASS** — `QORGAU_PROFILE=legacy` (default) uses `yolox_nano` unchanged |
| 8. Honest limitations | **PASS** — see §7 |
| 9. No destructive Git | **PASS** — no rebase/reset/force |
| 10. No auto push/merge/publication | **PASS** — commit only, no push |

## 2. Models and provenance

| Profile | Model | Input | Output | SHA-256 (prefix) |
| --- | --- | --- | --- | --- |
| legacy | `yolox_nano` COCO | 416 | 1×3549×85 | `c789161e…` |
| performance | `qorgau_v2_2_416` | 416 | 1×3549×9 | `6fa7b4d2…4e85` |
| balanced | `qorgau_v2_2_640` | 640 | 1×8400×9 | `d8ad08b0…6360` |
| precision | `qorgau_v2_3_768` | 768 | 1×12096×9 | `d18861c1…96c2` |

Full hashes and provenance are in `models/manifest.json`. Weights live under
`models/profiles/` and are git-ignored. Class order verified against
`annotations_val.json`: car=0, motorcycle=1, bus=2, truck=3; mapped to runtime COCO ids
2/3/5/7. Scores are `objectness × class_probability` (confirmed by inspecting the
exported head, not the legacy raw 80-class path).

## 3. Contract verification

* All three graphs: static `1×3×416/640/768`, one `images` input, one `(1,N,9)` output,
  anchors 3549/8400/12096, providers exactly `CPUExecutionProvider`.
* No grid/stride decode: output is already `cx,cy,w,h` in model pixels.
* Top-left letterbox (not centered) with pad 114, BGR, no mean/std.
* Inverse transform subtracts pad, divides by scale, clips to frame.
* Empty/all-invalid outputs return `[]`; malformed shapes raise `DetectorError`;
  non-finite rows are dropped; scores clipped 0..1; NMS per class.
* `model.architecture: qorgau4_decoded` selects the new decoder; the legacy
  `coco80_raw` path is untouched.

Profiles: `configs/profiles/{performance,balanced,precision}.yaml`; select with
`QORGAU_PROFILE=performance|balanced|precision` (Control Center) or `--config` (CLI).
An unknown profile fails closed. Switching requires a process restart, which builds a
new pipeline and tracker, so no source tracking state crosses models.

## 4. Edge benchmark (actual application pipeline)

Windows 11, Intel N100, 16 GB; authorized Gothenburg clip 640×480, 120 frames/run,
3 rounds, 5 warm-up frames, alternating profile order. Application FPS includes
decode, preprocess, ONNX inference, postprocess and ByteTrack; it is **not**
inference-only FPS.

| Profile | Load ms | App FPS | P50 ms | P95 ms | P99 ms | Infer mean | RSS MB | CPU % || --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy | 123.6 | **18.49** | 48.2 | 82.8 | 185.5 | 44.9 | 104.0 | 65.4 |
| performance | 197.3 | **16.42** | 55.1 | 89.8 | 160.4 | 49.0 | 104.6 | 66.0 |
| balanced | 172.6 | 7.76 | 117.0 | 179.4 | 322.0 | 114.6 | 130.2 | 67.1 |
| precision | 165.7 | 4.87 | 182.9 | 317.2 | 514.6 | 187.0 | 145.1 | 65.6 |

The earlier synthetic 768-faster-than-640 ordering **did not reproduce**: repeated
application runs show 640 at 7.8 FPS and 768 at 4.9 FPS, consistent with pixel count.
Raw runs: `reports/v2_4-edge-benchmark.json`.

**Recommended competition profile: performance** (16.4 FPS, ~104 MB, best
accuracy/throughput trade-off of the new models). Production default remains legacy
until an owner decision; enable with `QORGAU_PROFILE=performance`; roll back with
`QORGAU_PROFILE=legacy` or unsetting it. No default YAML was changed.

## 5. Runtime and security

No changes to ByteTrack, zones/homography, stationarity, queue suppression, violation
state machine, evidence hashing, Ed25519 audit, auth, RBAC or CSRF. Only the detector
construction/decoding path and profile selection changed. Profile integrity is checked
by the same model-manifest SHA-256 mechanism. The full backend suite, including
security tests, passes; frontend `npm run build` passes (no frontend test script
exists).

Regression coverage added: profile/config contract, four-class mapping, obj×class
scoring, decoded/NMS/duplicate handling, non-finite/malformed rejection, letterbox
inverse clipping, default/rollback, all three model shapes/providers. Tests that load
weights are marked `real_model`.

## 6. Research results preserved (reported, not re-run)

| Model | mAP50 | mAP50-95 |
| --- | ---: | ---: |
| V2.2 @416 | 70.6% | 48.5% |
| V2.2 @640 | 77.6% | 55.7% |
| V2.3 @768, NMS 0.50 | 78.6% | 57.8% |

Research: NVIDIA L4 24 GB, 3 experiments, 170 epochs, 12 resolutions, 12 NMS
configurations, 1,194 training / 298 validation images, ~$4.48 credit reduction, all
archives SHA-256 verified, instance terminated, fully local inference. These are
PyTorch validation numbers from the research artifacts, not re-measured here.

## 7. Limitations and blockers

1. Repeatedly reused validation split; no camera-disjoint guarantee; **no independent
   test metrics** for V2.2/V2.3.
2. No municipal field deployment; no 95% accuracy claim.
3. Detection mAP is **not** violation-classification accuracy; no precision/recall/F1/
   IDF1/violation accuracy is reported here (no valid ground truth).
4. ONNX structural validation passed; **PyTorch real-input parity was not re-run
   locally** (no PyTorch). V2.2 research parity artifact: max abs 0.040, relative
   9.7e-5; V2.3 archive has no parity file.
5. UVH-26 underlying Safe City image rights need confirmation before public weight
   redistribution or commercial deployment. Weights are research-use only in this
   candidate.
6. No live profile switch UI/API: switching is a restart; this is intentional and
   resets tracking state safely.
7. Benchmark is a single N100 host under normal desktop load; absolute numbers are
   indicative, relative ordering is the decision signal.

## 8. Files and commit

Changed: `src/qorgau/config.py`, `src/qorgau/vision/detector.py`,
`src/qorgau/vision/learned.py`, `src/qorgau/api/worker.py`,
`src/qorgau/api/integrity.py`, `models/manifest.json`, `configs/profiles/*`,
`tests/unit/test_v2_4_profiles.py`, `tests/unit/test_models.py`,
`scripts/v2_4_benchmark_profiles.py`, `.gitignore`, docs and this report.

Suggested commit:
`feat(v2_4): integrate opt-in UVH-26 YOLOX profiles with decoded 4-class detector`
