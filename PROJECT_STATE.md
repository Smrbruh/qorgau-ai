# PROJECT_STATE

_Last updated: 2026-12-06 (V3 engineering training)_

## Objective

Local, CPU-first detection of potential yellow-line stopping/parking events for
**human review** in a municipal control center. No cloud AI, no automatic fines, no
legal verdicts, no face/plate recognition, no cross-camera identity.

## Current phase

* **V3 training-only staging verified.** The private D1 dry run verified all
  2,000 acquired images and preserved the original lock. The 256-image L40S
  profile tar is 893,327,360 bytes, and the 2,000-image E1 tar is
  6,804,305,920 bytes. Both figures are calculated from verified file lengths
  and the tar layout. A synthetic CPU test exercised time-limit recovery and
  latest-epoch ONNX export. Real training, transfer, GPU telemetry, and costs
  remain pending the exact phase grant and authorized L40S host.
  [Engineering runbook](docs/v3-engineering-training.md)
* **V3 local annotation pilot exercised.** Four CPU teachers processed 19 eligible
  SF01/VN01 frames. The run proposed 541 vehicle boxes and flagged 39 potential
  privacy regions. The reviewed-only COCO contains one existing human-reviewed
  frame and seven boxes. The training pseudo-label COCO is empty. The final run
  reused 57 YOLOX predictions, took 38.48 s after loading and peaked at 755.2 MiB.
  RT-DETRv2 at score 0.50 measured 768.05 ms median and 1,238.63 ms p95 on 19
  uncached frames. Human review speed, privacy recall and CUDA are unmeasured.
  The D1 lock still matches the operator approval. Real development freeze
  remains gated on rights and recording provenance.
  [Pilot workflow and measurements](docs/v3-pilot-annotation.md)
* **V3.2 launch blocked on authorized real inputs.** The D1 freeze now binds
  publisher image bytes to the acquisition lock and reports class-by-size
  coverage. The Nano preflight verifies and lists exactly the training
  selection and validation bytes required for transfer. Real E0 scoring,
  GPU telemetry and cost estimates await an authorized freeze and operator
  grant. [Launch runbook](docs/v3_2-launch-gate.md) ·
  [Readiness](research/v3.2/readiness.json)
* **V3.1 data tooling ready for selective acquisition after approval.** The
  pinned UVH-26 publisher index and four annotation checksums are recorded.
  Grouping was exercised on 100,000 synthetic image records. The CPU smoke
  still trains and resumes with test images and their manifest withheld.
  The E0–E4 matrix, augmentation ablations and read-only GPU preflight are
  implemented. Project research-use authorization, frozen real development
  data and checkpoint rights remain pending. See the
  [acquisition plan](docs/v3_1-data-acquisition.md) and
  [readiness report](research/v3.1/readiness.json).
* **V3.0 research foundation: PARTIAL.** The competition tag and four V2 ONNX
  artifacts were verified. Historical UVH validation metrics remain distinct
  from independent test results. The opt-in research CLI adds frozen dataset
  partitions, a YOLOX Nano/Tiny/S backend, local training, parity, and separate
  detection/tracking/event evaluation. See the [audit](reports/v3-baseline-audit.md),
  [protocol](docs/v3-experimental-protocol.md), [runbook](docs/v3-gpu-runbook.md)
  and [machine-readable preflight](research/v3/readiness.json). V3.1 training
  awaits authorized data, documented held-out scenes, and a bounded GPU
  profiling run. RTMDet remains an evaluated candidate for integration.
* **P0–P2: COMPLETE** (merged in `main` via PR #1; P2 delivered on
  `feat/p1-hardening-p2-intelligence`)
* **P3 backend: COMPLETE** — branch `feat/p3-p4-control-center`
* **P4 frontend: COMPLETE** — same branch
* **P5 local validation complete on Windows / Intel N100.** Field accuracy,
  calibration and pilot policy remain blocked. See [P5 report](reports/p5-report.md).
* **P5.1 CPU optimization complete.** Paired Windows/Intel N100 application runs
  improved from **10.84 to 16.16 FPS** (+49%) with identical track, timeline and
  event payloads after removing run IDs and review metadata. See the
  [P5.1 report](reports/p5_1-optimization.md).
* **P5.2 synthetic evaluation and engine indexing complete.** Read the
  [P5.2 report](reports/p5_2-scientific-hardening.md) for held-out results,
  uncertainty intervals and engine-only timing.
* **P5.2.1 context intelligence available for opt-in local runs.** The fresh
  locked synthetic evaluation reached F1 **0.854**. See the
  [P5.2.1 report](reports/p5_2_1-context.md).
* **P5.3 professional UI complete.** The operations workspace and evidence review
  were verified in Edge at 1920×1080 and 1366×768. See the
  [P5.3 report](reports/p5_3-ui.md).
* **P5.4 local security hardening complete.** The controller validates browser
  origins and evidence digests, records chained audit entries, and exposes
  admin-only integrity results. See the [P5.4 report](reports/p5_4-security.md)
  and [findings register](reports/p5_4-findings.md).
* **P5.5 local release validation complete.** The browser workflow, recorded
  replay comparison and integrity checks ran on the authorized parking-lot
  demo. Municipal field accuracy and pilot release remain **BLOCKED**.
  See the [P5.5 report](reports/p5_5-validation.md).
* **P6 Competition Edition v0.1.0 candidate verified.** The release branch
  integrates P5.5 on main. See the [release notes](docs/releases/v0.1.0.md)
  and [review and publication checklist](docs/release-process.md).
* **P7 repository showcase prepared.** Six 1440 × 900 Edge captures use the
  hashed, authorized parking-lot demo. The repository includes original SVG
  figures, publication artwork, citation metadata and an owner review checklist.
  All 16 visual assets rendered in Edge and total 782,304 bytes.
  [Gallery](docs/showcase.md) · [Documentation index](docs/README.md)
* **Official brand refresh.** The supplied shield and banner are used in the
  offline frontend, README and publication artwork. Edge recaptured seven
  views using the authorized demo. The browser validator passed at 1920 × 1080
  and 1366 × 768. [Brand assets](docs/repository-settings.md#social-preview)
* **V1 independent SVMOT research subset measured.** Evaluation covered 240
  frames from two held-out physical scenes. Detection precision/recall were
  .739/.393 and IDF1 was .391. Both engines missed all 14 labelled stationary
  occupancy targets. Municipal accuracy and pilot deployment remain blocked.
  [V1 evaluation](reports/v1-real-world-validation.md)
* **V1.1 research diagnosis.** The four-second V1 windows prevented the dwell
  gate even with publisher identities. In an eight-second diagnostic, both
  engines matched 1 of 4 targets with predicted inputs and 4 of 4 with
  oracle boxes. Configuration comparisons used separate development scenes.
  [Root-cause report](reports/v1_1-root-cause.md)
* **V1.2 vision recovery research.** The frozen candidate improved IDF1
  .539 → .682 and stationary event F1 .545 → .800 on one fresh physical scene.
  End-to-end FPS missed the minimum in both timing runs. The research
  candidate has no production promotion.
  [V1.2 report](reports/v1_2-vision-recovery.md)
* **V1.3 specialized vision training foundation.** Detector decode prefilter, cached
  anchor grid and reusable canvas cut post-processing from 5.2–7.6 ms to 2.0–2.5 ms;
  interleaved benchmark median 23.77 FPS (target 25 missed, minimum 15 passed, RSS
  105.8 MiB). Tracker-only recovery retains more observed tracks (18 vs 16) without
  an IDF1 claim. Dataset license gate + scene-disjoint conversion, MobileNetV3-Small
  training foundation, CPU smoke 1.09 s/epoch, ONNX parity 4.29e-06, and a pinned
  Brev GPU runbook were delivered. Accuracy targets remain blocked (no annotated
  evaluation data); no GPU was provisioned.
  [V1.3 report](reports/v1_3-training-foundation.md)
* **V1.3.1 pre-training audit complete.** The fresh MobileNetV3 head is not ready for
  GPU spend: our trainer cannot load the official YOLOX-Nano checkpoint, assignment
  dropped overlaps, model selection used loss and no detection mAP existed. Fixed
  overlap handling, added tested mAP50/mAP50-95/P/R/size-stratified metrics, switched
  checkpoint selection to held-out mAP, and verified resume. Untrained ONNX comparison:
  YOLOX-Nano 3.66 MB/0.90 M params/20–45 ms; QORGAU stride-16 w64 4.28 MB/23.9 ms;
  stride-8 is slower. Recommendation: fine-tune official YOLOX-Nano; fresh head is a
  fallback. Dataset planner enforces license limits (Open Images is not per-image
  verified and not scene-disjoint). No GPU provisioned; accuracy blocked.
  [V1.3.1 audit](reports/v1_3_1-training-audit.md)
* **V1.3.2 official YOLOX integration: PARTIAL GPU readiness.** Pinned Apache-2.0
  YOLOX 0.3.0 as a submodule, built the 4-class Nano architecture, transferred
  **636/642** tensors (only the six 80-class classification outputs reinitialized),
  and verified one official-loss CPU step, checkpoint reload, ONNX export
  (1×3549×9) and pixel-level parity (0.074 px). Preprocessing differs from the
  production detector (official BGR/top-left vs production RGB/centered); an exact
  adapter exists, production defaults unchanged. Independent traffic-camera
  validation is **BLOCKED** on licensing. No GPU was provisioned or executed.
  [V1.3.2 report](reports/v1_3_2-yolox-training.md)
* **V1.3.3 preprocessing experiment complete (diagnostic).** Four paired
  preprocessing configurations on 624 previously exposed frames show colour order,
  not padding, drives the gap: BGR+centered improves mAP50 .383→.567, F1 .521→.624,
  occluded recall .065→.276, IDF1 .304→.386 and stationary coverage .398→.627 versus
  the production RGB+centered path. Padding alone changes almost nothing; official
  BGR+top-left is between. Production defaults unchanged. ONNX contract verified:
  production output is raw centre/log-wh (requires grid+exp), while the V1.3.2
  decoded export is **cxcywh**; the adapter was fixed and tested. Small recall
  remains ≈0–0.4 %. No untouched evaluation scene was accessed.
  [V1.3.3 report](reports/v1_3_3-preprocessing.md)
* **V1.3.4 validation gate: PARTIAL.** Protocol frozen before fresh access. On exposed
  development scenes the frozen candidate is BGR+centered, score 0.30, persistent
  recovery (dev F1 .639, IDF1 .419 vs .352). On the **previously V1.2-evaluated**
  scene it improves mAP50 .643→.761, IDF1 .543→.745 and stationary coverage
  .375→.750, with precision .761 and F1 .761 vs .783. This is a frozen diagnostic
  re-evaluation, **not independent validation**. Control Center: 16.4–16.6 FPS, API
  p95 29–33 ms, 128 MiB, preview OK. Production defaults retained; candidate is
  opt-in only.
  [V1.3.4 report](reports/v1_3_4-validation-gate.md)
* **V1.3.5 research closure: PARTIAL.** Corrected the independence claim (V1.3.4 is a
  frozen diagnostic re-evaluation of a V1.2-evaluated scene, not independent).
  Exposed the candidate only via `configs/experimental_v1_3_4.yaml` and the opt-in
  `QORGAU_CONFIG_PATH`; production defaults unchanged. Interleaved Control Center
  benchmark: production 16.74 FPS vs candidate 15.57 FPS (−7 %), RSS ≈129 MiB.
  Fixed the AP bug that omitted classes with GT but no predictions; global IDF1 and
  heuristic coverage definitions documented. `origin/main` (`610569e`) merge-tree is
  conflict-free; release tag `v0.1.0` untouched. Remaining blockers: no independent
  scene, no event annotations.
  [V1.3.5 report](reports/v1_3_5-research-closure.md)
* **V1.4 competition finalization: PASS as a competition candidate, BLOCKED for
  field/pilot.** Version 0.2.0 candidate (v0.1.0 tag untouched). No new features,
  models, training or downloads. Full regression 334 tests (329 + 5 real-model), lint
  clean, frontend rebuilt; Edge workflows passed (two viewports, security/inference/
  crash recovery); offline inference and model checksum verified. Control Center
  production defaults: 16.74 FPS, API p95 30–58 ms, ≈128 MiB; experimental candidate
  15.57 FPS and opt-in only. `origin/main` `610569e` merge-tree conflict-free.
  Remaining blockers: no independent annotated traffic-camera scene, no event
  annotations, small-object/night recall weak.
  [V1.4 report](reports/v1_4-competition-readiness.md)

## Verified commands

V3 pilot annotation was exercised on Windows with Python 3.11 and Intel N100.
Ruff lint and format checks, the non-real-model and real-model suites and
`python -m qorgau doctor` passed. Headless Edge exercised proposal loading,
dragging, resizing, class shortcuts, explicit acceptance, export and resume
on a generated QA fixture. The test covered review mechanics without adding
reviews to the private pilot.

V3 local preflight used Python 3.11.9 on the Intel N100. Ruff lint and format
passed. The non-real-model suite passed 358 tests with one historical
checkpoint-dependent skip. All eight real-model tests and all 22 V3 tests
passed. `python -m qorgau doctor` verified the local default configuration and
weights. The synthetic Nano export passed decoded FP32 parity at a maximum
delta of 3.815e-06 input pixels and 7.451e-08 probability. GPU timing,
independent accuracy and production promotion remain pending.

```bash
python -m qorgau serve --port 8080          # control center + API + UI
python scripts/validate_p5_browser.py --video artifacts/p5/parking.webm --output artifacts/p5/demo
python scripts/validate_p53_browser.py --video artifacts/p5/parking.webm --output artifacts/p53/screens
python benchmarks/scientific_p52.py --output reports/p5_2-results.json
python -m pytest -q                         # 293 tests; 288 selected without weights
ruff check src tests scripts benchmarks     # clean
cd frontend && npm run build                # TypeScript strict + Vite bundle
```

The [control-center guide](docs/control-center.md) gives the versioned demo input,
synthetic-only and real-only invocations, and both Windows startup paths.

## P3 — backend

`src/qorgau/api/`:

| Module | Responsibility |
| --- | --- |
| `db.py` | SQLite (WAL) schema: users, tokens, sources, zones, sessions, events, evidence, audit |
| `auth.py` | PBKDF2 passwords, hashed session tokens, RBAC (admin/operator/viewer), CSRF guard, admin bootstrap |
| `schemas.py` | Pydantic input validation (paths, polygons, review actions, bounds) |
| `worker.py` | Single background processing job: real pipeline or synthetic replay, preview, persistence, stop |
| `app.py` | FastAPI routes, MJPEG preview, evidence serving, metrics, audit, static SPA |

Integration: `VisionPipeline` gained `frame_sink`, `event_sink` and `request_stop()`.
Real mode runs YOLOX-Nano + ByteTrack + AST-VDE over a local file. Synthetic mode
replays a fixed scenario through the real engine and is labelled synthetic.

Security: loopback bind by default, HttpOnly+SameSite=Strict cookies, CSRF header on
mutations, per-route roles, login rate limit, path-validated evidence, audited
mutations, no default credentials in the repo.

## P4 — frontend

`frontend/` React 18 + TypeScript + Vite, built bundle committed to
`frontend/dist` so the API serves it offline. Dark municipal theme, restrained yellow
accent, KK/RU/EN switch. Pages: Overview, Live monitoring (REAL/SYNTHETIC modes),
Sources, interactive SVG zone editor, Events & human review, Analytics & health,
Audit (admin), login.

## P3/P4 baseline measurements

| Measurement | Result |
| --- | --- |
| Full test suite | 250 passed, 0 failed, 0 skipped (41 s) |
| P3/P4 tests | 16 (auth, CSRF, RBAC, validation, dedup, worker persistence) |
| Frontend build | 38 modules, JS 186.7 kB (59.1 kB gzip), CSS 11.0 kB |
| Live HTTP flow | login → source → zones → 300-frame synthetic run → 1 event → evidence → review → audit |
| Real pipeline via API | 12-frame run completed, MJPEG preview streamed |
| P1/P2 benchmarks | unchanged from P1.1/P2 reports (no detector/tracker/engine change) |

## P5 verification and measurements

* Headless Edge exercised operator login, local video import, polygon editing, live
  preview and human review. A separate server process reopened the same database,
  preserving the session cookie, source, polygon, events, reviews and evidence hashes.
* Real YOLOX-Nano CPU / ByteTrack / AST-VDE processed 240 frames at 1920×1080,
  wrote 728 track observations, and produced one potential event in an illustrative
  polygon. The 240-frame synthetic replay produced one explicitly labelled event.
* On the Intel N100, the real-run application processed **11.33 FPS** over observed
  frames 20–239 during live preview. The server's sampled working set was **88.2 MiB
  idle and 189.4 MiB peak**. Loopback processing-status HTTP latency was **15.0 ms
  p50 and 16.0 ms p95** over 113 samples.
* Metadata evidence is bounded by 30 days, 64 MiB and 10,000 files. Retention runs
  at startup, hourly, and when writes exceed quota. It audits evictions and keeps
  source, review and run history available.

## P5.1 vision decisions

* Real-mode MJPEG renders on its own cadence and publishes the final processed
  frame. Every decoded frame still goes to detection, tracking and AST-VDE.
* Luminance measures use the same source sample grid with less conversion work.
  Postprocessing assigns classes after the existing score floor.
* ONNX Runtime remains the CPU backend. The model downloader uses the official,
  SHA-256-identical Megvii release. Independent checkpoint export is pending.
* Annotated daylight and night checks are small diagnostics. Low-light enhancement
  and ROI retain their existing opt-in configuration. Glare tone mapping,
  camera-motion estimation, OpenVINO and adaptive sampling stay in the benchmark.

## P5.2 intelligence results

* The independent perspective generator used 36 tuning and 96 held-out scenes
  over 12 stress cases. Under these synthetic assumptions, B4 F1 was 0.690
  (95% interval 0.653–0.726). Queues accounted for 27 of 31 B4 false positives.
  B4 missed all eight combined-stress positive episodes. The tuning-selected
  thresholds scored lower on held-out scenes, so the demo policy was retained.
* The frame-local radius grid matched the linear reference's event traces.
  Engine-only median at 200 tracks fell from 207.49 to 89.90 ms per frame
  on the N100. At 10 tracks the measured median rose from 2.39 to 2.74 ms.
* A session change emits its closing revision using the prior session clock.
  Queue retractions emit an inconclusive revision. The B2 baseline requires
  stationary time.

## P5.2.1 context results

* On 112 fresh paired scenes, F1 rose from 0.711 to 0.854, recall from 0.795 to
  0.830, and queue false positives fell from 32 to 3. Positive abstentions
  fell from 16 to 15. The candidate recovered one of eight combined positives.
* The pipeline setting `intelligence.enable_context_intelligence` enables
  scale-normalized lane-chain context, collective motion and conservative
  gap accounting. Default is `false` pending field evidence.
* Linear neighbor search is used below 32 tracks. The cutoff sweep matched
  grid evidence exactly and showed a lower query cost at 16 tracks.

## P5.3 operations workspace

* Compact navigation, original SVG branding, video-first monitoring and
  session telemetry use the existing offline API.
* Operators can edit polygon vertices by pointer or numeric coordinates,
  filter the review queue, compare stored evidence snapshots, and inspect
  event time and required gates alongside human review controls.
* KK, RU and EN cover operator controls and status labels. Real footage and
  synthetic replay are distinct. B4 remains the production default and the
  experimental engine remains a CLI opt-in.

## P5.4 security and reliability

* Production startup defaults to loopback. Browser requests have a Host
  allowlist, same-origin checks, bounded mutation bodies and security headers.
* Audit inserts maintain a transactional SHA-256 chain. The offline verifier
  supports separately stored Ed25519 checkpoints. Managed evidence downloads
  fail if content no longer matches the recorded checksum.
* The admin Security Center shows actual chain, evidence, model and config
  checks. The local backup command verifies SQLite and managed evidence.
  See [SECURITY.md](SECURITY.md) for setup, rollback and recovery.
* Edge completed 360 real-video inference frames in 34.969 seconds across
  125 successful status polls. A separate forced service exit was recovered
  on restart and audited.
* Full regression passed 272 tests, including the installed real-model fixture.
* The dependency inventory records remaining Python advisories. The QORGAU
  runtime avoids the flagged static-file and range code paths. npm audit
  reported zero findings after the Vite update.

## P5.5 release gate

* Edge verified source import, editing, CPU inference, monitoring, event
  persistence, evidence and operator review before and after restart.
* Original B4 and the opt-in experimental engine received identical observations
  from the real recording and labelled diagnostic cases. B4 remains default.
* The configuration baseline and signed audit checkpoint were exercised on a
  database with real and synthetic event evidence.
* The 1,500-frame N100 run measured 17.32 FPS, 78.44% of four logical CPUs,
  187.6 MiB sampled peak working set and 13.33 ms status API p95.
  Twenty-five targeted API/security tests and five real-model tests passed.
* npm reported zero advisories. The Python dependency risk assessment and
  loopback restriction carry forward from P5.4.

## P6 Competition Edition

* The integrated Windows candidate passed 272 tests, including the real model.
  Ruff lint and formatting, dependency consistency and the frontend build
  passed. The frontend bundle matched the committed tree.
* Edge verified separate 240-frame real and synthetic demonstrations, including
  human-review controls, evidence and restart. The official model was
  acquired in a fresh directory and passed manifest verification.
* The configuration baseline was verified and the signed Ed25519 checkpoint
  validated against all 17 audit entries in the P5.5 release-test database.
  Direct Windows startup with the enforced baseline also passed.
* The release scan classified seven tracked matches as examples or fixtures.
  The historical benchmark's local account path was removed from release content.
* B4 remains default. Municipal accuracy and pilot deployment remain blocked.
  Public distribution requires the owner's project license decision.

## Known limitations

1. Loopback is the verified deployment. Remote TLS and MFA are outside verified
   scope. Ed25519 checkpoints require separately managed signing keys and OpenSSL.
2. One processing job at a time. Dense field scenes and sustained pilot loads
   remain untested. The synthetic 200-track engine workload exceeds 50 ms per frame.
3. The evidence quota covers metadata files served through the review API. Tracks,
   timelines, metrics, original clips and backups require separate storage management.
4. Real-world event accuracy remains **BLOCKED** without authorized annotated footage.
5. Host ACLs, native decoder isolation, ancillary output quotas and tested
   dependency provisioning remain pilot deployment controls.

## Blockers

| Blocker | Impact |
| --- | --- |
| No authorized annotated yellow-line footage or measured geometry | field evaluation and calibrated pilot |
| No approved stop-duration, retention or access policy | pilot deployment |
| No pilot camera workload or sustained thermal run | deployment throughput and thermal validation |

## Key paths

```
src/qorgau/api/{app,db,auth,schemas,worker}.py
frontend/{src,dist}/...  scripts/{run_control_center,start_control_center.*,smoke_control_center,verify_live_http}.py
docs/{control-center,p5-handoff,architecture,roadmap,threat-model}.md
tests/integration/test_api.py
```

## Git

* P5 branch: `feat/p5-validation`
* Verified base: `feat/p3-p4-control-center` at `8b8044e`
* P5.1 branch: `feat/p5-1-vision-optimization` from P5 at `5e07a61`
* P5.2 branch: `feat/p5-2-scientific-hardening` from P5.1 at `5426f3d`
* P5.2.1 branch: `feat/p5-2-1-context-intelligence` from P5.2 at `1e2d632`
* P5.3 branch: `feat/p5-3-professional-ui` from P5.2.1 at `5cc899d`
* P5.4 branch: `feat/p5-4-security-reliability` from P5.3 at `56fd99d`
* P5.5 branch: `feat/p5-5-field-validation` from P5.4 at `9eed8c9`
* P6 branch: `release/v0.1.0-competition` from main `0bcc292`, with
  P5.5 `3668576` cherry-picked as `01bba6f`
* P7 branch: `feat/p7-repository-showcase` from main `5edc329`

## Recommended next steps

1. Review the P6 candidate and source attachment. Preserve the deployment backup.
2. Obtain authorized annotated footage, measured geometry and pilot policy.
3. Run the documented field evaluation and sustained pilot-hardware tests.

## V2.4 competition finalization

* Branch `feat/v2-4-competition-finalization` from `origin/main` `3e26152`.
* Three opt-in decoded four-class profiles: `performance` (V2.2/416), `balanced`
  (V2.2/640), `precision` (V2.3/768). Legacy `yolox_nano` remains the default/rollback.
* Contract verified: BGR, 0–255, top-left pad 114, NCHW static, decoded cxcywh,
  obj×class, no grid decode, runtime ids 2/3/5/7.
* Edge application benchmark (120 frames, 3 rounds): legacy 18.49 FPS, performance
  16.42, balanced 7.76, precision 4.87; recommended competition profile performance.
* 337 backend tests (0 fail, 1 skip) + 8 real-model tests; frontend build passes.
* Limitations: reused validation split, no independent test metrics, no field
  deployment; PyTorch parity not re-run locally; weights research-only pending rights.

## Final competition showcase

* Documentation base is main `65dd138`, which includes V2.4 `05bd5fd`.
* [Competition research](docs/competition-research.md) and
  [validation](docs/competition-validation.md) scope detector mAP, pipeline FPS,
  live telemetry and synthetic event results separately.
* [V2.4 candidate notes](docs/releases/v2.4-candidate.md) and the
  [offline runbook](docs/demo-runbook.md) cover optional learned provisioning
  with Legacy rollback. Published v0.1.0 is preserved.
* Documentation checks use `python scripts/validate_showcase_docs.py`. Edge
  rechecked a pinned 240-frame recording and the synthetic review workflow.
* Legacy and original B4 remain default. Field accuracy, municipal deployment
  and learned-weight public redistribution remain blocked.
