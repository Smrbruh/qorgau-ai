# V2.4 validation and deployment readiness

[Project overview](../README.md) · [Research results](competition-research.md) · [Operator runbook](demo-runbook.md)

## Validation matrix

| Check | Result | Evidence and scope |
| --- | --- | --- |
| Backend unit and integration | 337 selected, 336 passed, 1 skipped, 0 failed | V2.4 integration run, including identity, review and security controls |
| Real-model tests | 8 passed | V2.4 integration with supplied model artifacts |
| Frontend build | Passed | V2.4 integration built the offline static frontend |
| Targeted local tests | 22 passed | Model and profile tests re-run on the documentation base |
| Local regression | 330 passed, 7 skipped | 337 selected on the documentation base. The local runtime environment lacks optional PyTorch and the training checkpoint |
| Local real-model recheck | 8 passed | Official Legacy and provisioned learned artifacts |
| Isolated Edge smoke | Passed | Login, source registration, persisted zone, synthetic event, review, integrity, Kazakh localization and a separate 240-frame run with Performance on the pinned parking-lot fixture |
| Upstream CI | Passed | Main commit `65dd138`, lint and OS-matrix jobs, excluding real-model tests |
| Controlled CPU benchmark | Completed | One Intel N100 Windows host, 120 scored frames per run and three alternating rounds |
| Manual recorded video | Completed, zero potential events | One Full HD local source, no independent event labels |
| Synthetic positive control | One potential event, human review and integrity checks completed | Generated observations, 300 frames |
| Independent field and pilot gate | Blocked | Authorized annotated field evaluation, approved deployment controls and sustained workload validation pending |

Test selections overlap. The integration test counts come from the preserved report. [V2.4 integration report](../reports/v2_4-competition-readiness.md) · [Main CI run](https://github.com/Smrbruh/qorgau-ai/actions/runs/46734914695) · [Test guide](testing.md)

## Controlled edge benchmark

![Controlled throughput across Legacy, Performance, Balanced and Precision](assets/diagrams/edge-throughput.svg)

Windows 11, Intel N100, CPU-only, authorized 640 × 480 Gothenburg recording. The benchmark used 120 frames per run, a five-frame warm-up and three rounds with alternating profile order. Throughput includes decode, preprocessing, inference, postprocessing and ByteTrack. Latency is per processed pipeline frame. The benchmark excludes Control Center browser preview, HTTP and operator-review work. RSS is the median of each run's sampled peak working set in **MiB**, based on the byte divisor in the metrics code. [Machine-readable measurements](../reports/v2_4-edge-benchmark.json) · [Benchmark implementation](../scripts/v2_4_benchmark_profiles.py) · [Memory sampling](../src/qorgau/vision/metrics.py)

| Profile | Pipeline FPS | Frame p95 | Frame p99 | Sampled RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Legacy | 18.49 | 82.8 ms | 185.5 ms | 104.0 |
| Performance | 16.42 | 89.8 ms | 160.4 ms | 104.6 |
| Balanced | 7.76 | 179.4 ms | 322.0 ms | 130.2 |
| Precision | 4.87 | 317.2 ms | 514.6 ms | 145.1 |

The benchmark JSON uses a repository-relative identifier for the clip. The recorded measurements are unchanged.

After acquiring the attributed clip and separately provisioning all four artifacts, run from the repository root on the comparable host. The explicit output path keeps new measurements separate from the preserved report.

```powershell
.\.venv\Scripts\python.exe scripts/v2_4_benchmark_profiles.py --video data/raw/gothenburg.ogv --frames 120 --rounds 3 --output artifacts/v2_4-edge-local.json
```

## Manual Full HD recording

The latest completed local video session in the manual record used 1920 × 1080 input at 59.94 source FPS, processed **1,800 frames** and emitted **zero potential events**. The source metadata, saved demonstration polygon and completion counts were corroborated from the local database. The owner recorded **21.8 FPS** at completion and **86.2 MiB** process memory after completion. The session database does not preserve those two live telemetry readings. The recorded source rate, manual throughput and after-run memory represent different measurements. No accuracy or real-time 60 FPS claim follows from the session.

## Synthetic positive control

A separate **Synthetic replay** processed 300 generated frames and emitted one potential event for track 1 in `zone_a` at **7.3 s observed stationary duration**. The operator compared evidence revisions and recorded **ACCEPTED** for the synthetic test. The replay verifies the event, evidence and review lifecycle. A synthetic review decision has no legal meaning. The original artifacts stay local.

| Manual Security Center check | Result |
| --- | --- |
| Audit chain | 17 records verified |
| Evidence | 2 of 2 file digests verified, zero integrity errors |
| Model checksum | Verified |
| Configuration baseline | Absent |
| Browser transport | Local HTTP |
| Signed checkpoint | Activation not established for this run |

The chain and evidence counts and hashes were independently rechecked against the local archive. [Security and recovery guide](../SECURITY.md) · [Prior signed-checkpoint validation](../reports/p5_5-validation.md)

## Validate the documentation

From the repository root, run the local checker for Markdown links, heading
anchors, SVG structure and documentation asset sizes.

```powershell
.\.venv\Scripts\python.exe scripts/validate_showcase_docs.py
```

## Readiness boundaries

- **Verified locally** — Offline CPU execution, opt-in model loading, bounded recorded-video sessions, synthetic positive control and local security checks.
- **Experimental** — Learned detector selection and the optional context engine. Legacy and B4 remain default. The configuration baseline and offline signing controls are available separately.
- **Blocked** — Municipal accuracy and pilot deployment require independently annotated representative scenes, calibrated geometry and an approved operational policy. Learned-weight public redistribution requires rights confirmation.
- **Unverified** — Independent camera-disjoint V2.2/V2.3 test metrics, final real-input PyTorch/ONNX parity, sustained multi-camera load and remote deployment security.
