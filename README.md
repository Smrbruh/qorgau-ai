<p align="center">
  <img src="docs/assets/brand/banner.webp" width="100%" alt="QORGAU AI Competition Edition v0.2.0 candidate. Local traffic analytics and human review.">
</p>

<p align="center">
  <a href="https://github.com/Smrbruh/qorgau-ai/actions/workflows/ci.yml"><img src="https://github.com/Smrbruh/qorgau-ai/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://github.com/Smrbruh/qorgau-ai/commits/main/"><img src="https://img.shields.io/github/last-commit/Smrbruh/qorgau-ai/main?label=main%20updated&amp;color=40576a" alt="Latest commit on main"></a>
</p>

<p align="center">
  <a href="#product">Product</a> · <a href="#quick-start">Quick start</a> · <a href="#architecture">Architecture</a> · <a href="#research">Research</a> · <a href="#security">Security</a> · <a href="docs/README.md">Documentation</a>
</p>

<h1 align="center">QORGAU AI</h1>

<p align="center">Local CPU video analytics and evidence-linked human review for potential yellow-line stopping and parking events.</p>

**Local demonstration passed. Municipal field accuracy and pilot deployment remain BLOCKED.**

| 17.32 FPS | 13.33 ms | 187.6 MiB | 1,500 frames |
| :---: | :---: | :---: | :---: |
| Application throughput | Status API p95 | Sampled peak working set | Recorded-video workload |

Bounded Windows run on Intel N100, one local input. [P5.5 validation report](reports/p5_5-validation.md)

## Product

<a href="docs/showcase.md"><img src="docs/assets/showcase/live-monitoring.webp" width="100%" alt="Actual Edge capture of QORGAU AI Live Monitoring during the authorized parking-lot demo"></a>

Configure polygons, monitor local processing, compare evidence revisions and
record review decisions. Kazakh, Russian and English are available. Real
recordings and synthetic replay have distinct labels. Original AST-VDE B4 is
the default. The app issues no fines or legal findings. [Application gallery](docs/showcase.md)

<details>
<summary>Watch the eight-second workflow</summary>
<p><img src="docs/assets/showcase/workflow.gif" width="720" alt="Four actual Edge captures showing overview, polygon editing, live monitoring and event review"></p>
</details>

<table>
  <tr>
    <td width="50%"><a href="docs/assets/showcase/overview.webp"><img src="docs/assets/showcase/overview.webp" width="100%" alt="Operations overview with potential events and processing status"></a><br><strong>Operations overview</strong></td>
    <td width="50%"><a href="docs/assets/showcase/polygon-editor.webp"><img src="docs/assets/showcase/polygon-editor.webp" width="100%" alt="Polygon editor with editable vertices on the source frame"></a><br><strong>Polygon editor</strong></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/assets/showcase/live-monitoring.webp"><img src="docs/assets/showcase/live-monitoring.webp" width="100%" alt="Live monitoring with vehicle tracks and session controls"></a><br><strong>Live monitoring</strong></td>
    <td width="50%"><a href="docs/assets/showcase/event-review.webp"><img src="docs/assets/showcase/event-review.webp" width="100%" alt="Event detail with evidence revisions and human review controls"></a><br><strong>Event review</strong></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/assets/showcase/analytics.webp"><img src="docs/assets/showcase/analytics.webp" width="100%" alt="Analytics showing session history and host diagnostics"></a><br><strong>Analytics</strong></td>
    <td width="50%"><a href="docs/assets/showcase/security-center.webp"><img src="docs/assets/showcase/security-center.webp" width="100%" alt="Security Center showing actual audit, evidence and model checks"></a><br><strong>Security Center</strong></td>
  </tr>
</table>

## Quick start

On Windows x64, install Python 3.11 and provision the dependencies and pinned
model once while connected. The committed frontend starts without Node.js.

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[api,dev,browser]'
& $py scripts/download_models.py --model yolox_nano
& $py -m qorgau doctor
& $py -m qorgau serve --host 127.0.0.1 --port 8080
```

Open [the local control center](http://127.0.0.1:8080). On a fresh database, keep
the generated `admin` bootstrap password private and change it after signing in.
The runbook covers the unsigned PowerShell wrapper, the authorized demo clip
and running offline after provisioning. [Windows and offline runbook](docs/control-center.md)

## V1.3 research: specialized vision foundation

The V1.3 branch adds measured detector runtime optimizations (decode prefilter, cached
anchor grid, reusable letterbox canvas; post-processing 5.2–7.6 ms → 2.0–2.5 ms),
tracker-only recovery experiments, a license-gated dataset converter with
physical-scene-disjoint splits, and a QORGAU-Vision-Nano training foundation
(MobileNetV3-Small backbone, augmentation suite, AMP/checkpoint/early-stop, ONNX export
with numerical parity). Local CPU smoke: 1.09 s/epoch on 5 images, parity 4.29e-06.
Accuracy targets remain **blocked** without annotated evaluation data; 25 FPS was not
reached (median 23.77). See the [V1.3 report](reports/v1_3-training-foundation.md),
[dataset/license inventory](docs/v1_3-dataset-inventory.md) and
[GPU runbook](docs/v1_3-gpu-runbook.md). Cloud training was not provisioned.

V1.3.1 audits that foundation before GPU spend: detection mAP50/mAP50-95/P/R and
size-stratified recall, overlap-safe target assignment, mAP-based checkpoint
selection, verified resume and pretrained-weight loading, an Open Images acquisition
planner with explicit license/scene limits, and an architecture decision favouring a
four-class fine-tune of pretrained YOLOX-Nano over the fresh stride-16 head. See the
[V1.3.1 audit](reports/v1_3_1-training-audit.md) and
[ADR 0009](docs/decisions/0009-detector-architecture.md). No GPU was provisioned.

V1.3.2 integrates the pinned Apache-2.0 YOLOX 0.3.0 trainer as a submodule, transfers
the official Nano checkpoint into a 4-class (car/motorcycle/bus/truck) head, and
verifies a CPU loss step, checkpoint reload, ONNX export and pixel-level parity. GPU
readiness is **PARTIAL**: no GPU run and no independent traffic-camera validation set
exists (licensing **BLOCKED**). See the
[V1.3.2 report](reports/v1_3_2-yolox-training.md) and
[data readiness](docs/v1_3_2-data-readiness.md).

V1.3.3 measures the preprocessing mismatch on 624 previously exposed diagnostic frames:
BGR + centered padding improves mAP50 .383→.567, F1 .521→.624 and occluded recall
.065→.276 over the production RGB path, while padding alone changes almost nothing.
Production defaults are unchanged. The production ONNX graph emits raw centre/log-wh
(requires grid+exp decoding); the V1.3.2 decoded export is cxcywh, and its adapter was
corrected. See the [V1.3.3 report](reports/v1_3_3-preprocessing.md).

V1.3.4 freezes a validation protocol, selects BGR+centered (score 0.30) with
persistent-recovery tracking on exposed scenes, and re-evaluates once on the
**previously V1.2-evaluated** scene (diagnostic, not independent): mAP50 .643→.761,
IDF1 .543→.745, stationary coverage .375→.750, precision .761, F1 .761 vs .783.
Decision: **PARTIAL** — candidate is opt-in, production defaults retained. Control
Center measured 16.4–16.6 FPS, API p95 29–33 ms, 128 MiB.
See the [V1.3.4 report](reports/v1_3_4-validation-gate.md).

V1.3.5 closes the research line: V1.3.4 is reclassified as a **frozen diagnostic
re-evaluation** (the scene was already evaluated in V1.2), the candidate is exposed only
through `configs/experimental_v1_3_4.yaml` plus opt-in `QORGAU_CONFIG_PATH`, and a
P-C-C-P Control Center benchmark measures production 16.74 FPS vs candidate 15.57 FPS
(−7 %, 129 MiB). AP mAP aggregation and IDF1/coverage definitions were audited and the
AP omission bug fixed. Remaining blockers: no independent scene and no event
annotations. See the [V1.3.5 report](reports/v1_3_5-research-closure.md).

V1.4 finalizes the **v0.2.0 competition candidate** (not tagged; v0.1.0 remains the
released edition). It adds no features or models: it fixes mAP aggregation, audits the
metric definitions, rebuilds the offline frontend, and re-verifies the candidate in
Edge, offline inference, authentication, evidence integrity and the full regression
suite. Production defaults are unchanged; the experimental preprocessing candidate
remains opt-in. Field accuracy, event metrics and legal-violation accuracy remain
**BLOCKED**. See the [V1.4 readiness report](reports/v1_4-competition-readiness.md),
[release notes](docs/releases/v0.2.0.md), [demo runbook](docs/demo-runbook.md),
[defense notes](docs/defense-notes.md) and [pitch outline](docs/pitch-outline.md).

V2.0 verifies real-data options: UVH-26 (CC BY 4.0 data, Apache-2.0 models) is the
training source; HVSD labels are algorithm-generated and cannot serve as independent
temporal validation. A frozen 40-image UVH-26 subset measured production YOLOX-Nano at
mAP50 **0.220**, mAP50-95 **0.116**, small recall 0/10. DAMO-YOLO-T is PyTorch-only
(no ONNX) and is not runnable on the N100 without upstream export work. Decision:
fine-tune YOLOX-Nano first; no GPU was provisioned. See the
[V2.0 data-readiness report](reports/v2_0-data-readiness.md).

V2.1 prepares, but does not execute, the first UVH-26 YOLOX-Nano GPU pilot: conservative
4-class mapping (ambiguous classes excluded), GPU-side 1,500/300 image preparation with
dHash dedup and a reserved 200-image final set, verified official trainer semantics
(AP50-95 checkpoint selection, env-controlled epochs). **Execution is BLOCKED pending
explicit owner approval and cloud-training compliance**; no GPU, weights or metrics
exist. See the [V2.1 report](reports/v2_1-gpu-training-pilot.md).

V2.1.1 turns that plan into one executable L40S workflow
(`scripts/v2_1_1_run_pilot.sh`): CUDA check, isolated environment, checkpoint transfer,
GPU-side 1,200/300 image preparation with a reserved 200-image final set, one-epoch
budget gate, 20-epoch AMP fine-tune, ONNX export, pycocotools evaluation and packaged
artifacts, capped at $5. Cloud training is authorized; **provisioning and execution
remain pending owner action** — no weights or metrics are claimed. See the
[V2.1.1 report](reports/v2_1_1-executable-pilot.md).

## Architecture

![Local browser, FastAPI control center, CPU worker and SQLite](docs/assets/diagrams/architecture.svg)

![Six stages from local video through YOLOX-Nano, ByteTrack, AST-VDE B4, SQLite and human review](docs/assets/diagrams/pipeline.svg)

**Stack** · Python 3.11 · OpenCV · ONNX Runtime CPU · FastAPI · SQLite WAL · React · TypeScript · Vite

[System and data contracts](docs/architecture.md) · [Pinned model acquisition](models/README.md)

## Research

[![Paired N100 application throughput increased from 10.84 to 16.16 FPS](docs/assets/diagrams/throughput.svg)](reports/p5_1-optimization.md)

[![Locked synthetic comparison with B4 F1 0.711 and experimental F1 0.854](docs/assets/diagrams/synthetic-context.svg)](reports/p5_2_1-context.md)

P5.2 measured B4 F1 **0.690** on a separate held-out synthetic stress set. On the
locked P5.2.1 set, the experimental opt-in gained **0.143 F1** with a 95%
confidence interval of **[0.109, 0.179]**. These generated scenarios provide no
estimate of municipal accuracy. [P5.2 stress evaluation](reports/p5_2-scientific-hardening.md) · [P5.2.1 methodology](reports/p5_2_1-context.md)

## Security

![Loopback access, role and origin checks, evidence SHA-256, audit chain and separately held trust material](docs/assets/diagrams/security.svg)

Loopback is the default. Evidence downloads validate recorded length and SHA-256.
The transactional audit chain supports optional Ed25519 checkpoints, and the
admin Security Center reports actual verification results. [Security and recovery](SECURITY.md) · [Threat model](docs/threat-model.md) · [CycloneDX SBOM](reports/p5_4-sbom.cdx.json)

## Documentation, limitations and citation

[Documentation index](docs/README.md) · [v0.2.0 candidate notes](docs/releases/v0.2.0.md) · [v0.1.0 released edition](docs/releases/v0.1.0.md) · [Changelog](CHANGELOG.md) · [Citation metadata](CITATION.cff)

Municipal evaluation needs authorized and independently annotated footage,
measured geometry and an approved operational policy. The validated setup uses
one local processing session. Remote TLS, decoder isolation and sustained pilot
workloads remain unverified. The owner has yet to select the project license. [Project status](PROJECT_STATE.md#known-limitations) · [Dependency findings](reports/p5_4-findings.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
