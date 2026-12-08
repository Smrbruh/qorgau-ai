<img src="docs/assets/brand/banner.webp" width="100%" alt="QORGAU AI. Edge Intelligence for Urban Traffic Safety. Competition Candidate V2.4.">

<h1 align="center">QORGAU AI</h1>

<p align="center">Offline computer vision, secure evidence and human decision support for yellow-line traffic zones</p>

<p align="center">
  <a href="https://github.com/Smrbruh/qorgau-ai/actions/workflows/ci.yml"><img src="https://github.com/Smrbruh/qorgau-ai/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://github.com/Smrbruh/qorgau-ai/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/published-v0.1.0-40576a" alt="Published edition v0.1.0"></a>
</p>

<p align="center">
  <a href="#product-demonstration">Demo</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#system-architecture">Architecture</a> ·
  <a href="#research">Research</a> ·
  <a href="#security">Security</a> ·
  <a href="docs/README.md">Docs</a>
</p>

**V2.4 competition candidate · Local demonstration verified · Municipal accuracy and pilot deployment blocked**

**Bakdaulet Sotsial** · Astana IT University, School of Cybersecurity · Ulytau AI Hackathon 2026, Yellow Line Guard

| 78.6% | 16.43 FPS | 21.8 FPS | 3.58 MiB |
| :---: | :---: | :---: | :---: |
| Precision mAP@50 on a reused validation split | Performance profile, controlled Intel N100 pipeline benchmark | Separate owner-recorded Full HD manual session | Performance ONNX artifact |

Three GPU experiments totalled **170 training epochs** using an NVIDIA L4 with **24 GB GPU memory**. The application runs on a local CPU after provisioning and offers **Kazakh, Russian and English**. [Research record](docs/competition-research.md) · [Controlled benchmark](reports/v2_4-edge-benchmark.json) · [Manual validation scope](docs/competition-validation.md)

## Overview

A vehicle inside a yellow-line polygon may be passing through, waiting in a queue or stopped. QORGAU AI combines detection, track history, observed dwell and context to surface **potential** stopping events. An operator examines evidence and records a decision. Inference and case records stay local, with no cloud inference APIs or automatic enforcement.

## Product demonstration

<a href="docs/showcase.md"><img src="docs/assets/showcase/v24-real-monitoring.webp" width="100%" alt="Actual Microsoft Edge capture of QORGAU AI tracking vehicles in the authorized parking-lot demonstration"></a>

The capture shows V2.4 Performance tracking vehicles inside an illustrative zone on the authorized parking-lot fixture. A separate owner-recorded Full HD session finished with zero potential events. **Synthetic replay** separately exercised event creation, evidence and human review. [Application gallery](docs/showcase.md) · [V2.4 validation](docs/competition-validation.md)

<details>
<summary>Open the eight-second application walkthrough</summary>

<img src="docs/assets/showcase/workflow.gif" width="760" alt="Four real Edge captures showing overview, polygon editing, live monitoring and event review">

</details>

<table>
  <tr>
    <td width="50%"><a href="docs/showcase.md#polygon-editor"><img src="docs/assets/showcase/polygon-editor.webp" width="100%" alt="Polygon editor with editable vertices and a source frame"></a><br><strong>Zone configuration</strong></td>
    <td width="50%"><a href="docs/showcase.md#event-review"><img src="docs/assets/showcase/event-review.webp" width="100%" alt="Event details, evidence revisions and review controls"></a><br><strong>Evidence-linked review</strong></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/showcase.md#analytics"><img src="docs/assets/showcase/analytics.webp" width="100%" alt="Processing sessions and host diagnostics"></a><br><strong>Analytics and health</strong></td>
    <td width="50%"><a href="docs/showcase.md#security-center"><img src="docs/assets/showcase/security-center.webp" width="100%" alt="Admin checks for audit chain, model, evidence and configuration"></a><br><strong>Security Center</strong></td>
  </tr>
</table>

## Key capabilities

- **Vision** — YOLOX-Nano detection of cars, motorcycles, buses and trucks, with optional domain fine-tunes and session-scoped ByteTrack identities.
- **Event reasoning** — Configurable polygons, observed stationary dwell and gated AST-VDE decisions. Original B4 is the default. The separately studied context engine is opt-in.
- **Operator workflow** — Local video, live telemetry, review queue, evidence revisions and human decisions in three interface languages.
- **Trust** — Role-based access, verified model and evidence digests, audit chaining and optional offline checkpoints.

## Model profiles

| Profile | Detector | Input | mAP@50 / mAP@50–95 | Intel N100 FPS |
| --- | --- | ---: | ---: | ---: |
| **Legacy · default** | Official YOLOX-Nano, COCO | 416² | — | **18.49** |
| **Performance · demo opt-in** | QORGAU V2.2 fine-tune | 416² | 70.6% / 48.5% | **16.42** |
| Balanced · opt-in | QORGAU V2.2 fine-tune | 640² | 77.6% / 55.7% | 7.76 |
| Precision · opt-in | QORGAU V2.3 refinement | 768² | **78.6% / 57.8%** | 4.87 |

mAP is from PyTorch on the reused UVH-26 validation split. N100 FPS is from a separate ONNX application-pipeline benchmark on recorded video. Learned ONNX weights require independent authorized provisioning. [Model contract and provisioning](models/README.md) · [Benchmark protocol](docs/competition-validation.md#controlled-edge-benchmark)

## System architecture

![Loopback browser and FastAPI control plane, CPU vision worker, SQLite WAL and evidence files](docs/assets/diagrams/architecture.svg)

![Local video, preprocessing, YOLOX-Nano, decoding, ByteTrack, AST-VDE, potential event, evidence and human review](docs/assets/diagrams/pipeline.svg)

AST-VDE joins source-time vehicle observations to operator-defined zones, evaluates motion and observed dwell, and applies quality and context gates. A potential event includes an explanation and remains subject to human review. [System and data contracts](docs/architecture.md) · [AST-VDE engine](docs/ast-vde.md)

**Stack** · Python · OpenCV · ONNX Runtime CPU · FastAPI · SQLite WAL · React · TypeScript · Vite

## Research

Bakdaulet Sotsial prepared the UVH-26 subset, mapped four vehicle classes and fine-tuned pretrained YOLOX-Nano models on an author-managed GPU instance. Three runs of 20, 100 and 50 epochs produced compact ONNX profiles for CPU deployment. The split contained **1,194 training** and **298 validation** images. [Training infrastructure, methodology and complete sweeps](docs/competition-research.md)

<a href="docs/competition-research.md"><img src="docs/assets/diagrams/training-pipeline.svg" width="100%" alt="Four-class dataset preparation, GPU fine-tuning, validation, export, SHA-256 and local CPU deployment"></a>

<a href="docs/competition-research.md#detector-validation"><img src="docs/assets/diagrams/learned-validation.svg" width="100%" alt="Precision had the highest reused-split PyTorch AP, at 78.6 percent mAP at IoU 0.50 and 57.8 percent across IoU 0.50 to 0.95"></a>

<a href="docs/competition-validation.md#controlled-edge-benchmark"><img src="docs/assets/diagrams/edge-throughput.svg" width="100%" alt="Controlled Intel N100 pipeline throughput from 18.49 FPS for Legacy to 4.87 FPS for Precision"></a>

Historical AST-VDE evaluation measured **0.711 → 0.854 event F1** from B4 to the experimental candidate on locked synthetic cases (paired gain +0.143, 95% CI [0.109, 0.179]). These results describe generated scenarios. [Research history and evaluation scope](docs/competition-research.md#historical-vision-and-ast-vde)

## Quick start

From the repository root on Windows x64 with Python 3.11. Install dependencies and fetch the pinned Legacy model once while connected. The committed web build makes Node.js optional for operation.

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[api]'
& $py scripts/download_models.py --model yolox_nano
& $py -m qorgau doctor
Remove-Item Env:QORGAU_CONFIG_PATH -ErrorAction SilentlyContinue
$env:QORGAU_PROFILE = 'legacy'
& $py -m qorgau serve --port 8080
```

Open the [local workspace](http://127.0.0.1:8080). A fresh instance creates an `admin` account. Keep the generated bootstrap password private and change it after sign-in. For the optional learned profile, first provision the compatible SHA-256-pinned files, set `$env:QORGAU_PROFILE = 'performance'` and restart. Set it to `legacy` and restart to roll back. [Learned profile files](models/README.md#v24-learned-profiles) · [Offline and PowerShell runbook](docs/demo-runbook.md)

Register an authorized local clip, draw and add a polygon, then select **Save all zones**. Confirm it reappears after reopening the editor and start a new session. Run **Synthetic replay** separately to exercise potential-event review and evidence verification. [Operator walkthrough](docs/demo-runbook.md#browser-workflow)

## Security

![Browser session, authenticated and authorized API, verification and independently held optional checkpoint material](docs/assets/diagrams/security.svg)

Loopback-first access uses salted password hashes, protected sessions, CSRF checks, role enforcement and login throttling. The local store pairs model and evidence SHA-256 checks with a transactional audit chain. An optional independently held Ed25519 checkpoint anchors a known audit prefix. Review decisions are recorded by the operator. [Security and recovery](SECURITY.md) · [Evidence lifecycle](docs/assets/diagrams/evidence-lifecycle.svg) · [Threat model](docs/threat-model.md) · [SBOM](reports/p5_4-sbom.cdx.json)

## Validation and reproducibility

The V2.4 integration report records **336 backend passes, 1 skip, 8 real-model passes and a successful frontend build** as separate checks. The manual positive control processed **300 synthetic frames**, created **one potential event**, and recorded a human review with **2/2 evidence files** and **17 audit records** verified. The manual instance used local HTTP and its configuration baseline was absent. [Validation matrix and commands](docs/competition-validation.md) · [Integration report](reports/v2_4-competition-readiness.md)

## Deployment readiness

| State | Scope |
| --- | --- |
| **Verified locally** | Offline CPU execution, bounded recording, operator review and integrity checks |
| **Opt-in research** | Learned detector profiles and experimental AST-VDE context |
| **Blocked** | Municipal accuracy, a pilot deployment and public redistribution of learned weights |
| **Unverified** | Independent camera-disjoint learned-model accuracy, final real-input PyTorch/ONNX parity, sustained multi-camera operation and remote deployment security |

## Documentation and citation

[Documentation index](docs/README.md) · [Candidate brief](docs/releases/v2.4-candidate.md) · [Published v0.1.0](https://github.com/Smrbruh/qorgau-ai/releases/tag/v0.1.0) · [Changelog](CHANGELOG.md) · [Citation](CITATION.cff) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Cite the software commit and the specific evaluation report when using project results.
