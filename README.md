![QORGAU AI Competition Edition, local traffic analytics and human review](docs/assets/brand/banner.svg)

[![CI on main](https://github.com/Smrbruh/qorgau-ai/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Smrbruh/qorgau-ai/actions/workflows/ci.yml)
[![Latest commit on main](https://img.shields.io/github/last-commit/Smrbruh/qorgau-ai/main?label=main%20updated&color=40576a)](https://github.com/Smrbruh/qorgau-ai/commits/main/)

[Product](#product) · [Quick start](#quick-start) · [Architecture](#architecture) · [Evidence and research](#evidence-and-research) · [Security](#security) · [Documentation](docs/README.md)

# QORGAU AI

A local traffic video workspace for reviewing potential yellow-line stopping
and parking events. It combines CPU inference, configurable zones, a live
preview and an evidence-linked review queue in Kazakh, Russian and English.
Developed for the Ulytau AI Hackathon 2026 municipal case.

**The local demonstration passed. Municipal accuracy and pilot deployment remain BLOCKED.**
The application records potential events for human review. It issues no fines or
legal findings.

[![Edge capture of Live Monitoring during the authorized parking-lot demo](docs/assets/showcase/live-monitoring.webp)](docs/showcase.md)

[Explore all six application views](docs/showcase.md) · [Watch the 8-second workflow GIF](docs/assets/showcase/workflow.gif) · [Competition Edition v0.1.0](docs/releases/v0.1.0.md)

## Product

| Workflow | What the operator can inspect |
| --- | --- |
| Import and configure | Local video, editable polygon vertices and demonstration zones |
| Monitor | Live processing preview, track overlays, session controls and potential events |
| Review | Event timeline, decision factors, evidence revisions and human review history |
| Operate locally | Session status, processing metrics and administrative integrity checks |

Real recordings and synthetic replay have distinct labels. Original AST-VDE B4
is the default. The experimental context engine is an opt-in for local pipeline
experiments. [Engine configuration](reports/p5_2_1-context.md)

## Quick start

Use Windows x64 and Python 3.11. Provision the environment and pinned model once
while connected. The committed frontend build starts without Node.js.

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[api,dev,browser]'
& $py scripts/download_models.py --model yolox_nano
& $py -m qorgau doctor
& $py -m qorgau serve --host 127.0.0.1 --port 8080
```

Open [the loopback control center](http://127.0.0.1:8080). On a fresh database,
the default bootstrap prints a one-time password for `admin`. Keep it private
and change it after signing in. For the unsigned PowerShell wrapper, the
runbook documents a process-scoped workaround. [Windows startup and offline demo](docs/control-center.md)

To reproduce the Edge workflows after provisioning, stage the
[authorized fixture and verify its SHA-256](docs/control-center.md#reproduce-the-p5-demos-and-benchmark).

```powershell
& $py scripts/validate_p5_browser.py --video artifacts/p5/parking.webm --output artifacts/competition/demo --frames 240 --port 8074
```

Use a fresh output directory. The validator runs separate real and synthetic
workflows. Add `--mode pipeline` or `--mode synthetic` to select one.

## Architecture

![Loopback browser, FastAPI control center, CPU vision worker, SQLite and evidence storage](docs/assets/diagrams/architecture.svg)

The worker decodes a local video, runs the pinned YOLOX-Nano ONNX model on the
CPU, associates vehicles with ByteTrack and passes source-time observations to
B4. AST-VDE evaluates the configured zones and presents a potential event when
its gates are met. SQLite retains the event and its review state. The release
provisions model weights separately. [Processing pipeline](docs/assets/diagrams/pipeline.svg) · [Architecture and data contracts](docs/architecture.md) · [Model provenance](models/README.md)

## Evidence and research

| Validation scope | Documented result |
| --- | --- |
| Paired P5.1 video workflow on Intel N100 | Median throughput improved from **10.84 to 16.16 FPS**. [Optimization report](reports/p5_1-optimization.md) |
| P5.5 bounded 1,500-frame real-video run on Intel N100 | **17.32 FPS**, **78.44%** of four logical CPUs, **187.6 MiB** sampled peak working set, **13.33 ms** status API p95. [Validation report](reports/p5_5-validation.md) |
| P5.2 held-out synthetic stress set | Original B4 F1 **0.690** on that set. [Scientific hardening](reports/p5_2-scientific-hardening.md) |
| P5.2.1 fresh locked synthetic scenarios | B4 F1 **0.711**, experimental F1 **0.854**, paired gain **+0.143** with 95% CI **[0.109, 0.179]**. [Context study](reports/p5_2_1-context.md) |

[![Locked synthetic context comparison with a zero-based F1 axis](docs/assets/diagrams/synthetic-context.svg)](reports/p5_2_1-context.md)

The synthetic studies report behavior under generated conditions. The video
runs measure workflow and host performance. Neither establishes municipal
accuracy or pilot capacity. [Paired throughput chart](docs/assets/diagrams/throughput.svg) · [Citation metadata](CITATION.cff)

## Security

Loopback is the default. The control center uses local roles, session and
origin controls, SHA-256 evidence verification, bounded retention and a
transactional audit chain. Administrators can verify an independently held
configuration baseline and optional Ed25519 checkpoints. The Security Center
shows actual integrity results. [Security architecture](docs/assets/diagrams/security.svg) · [Security and recovery](SECURITY.md) · [CycloneDX SBOM](reports/p5_4-sbom.cdx.json)

## Limitations and release

Municipal validation needs authorized, independently annotated footage,
measured geometry and an approved operational policy. The verified configuration
uses one local processing session and a shared workspace. Remote TLS, native
decoder isolation and sustained pilot workloads remain unverified. Python
dependency findings remain documented. The project license is pending owner
approval. [Known limitations](PROJECT_STATE.md#known-limitations) · [Dependency findings](reports/p5_4-findings.md) · [Release notes](docs/releases/v0.1.0.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
