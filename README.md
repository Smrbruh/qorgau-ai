# QORGAU AI v0.1.0 Competition Edition

QORGAU AI runs vehicle detection and tracking on a local CPU, flags potential
yellow-line stopping and parking events, and presents them in a browser for
human review. The control center supports Kazakh, Russian and English.
Inference, review data and evidence stay on the host.

Developed for the Ulytau AI Hackathon 2026 case organized by Ulytau Hub for the
Department of Digital Technologies of Ulytau Region.

**Local demonstration gate passed. Municipal accuracy and pilot deployment are
blocked** pending authorized, independently annotated footage, measured zone
geometry and an approved operational policy. The system issues no fines or
legal findings.

## Windows quick start

Use a Windows x64 checkout or the unpacked source bundle with Python 3.11. The
committed frontend build starts without Node.js. Provision dependencies and the
model once while connected.

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[api,dev,browser]'
& $py -m pip check
& $py scripts/download_models.py --model yolox_nano
& $py -m qorgau doctor
```

Start the provisioned app while online or offline.

```powershell
& .\.venv\Scripts\python.exe -m qorgau serve --host 127.0.0.1 --port 8080
```

Open [the local control center](http://127.0.0.1:8080). A fresh database prints
a one-time password for `admin` unless an administrator password was supplied
through the environment. Change the initial password and keep the terminal
output private. For the unsigned startup wrapper, use a process-scoped setting.

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_control_center.ps1
```

The [Windows and offline demo guide](docs/control-center.md#1-start) covers
startup, sample acquisition, evidence review and the two demo modes. To rebuild
the frontend, use `npm ci` and `npm run build` from `frontend/` while provisioning.
The validation environment is recorded in the [CycloneDX SBOM](reports/p5_4-sbom.cdx.json).

## Offline demonstrations

Stage the authorized parking recording using the
[fixture URL and SHA-256 in the runbook](docs/control-center.md#reproduce-the-p5-demos-and-benchmark).
Edge and the Python browser extra must already be installed.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/validate_p5_browser.py --video artifacts/p5/parking.webm --output artifacts/competition/demo --frames 240 --port 8074
```

The demo runs real recording and labelled synthetic replay separately. It exercises
source import, the polygon editor, live preview, the review queue, hashed evidence
and restart. Re-run with a fresh output directory and optionally specify
`--mode pipeline` or `--mode synthetic`. The demo polygon illustrates the workflow.
Only ingest footage you are authorized to process.

## Architecture and integrity

Local file → checksum-verified **YOLOX-Nano** on ONNX Runtime CPU → **ByteTrack** →
**AST-VDE B4** → **SQLite** → **operator review**. Original B4 is the default.
Experimental context intelligence is a local pipeline opt-in via
`intelligence.enable_context_intelligence: true` in a configuration override.
The control center keeps B4 enabled and distinguishes real input from synthetic
replay. [Architecture](docs/architecture.md) · [Experimental configuration](reports/p5_2_1-context.md)

The API defaults to loopback and uses local authentication, role checks,
same-origin and CSRF controls. Evidence downloads verify length and SHA-256.
A transactional SHA-256 audit chain supports optional Ed25519 checkpoints
under separate key custody. The admin Security Center reports the actual
verification results. [Security commands and trust boundaries](SECURITY.md) · [Threat model](docs/threat-model.md)

The download script installs the pinned official Megvii `0.1.1rc0` ONNX asset
only after its SHA-256 matches the manifest. Weights ship separately. The
application provisions no runtime downloads. [Model provenance](models/README.md)

## Verified results

| Scope | Result |
| --- | --- |
| P5.1 paired Windows/Intel N100 application measurement | Median throughput improved from 10.84 to 16.16 FPS. [Optimization report](reports/p5_1-optimization.md) |
| P5.2 held-out synthetic stress scenarios | Original B4 F1 0.690 on that scenario set. [Scientific hardening](reports/p5_2-scientific-hardening.md) |
| P5.2.1 fresh locked synthetic comparison | B4 F1 0.711 and experimental F1 0.854. Paired change +0.143 [0.109, 0.179]. [Context report](reports/p5_2_1-context.md) |
| P5.5 bounded 1,500-frame real-video run | 17.32 FPS, 78.44% of four logical CPUs, 187.6 MiB sampled peak working set, 13.33 ms status API p95. [Validation report](reports/p5_5-validation.md) |

The clips model application behavior under specific local workloads. The
synthetic scores apply to their generated scenarios. Pilot use still needs
annotated evidence, field calibration, sustained-load testing and approved
safeguards. The deployment uses one local processing job and a shared workspace.
Remote TLS and native decoder isolation remain unverified. The Python advisory
inventory includes remaining findings. [Dependency and security findings](reports/p5_4-findings.md)

## Release and project ownership

- [Changelog](CHANGELOG.md), [competition release notes](docs/releases/v0.1.0.md)
  and [release checklist](docs/release-process.md)
- [Project state](PROJECT_STATE.md), [reports](reports/) and
  [third-party notices](THIRD_PARTY_NOTICES.md)
- QORGAU AI's project license remains pending owner approval. Third-party
  packages, model weights and footage retain their own terms.
