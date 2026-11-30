# QORGAU AI

**Autonomous spatio-temporal traffic violation detection — Yellow Line Guard**

Ulytau AI Hackathon 2026 · case customer: Department of Digital Technologies of
Ulytau Region · organizer: Ulytau Hub (Astana Hub regional branch)

> **Phase status:** P0–P4 are complete. The system detects, tracks and produces
> **potential** stopping/parking events inside configured zones, stores them in a
> local SQLite control center, and supports human review through a local web UI. It
> never decides that a violation occurred, never issues fines, and never makes legal
> findings. P5 (field hardening) is not implemented.

## The problem

Vehicles stop or park on yellow-line sections where stopping is prohibited. A camera
can see the road, but nobody watches every stream. QORGAU AI is designed to run
locally at the camera/edge, detect vehicles, track them over time, and — in later
phases — flag *potential* prohibited stops inside defined yellow-line zones for human
review, without sending footage to a cloud service and without making legal
decisions on its own.

## What exists today (P1)

```
video source → decode → YOLOX-Nano detection → ByteTrack tracking → observations
```

* Real YOLOX-Nano ONNX inference on the CPU (ONNX Runtime), no cloud calls.
* ByteTrack multi-object tracking with per-source, session-scoped ids.
* Track observations as JSONL, annotated MP4 export, latency/throughput metrics.
* Verified model acquisition: manifest + SHA-256, atomic placement, no silent
  downloads.
* CLI, validated YAML configuration, benchmark harness, tests including real
  inference on real footage.

P2 adds the **AST-VDE** intelligence engine on top of those observations:

* configured **polygon zones** (`NO_STOPPING` / `NO_PARKING` / `MONITOR_ONLY`) with
  spatial hysteresis — operator policy areas, *not* automatic yellow-line recognition;
* optional ground-plane **calibration** (homography). Without it the engine reports
  pixel proxies only and never metres or km/h;
* robust **motion/stationarity** estimation (half-window median drift, hysteresis,
  observed vs unobserved duration);
* **queue-aware context** (queued vehicles are exempt), occlusion handling and
  quality gates;
* an explicit **state machine** and **explainable potential events** (`PENDING_REVIEW`).

What still does **not** exist: dashboard, storage, review UI, enforcement workflow,
plate/face recognition, cross-camera identity.

### Intelligence commands

```bash
python -m qorgau validate-zones --zones configs/zones.example.yaml
python -m qorgau run --source data/raw/demo.mp4   --zones configs/zones.example.yaml --policy configs/demo_policy.yaml   --events-output artifacts/events.jsonl   --output artifacts/annotated.mp4 --headless
python -m qorgau analyze-tracks --input artifacts/tracks.jsonl   --zones configs/zones.example.yaml --output artifacts/events.jsonl
python -m qorgau benchmark-intelligence --output artifacts/evaluation
```

Event schema and semantics: [`docs/event-schema.md`](docs/event-schema.md). Zones:
[`docs/zone-configuration.md`](docs/zone-configuration.md). Calibration:
[`docs/calibration-guide.md`](docs/calibration-guide.md). Engine design:
[`docs/ast-vde.md`](docs/ast-vde.md) and
[`docs/mathematical-model.md`](docs/mathematical-model.md).

## Control center (P3/P4)

A local-only FastAPI + SQLite backend and a React/TypeScript control center:
sources, interactive polygon zones, live processing with annotated MJPEG preview,
persistent events, evidence, human review, RBAC, audit log, analytics and KK/RU/EN
interface. No CDN, no cloud AI, no default password.

```bash
# Windows
./scripts/start_control_center.ps1
# Linux / macOS
./scripts/start_control_center.sh

# or directly
python -m qorgau serve --port 8080      # http://127.0.0.1:8080
```

The first start creates `admin`. Set `QORGAU_ADMIN_PASSWORD` beforehand, otherwise a
random password is printed once. `frontend/dist` is committed so the UI works without
Node.js; rebuild with `cd frontend && npm install && npm run build`.

Two processing modes are explicitly labelled in the API and UI:

* **REAL VIDEO** — the actual YOLOX/ByteTrack pipeline over a local file;
* **SYNTHETIC REPLAY** — a fixed synthetic scenario through the real P2 engine,
  rendered schematically. It is **not** camera footage and produces no real-world
  claims.

Backend/security/operations details: [`docs/control-center.md`](docs/control-center.md).

## Architecture

```mermaid
flowchart LR
    S["Video source<br/>file / USB camera / authorized RTSP"] --> P["VisionPipeline"]
    P --> D["YOLOX-Nano<br/>ONNX Runtime CPU"]
    P --> T["ByteTrack<br/>Kalman + 2-stage association"]
    T --> O["Observations<br/>tracks.jsonl"]
    T --> V["Annotated video<br/>+ HUD"]
    P --> M["Metrics / benchmark JSON"]
    W["models/yolox_nano.onnx<br/>(SHA-256 verified)"] --> D
```

Full component, sequence and future-phase diagrams: [`docs/architecture.md`](docs/architecture.md).
Coordinate conventions and timestamp semantics are defined there and in
`src/qorgau/contracts.py`.

## Requirements

* Python **3.11** (3.11.9 verified; newer versions are not tested).
* Windows 11 or Linux, x86-64, 4+ GB RAM.
* No GPU required. CPU-only is the supported path.
* ~10 MB for the package + 3.5 MB for the model weights; no network at runtime.

## Installation

Windows 11 (PowerShell):

```powershell
git clone https://github.com/Smrbruh/qorgau-ai.git
cd qorgau-ai
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Models
```

Linux:

```bash
git clone https://github.com/Smrbruh/qorgau-ai.git
cd qorgau-ai
bash scripts/setup.sh --models
```

Manual equivalent:

```bash
py -3.11 -m venv .venv            # or: python3.11 -m venv .venv
# Windows: .venv\Scripts\activate      Linux: source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_models.py --model yolox_nano
python -m qorgau doctor
```

Live preview needs a GUI OpenCV build (the default dependency is the headless wheel):

```bash
pip install --force-reinstall "opencv-python>=4.10,<5"
```

## Model acquisition and licenses

| Model | File | License | Notes |
| --- | --- | --- | --- |
| YOLOX-Nano (COCO-80, 416x416) | `models/yolox_nano.onnx` (3.49 MiB) | Apache-2.0 | Weights from Megvii's YOLOX release; ONNX export re-hosted on Hugging Face |

Weights are **not** committed. `models/manifest.json` records name, version, URL,
license, size, SHA-256, backend, input size and class mapping. The downloader
verifies the checksum before an atomic install; the runtime never downloads. See
[`models/README.md`](models/README.md) for provenance and the residual risk that the
ONNX file is a third-party export (re-export instructions included).

## CLI

```bash
python -m qorgau doctor                     # environment, providers, weight integrity
python -m qorgau models                     # manifest entries and local file status
python -m qorgau models --download yolox_nano --force
python -m qorgau run --source data/demo.mp4 --device cpu
python -m qorgau run --source data/demo.mp4 --output artifacts/demo.mp4 --headless
python -m qorgau run --source data/demo.mp4 --tracks-output artifacts/tracks.jsonl
python -m qorgau run --source 0 --device cpu                 # USB camera (unverified here)
python -m qorgau run --source rtsp://... --allow-network-stream   # authorized streams only
python -m qorgau benchmark --source data/demo.mp4 --frames 300 --warmup 30 \
    --output artifacts/benchmark.json
python benchmarks/benchmark_vision.py --help                 # same benchmark, script entry
```

Useful flags: `--config`, `--confidence`, `--nms`, `--input-size 416x416`,
`--sample-interval N`, `--num-threads N`, `--max-frames N`, `--metrics-output`,
`--preview`, `--log-level`. Defaults live in [`configs/default.yaml`](configs/default.yaml).

CLI paths are relative to your shell; paths inside the YAML are relative to the
repository root so runs are reproducible from any directory.

## Example: validated local run

The P1 validation used a CC BY 3.0 clip from Wikimedia Commons (640x480, 30 fps,
34.6 s). It is not committed; see [`data/README.md`](data/README.md) for the exact URL.

```bash
python -m qorgau run --source data/raw/gothenburg.ogv \
  --output artifacts/gothenburg_annotated.mp4 \
  --tracks-output artifacts/gothenburg_tracks.jsonl \
  --metrics-output artifacts/gothenburg_metrics.json
```

Observed: 1,038/1,038 frames processed, 2,574 track observations across 58 emitted
tracks, 22.1 processed FPS including MP4 encoding, mean end-to-end latency 43.8 ms,
peak RSS 108.5 MiB on an Intel N100 (4 cores). Annotated video and JSONL are written
from the real processed frames.

JSONL observation schema (one object per confirmed track per processed frame):

```json
{"frame_id":450,"source_id":"data/raw/gothenburg.ogv","video_time_s":15.0,
 "track_id":40,"bbox":[381.0,214.4,414.0,244.0],"class_id":2,"class_name":"car",
 "confidence":0.77,"first_seen_s":12.9,"last_seen_s":15.0,"state":"confirmed",
 "hits":38,"age":63}
```

## Measured performance

Hardware: Intel N100 (4 logical cores, no SMT), 16 GiB RAM, Windows 11, ONNX Runtime
1.20.1 CPU, YOLOX-Nano 416x416, 30 warm-up frames excluded, 300 measured frames,
640x480 source.

| Configuration | Processed FPS | E2E mean | E2E p95 | Peak RSS |
| --- | --- | --- | --- | --- |
| 4 threads, every frame (3 runs) | 20.0 - 25.0 (median 22.4) | 38.9 - 48.9 ms | 47.5 - 70.0 ms | ~100 MiB |
| 2 threads, every frame | 19.9 | 49.3 ms | 67.6 ms | ~100 MiB |
| 4 threads, every 2nd frame | 22.7 | 42.7 ms | 63.1 ms | ~101 MiB |

Stage means: decode 1.2 ms, preprocess 2.1 ms, **inference 31.9 ms**, postprocess
3.1 ms, tracking 1.2 ms, encode 3.2 ms. Inference dominates; frame sampling therefore
does not raise processed FPS but halves CPU work per video second.

These are measured numbers from `artifacts/benchmark_*.json`, not targets. On weaker
hardware expect lower throughput; report your own numbers rather than assuming these.
The objective of ≥10 processed FPS was met on the reference machine.

## Privacy and security principles

* Inference is local. No cloud AI, no telemetry, no automatic external transmission.
* Vehicles only: no face recognition, no plate OCR, no re-identification embeddings.
* RTSP/HTTP credentials are redacted from logs, errors and output records.
* Network streams are refused unless the operator passes `--allow-network-stream`.
* Model weights are SHA-256 verified; ONNX only (no arbitrary pickle deserialization).
* Footage, weights and credentials are git-ignored and never committed.
* P1 outputs observations, not violations; human review is mandatory in P2+.

Threat model and residual risks: [`docs/threat-model.md`](docs/threat-model.md).

## Testing

```bash
python -m pytest                     # full suite (includes real inference if weights exist)
python -m pytest -m "not real_model" # what CI runs
ruff check src tests scripts benchmarks && ruff format --check src tests scripts benchmarks
```

250 tests pass locally (weights present); CI runs the non-real-model selection plus
the control-center smoke test without weights. A green CI
run is **not** evidence of working inference — real-model tests are marked and
deselected when weights are absent. No accuracy metric (Precision/Recall/MOTA/HOTA/
IDF1) is reported because no ground-truth-annotated footage was available.

## Known limitations

* Night/glare scenes: 1.58 detections/frame at night vs 7.78 in daylight; CLAHE
  raises that by 43 % but night support is **not** solved (quality-flagged).
* Queue/context thresholds and every event threshold are demonstration values until
  the customer defines the legal policy (requirement D-06). Real-world event accuracy
  is unknown and **blocked** on authorized annotated footage.
* Small/distant vehicles are missed at 416x416 on wide shots.
* USB camera and RTSP paths are implemented but untested on real hardware.
* Live preview is untested here (headless OpenCV).
* Input resolution is fixed by the exported ONNX graph.
* No violation/event logic yet; no accuracy evaluation against annotations.

See [`reports/p1-report.md`](reports/p1-report.md) for the full engineering report.

## Documentation

| Document | Content |
| --- | --- |
| [`docs/requirements.md`](docs/requirements.md) | Functional/non-functional requirements, contracts, assumptions, unknowns |
| [`docs/architecture.md`](docs/architecture.md) | Diagrams, interfaces, coordinates, timestamps, error handling |
| [`docs/research.md`](docs/research.md) | Component comparison, licensing evidence, sources |
| [`docs/model-selection.md`](docs/model-selection.md) | Why YOLOX-Nano + ByteTrack, alternatives, re-export |
| [`docs/threat-model.md`](docs/threat-model.md) | STRIDE analysis and residual risks |
| [`docs/roadmap.md`](docs/roadmap.md) | P2-P4 plan |
| [`docs/p2-handoff.md`](docs/p2-handoff.md) | How to build the P2 engine on P1 outputs |
| [`docs/testing.md`](docs/testing.md) | Test layers and honesty rules |
| [`docs/decisions/`](docs/decisions/) | ADRs 0001-0005 |
| [`reports/`](reports/) | Environment audit, P0 and P1 reports |
| [`PROJECT_STATE.md`](PROJECT_STATE.md) | Current state, verified commands, next steps |
| [`AGENTS.md`](AGENTS.md) | Rules for future coding agents |

## Roadmap

P0 research/foundation (done) → P1 vision core (done) → **P2** spatio-temporal
violation engine with zones, calibration, stationarity, hysteresis, review (not
started) → P3 local storage and operator dashboard → P4 pilot hardening. Details:
[`docs/roadmap.md`](docs/roadmap.md).

## License

**Pending owner approval.** The upstream repository had no license file and this
project does not invent one. Recommendation: **Apache-2.0**, matching the model and
removing friction for a government pilot.

Third-party components and their licenses are listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The validation clip is CC BY 3.0
and is not redistributed here; the test fixture is CC0 1.0.

## Acknowledgements

* YOLOX — Megvii Inc. (Apache-2.0)
* ByteTrack — Zhang et al., ECCV 2022 (MIT); algorithm re-implemented, not vendored
* ONNX Runtime — Microsoft (MIT)
* OpenCV — Apache-2.0
* Test photograph — Wikimedia user Eminence190 (CC0)
* Validation clip — Wikimedia user Tsca (CC BY 3.0)
