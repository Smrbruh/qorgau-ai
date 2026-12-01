# QORGAU AI system architecture

The V2.4 competition candidate combines a local vision pipeline, AST-VDE B4, a
SQLite Control Center, evidence storage and security tooling. The local
demonstration passed. Municipal accuracy and pilot deployment remain blocked.
Earlier standalone pipeline contracts also apply to CLI runs.

[Documentation index](README.md) · [Application gallery](showcase.md)

![Browser, FastAPI, local vision and SQLite architecture](assets/diagrams/architecture.svg)

## 1. Principles

* **Modular monolith.** One installable Python package, one process, clear internal
  contracts. No microservices, no message broker, no Kubernetes.
* **Local by construction.** The inference path touches the filesystem and the CPU
  only. No cloud API, no telemetry, no runtime model download.
* **CPU-first.** ONNX Runtime CPU execution provider; GPU is an optional future
  acceleration, never a requirement.
* **Correctness over features.** P1 produces *observations*. It never asserts that a
  traffic violation happened.
* **Bounded resources.** One frame in flight for files, a bounded drop-oldest queue
  for live sources, streaming writers, no unbounded buffers.

## 2. System context

```mermaid
flowchart LR
    Operator["Operator<br/>(local PC)"] -->|"CLI: doctor / models / run / benchmark"| System
    Camera["Authorized camera<br/>(file, USB, RTSP)"] -->|"video frames"| System
    System["QORGAU AI<br/>local process"] -->|"annotated MP4"| Artifacts["Local artifacts"]
    System -->|"tracks.jsonl"| Artifacts
    System -->|"metrics / benchmark JSON"| Artifacts
    Artifacts -->|"human review"| Operator
    Weights["Verified model file<br/>(models/yolox_nano.onnx)"] --> System
    System -.->|"no traffic"| Internet["Internet / cloud AI"]
```

The dashed link marks the absence of a runtime internet dependency. The diagram
covers standalone CLI processing. The browser workspace and loopback API are
documented under [Local control center and trust boundaries](#15-local-control-center-and-trust-boundaries).

## 3. Component architecture

```mermaid
flowchart TB
    subgraph CLI["cli.py (argparse)"]
        Doctor["doctor"]
        Models["models"]
        Run["run"]
        Bench["benchmark"]
    end

    subgraph Config["config.py"]
        Loader["load_config + validation"]
        Cfg["AppConfig<br/>Model / Tracker / Pipeline / Logging"]
    end

    subgraph Vision["vision/"]
        Sources["sources.py<br/>File / Camera / Network"]
        Detector["detector.py<br/>YOLOX + ONNX Runtime"]
        Tracker["tracker.py<br/>ByteTrack"]
        Pipeline["pipeline.py<br/>orchestration + writers"]
        Viz["visualization.py<br/>boxes + HUD"]
        Metrics["metrics.py<br/>latency / RSS / CPU"]
        Assignment["assignment.py<br/>optimal assignment"]
    end

    subgraph Support["support"]
        Contracts["contracts.py<br/>typed data + protocols"]
        Registry["models.py<br/>manifest + SHA-256"]
        Security["security.py<br/>redaction"]
        Benchmark["benchmark.py<br/>report assembly"]
    end

    Run --> Loader
    Bench --> Benchmark
    Loader --> Cfg
    Cfg --> Pipeline
    Run --> Pipeline
    Benchmark --> Pipeline
    Pipeline --> Sources
    Pipeline --> Detector
    Pipeline --> Tracker
    Pipeline --> Viz
    Pipeline --> Metrics
    Detector --> Registry
    Detector --> Assignment
    Tracker --> Assignment
    Pipeline --> Contracts
    Detector --> Contracts
    Tracker --> Contracts
    Sources --> Contracts
    Sources --> Security
```

## 4. Computer-vision pipeline (runtime data flow)

```mermaid
sequenceDiagram
    participant S as VideoSource
    participant P as VisionPipeline
    participant D as YOLOXOnnxDetector
    participant T as ByteTracker
    participant V as Visualization
    participant W as Writers/Metrics

    Note over P: model warm-up (excluded from metrics)
    loop until EOF / max_frames / interrupt
        P->>S: read()
        S-->>P: FramePacket(image, frame_id, timestamp_s, origin)
        P->>D: detect(FramePacket)
        D->>D: letterbox -> RGB -> CHW float32
        D->>D: ONNX Runtime CPU inference
        D->>D: decode (strides, exp) -> filter -> per-class NMS -> restore
        D-->>P: list[Detection] (original-frame boxes)
        P->>T: update(detections, frame)
        T->>T: predict -> two-stage IoU association -> lifecycle
        T-->>P: list[Track] (confirmed, observed this frame)
        P->>V: annotate_frame(frame.image, tracks, hud)
        P->>W: write annotated frame / JSONL rows
        P->>P: record stage latencies, sample RSS
        P->>S: skip(sample_interval - 1)
    end
    P->>W: finalise metrics, close writers, close source
```

## 5. Contracts

All in `src/qorgau/contracts.py`. Coordinates are absolute pixels in the original
frame; timestamps are video-timeline seconds (see §6 and §7).

### 5.1 `VideoSource` (Protocol)

| Member | Contract |
| --- | --- |
| `open() -> VideoSource` | Opens capture; raises `SourceNotFoundError` / `VideoSourceError` |
| `read() -> FramePacket \| None` | Next frame; `None` = clean end of stream |
| `skip(count) -> int` | Advance without decoding where possible |
| `close() -> None` | Releases the capture; idempotent |
| `metadata -> SourceMetadata` | Resolution, fps, frame count, duration, live flag, timestamp origin |
| `is_open -> bool` | Capture state |
| context manager | `with source: ...` closes on exit |

Implementations: `FileVideoSource`, `CameraSource`, `NetworkVideoSource` (authorized
streams, bounded reconnects), `_LiveGrabber` (bounded drop-oldest reader thread).

### 5.2 `FramePacket`

| Field | Meaning |
| --- | --- |
| `frame_id` | Monotonic id assigned by the source within this run |
| `source_id` | Redacted, stable source label |
| `timestamp_s` | Video-timeline seconds (see §7) |
| `monotonic_s` | `time.perf_counter()` at acquisition; latency only |
| `image` | BGR `uint8` HxWx3 array |
| `frame_index` | Index within the source (differs from `frame_id` after skipping) |
| `timestamp_origin` | `container` / `frame_index_fallback` / `live_elapsed` |
| `decode_latency_ms` | Time spent decoding this frame |

### 5.3 `Detection`

`frame_id`, `source_id`, `timestamp_s`, `bbox: BoundingBox`, `class_id`,
`class_name`, `confidence` (0..1).

### 5.4 `Track`

`track_id`, `source_id`, `frame_id`, `timestamp_s`, `bbox`, `class_id`,
`class_name`, `confidence`, `first_seen_s`, `last_seen_s`, `state` (`tentative` /
`confirmed` / `lost` / `removed`), `hits`, `age`.

**Track ids are session-scoped.** They are not persistent vehicle identities, are
not shared across sources, and are reused after `reset()` or a new session. P2 must
not treat them as a vehicle registry.

### 5.5 `Detector` (Protocol)

`name`, `input_size`, `detect(FramePacket) -> list[Detection]`. The concrete
`YOLOXOnnxDetector` additionally exposes `warmup()`, `last_timings`
(`preprocess_ms`, `inference_ms`, `postprocess_ms`), `diagnostics` (graph facts) and
`inference_count`.

### 5.6 `Tracker` (Protocol)

`update(Sequence[Detection], FramePacket) -> list[Track]`, `reset()`. The concrete
`ByteTracker` exposes `confirmed_count`, `lost_count`, `tentative_count`,
`total_created`, `frame_id`.

### 5.7 `VisionPipeline`

`VisionPipeline(config, source, detector, tracker=None)`,
`from_config(config, source_spec, allow_network=False)`, `run(max_frames=None,
warmup_frames=0) -> RunResult`, `close()`.

### 5.8 `PipelineMetrics`

Counters (`frames_read/processed/skipped/dropped/failed`), `input_fps`,
`processed_fps`, `measured_seconds`, `active_tracks`, `total_tracks_created`,
`ram_rss_mb`, `cpu_percent`, and `latencies: dict[str, LatencyStats]` with
`count/mean/median/p95/p99/min/max`. P99 is `None` below 100 samples.

### 5.9 Detector profiles

The Legacy profile uses the existing raw COCO head. The V2.4 learned profiles
use static BGR float32 NCHW input, top-left pad 114 and decoded four-class
output. They share the runtime class IDs and tracker and engine contracts.
Switch profiles by restarting the process. Legacy and original B4 are the
defaults. [Export contracts and provisioning](../models/README.md) · [Profile benchmark](competition-validation.md#controlled-edge-benchmark)

## 6. Coordinate conventions

* Origin at the top-left of the frame; `x` right, `y` down.
* Boxes are continuous pixel intervals `[x1, x2] x [y1, y2]` with `x1 <= x2`,
  `y1 <= y2`, clipped to `[0, width] x [0, height]` (half-open).
* Internally the detector works in a letterboxed 416x416 canvas (content at the
  top-left, 114 padding, scale preserved); boxes are mapped back through the exact
  per-axis scale and padding before leaving the detector. No letterbox or stride
  coordinates ever reach the pipeline, JSONL or visualization.
* Aspect ratio is never distorted: `scale_x` and `scale_y` differ by at most
  rounding (<1 px).

## 7. Timestamp semantics

| `timestamp_origin` | Source | Used when |
| --- | --- | --- |
| `container` | `CAP_PROP_POS_MSEC` | Value is >0 and strictly increasing |
| `frame_index_fallback` | `frame_index / fps` | Container timestamp missing, zero or non-monotonic (documented fallback; drifts on VFR) |
| `live_elapsed` | `perf_counter()` since first live frame | Live source without usable container timestamps |

Consequences:

* `first_seen_s` / `last_seen_s` are always video-timeline values, so P2 can reason
  about elapsed time without assuming a fixed frame rate.
* Frame counters are never used as a substitute for time in event logic.
* With `sample_interval = N`, consecutive processed frames are `N/fps` apart; the
  tracker's lost window is counted in processed frames and must be read together
  with the sampling interval.

## 8. Configuration management

```mermaid
flowchart LR
    Default["configs/default.yaml"] --> Merge
    Cli["CLI flags<br/>--device --confidence --input-size<br/>--sample-interval --output ..."] --> Override
    Merge["load_config(path, overrides)"] --> Validate["type + range validation<br/>unknown keys rejected"]
    Override --> Merge
    Validate --> AppConfig["AppConfig (frozen dataclasses)"]
    AppConfig --> Pipeline
```

* YAML paths are resolved against the repository root; CLI paths against the CWD.
* Unknown sections/keys, wrong types, out-of-range values and invalid input sizes
  raise `ConfigError` naming the exact field (e.g.
  `invalid configuration at 'tracker.max_lost_frames': must be >= 1, got 0`).
* No absolute machine-specific paths and no secrets in the default config.

## 9. Error handling and recovery

| Failure | Behaviour |
| --- | --- |
| Missing/empty/corrupt video file | `SourceNotFoundError` / `VideoSourceError` with the path and a hint; exit 1 |
| Missing weights | `ModelNotAvailableError` telling the operator to run `scripts/download_models.py`; no implicit download |
| Wrong weights (checksum) | `ModelIntegrityError` with expected vs observed SHA-256 |
| Graph mismatch (input size, anchors) | `DetectorError` describing the mismatch |
| Live stream disconnect | Up to `reconnect_attempts` reconnects with backoff, then `VideoSourceError` |
| Live consumer slower than camera | Oldest frames dropped in the bounded queue; counted in `frames_dropped` |
| Ctrl+C | Writers flushed, source released, partial `RunResult` returned with `stop_reason="interrupted"` |
| Bad output path | `PipelineError` explaining the writable-directory/OpenCV build requirement |
| Invalid config | `ConfigError` before any model or video work starts |

A per-frame inference failure is not swallowed: the exception propagates after the
pipeline has closed its resources, so a silent partial run cannot be mistaken for a
successful one.

## 10. Local deployment model

* The standalone CLI runs a file pipeline directly. The control center hosts a
  loopback FastAPI listener, a local SQLite WAL database and one worker thread
  for a processing session. The browser uses the committed offline frontend.
* Windows x64 and Intel N100 were used for release validation. The published
  performance measurements describe those workloads and are not pilot capacity.
  See [P5.5 validation](../reports/p5_5-validation.md).
* The managed evidence store uses age, size and file-count retention. The host
  manages quotas and backups for original clips, timelines, tracks and metrics.
* Model files are provisioned by a one-time verified download (or copied by USB).
* Optional GPU acceleration would be a new execution-provider configuration, not a
  new architecture.

## 11. Event and review flow

![Six processing stages from local video through operator review](assets/diagrams/pipeline.svg)

```mermaid
flowchart LR
    P1["P1 observations<br/>tracks.jsonl / Track objects"] --> GE["Geometry + calibration"]
    GE --> Z["Zone membership<br/>(yellow-line polygon)"]
    Z --> SP["Spatio-temporal state<br/>stationary / hysteresis"]
    SP --> EV["Potential event<br/>(no legal verdict)"]
    EV --> RV["Human review queue"]
    RV --> ST["Local storage + evidence<br/>(P3)"]
    ST --> UI["Operator dashboard<br/>(P3)"]
```

The vision output carries per-source IDs, video timestamps, class, confidence
and first/last-seen times. AST-VDE evaluates zone geometry, ground contact,
calibration suitability, motion, stationary duration and hysteresis. B4 is
the production default. The experimental context engine is opt-in for local
pipeline experiments. The reviewer alone supplies a review decision.

## 12. Module map

| Path | Responsibility |
| --- | --- |
| `src/qorgau/cli.py` | Argument parsing, commands, human-readable summaries |
| `src/qorgau/config.py` | Frozen config dataclasses, YAML loading, validation |
| `src/qorgau/contracts.py` | Typed records, protocols, coordinate helpers |
| `src/qorgau/models.py` | Manifest parsing, SHA-256 verification, atomic download |
| `src/qorgau/security.py` | Credential redaction and source description |
| `src/qorgau/benchmark.py` | Benchmark harness and JSON report |
| `src/qorgau/vision/sources.py` | File/camera/network ingestion, timestamps, buffering |
| `src/qorgau/vision/detector.py` | YOLOX preprocessing, decode, NMS, restoration |
| `src/qorgau/vision/tracker.py` | Kalman filter, ByteTrack association, lifecycle |
| `src/qorgau/vision/assignment.py` | Exact linear assignment (Hungarian) |
| `src/qorgau/vision/pipeline.py` | Orchestration, writers, metrics, shutdown |
| `src/qorgau/vision/visualization.py` | Boxes, labels, HUD |
| `src/qorgau/vision/metrics.py` | Latency distributions, RSS/CPU sampling, hardware info |
| `scripts/` | Setup, model acquisition, environment doctor |
| `benchmarks/` | Benchmark entry point |

## 13. Deliberate non-goals in P1

No violation classification, no zone/polygon logic, no OCR, no face recognition, no
web dashboard, no database, no multi-camera identity, no distributed processing, no
training code.


## 14. P2 — AST-VDE intelligence layer (implemented)

```mermaid
flowchart LR
    P1["P1 Track observations<br/>(frame-level FrameObservations)"] --> G["Ground contact + zones<br/>geometry.py"]
    G --> C["Optional homography<br/>calibration.py"]
    C --> M["Robust motion window<br/>motion.py"]
    M --> S["Stationarity hysteresis<br/>stationarity.py"]
    S --> Q["Queue / context<br/>queue.py, context.py"]
    Q --> O["Gap handling<br/>occlusion.py"]
    O --> QA["Quality + gates<br/>quality.py, scoring.py"]
    QA --> F["Explicit FSM<br/>state.py"]
    F --> E["Potential events<br/>events.py, engine.py"]
    E --> W["Event JSONL / evidence<br/>serialization.py, evidence.py"]
```

Key properties:

* state keyed by `(source_id, session_id, track_id, zone_id)`; session change closes
  previous candidates as `INTERRUPTED/session_changed`;
* zone membership uses a ground-contact point and a spatial Schmitt trigger;
* calibration is optional; uncalibrated mode never reports metres;
* event decisions are made by mandatory gates; the score is explanatory only;
* one event id per uninterrupted episode; queue-retracted events are `INCONCLUSIVE`;
* replay uses `<tracks>.timeline.jsonl` to distinguish observed-empty frames from
  unprocessed ones.

Interfaces: `FrameObservations`, `EventUpdate`, `ViolationEngine`, `PolygonZone`,
`Calibration`, `IntelligencePolicy`, `PotentialViolationEvent` — all documented in
`docs/ast-vde.md`, `docs/mathematical-model.md` and `docs/event-schema.md`.


## 15. Local control center and trust boundaries

```mermaid
flowchart LR
    UI["React SPA (static)"] -->|HTTP, cookie, CSRF| API["FastAPI routes"]
    API --> DB[("SQLite WAL")]
    API --> W["ProcessingManager (one job)"]
    W -->|real| P["P1 detector + tracker"]
    P --> E["P2 AST-VDE engine"]
    W -->|synthetic| E
    E -->|event_sink| DB
    W -->|latest JPEG| API
    API -->|MJPEG| UI
```

* Authentication uses salted PBKDF2-SHA256, hashed session tokens, HttpOnly
  cookies, Host and origin checks, CSRF checks and per-route roles.
* Worker: single daemon thread; `VisionPipeline` `frame_sink`/`event_sink`/
  `request_stop`; synthetic mode is clearly labelled and never presented as footage.
* Persistence uses event IDs and revisions while preserving human review
  decisions. Review and audit writes share one transaction. Evidence downloads
  are root-scoped and verify the recorded length and SHA-256. The audit chain
  supports optional externally kept Ed25519 checkpoints.
* The model manifest pins the official YOLOX-Nano export. An independent
  configuration baseline can be enforced at startup and before processing.
* FastAPI serves the prebuilt Vite bundle on loopback. The workspace has no
  CDN dependency or cloud AI integration. See [security and recovery](../SECURITY.md)
  and the [system threat model](threat-model.md) for remaining trust boundaries.
