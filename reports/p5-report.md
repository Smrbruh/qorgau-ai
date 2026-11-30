# P5 final validation

**Status.** Local validation passed on Windows 11 and Intel N100. Headless Edge
verified operator login, local video import, polygon editing, live monitoring,
evidence and human review. YOLOX-Nano CPU → ByteTrack → AST-VDE processed 240 real
1080p frames, wrote 728 track observations and persisted one potential event.
The separately labelled 240-frame synthetic replay produced one potential event.
Both reviews and their evidence hashes survived a server process restart.

**Fixes.** Corrected source-resolution zone export, editor loading and coordinate
handling, session attribution, concurrent starts, review persistence across engine
revisions, and MJPEG lifecycle. Restored missing TypeScript modules. Import rejects
UNC and undecodable files. Evidence revisions are immutable and pruned with audit
records after 30 days or above 64 MiB / 10,000 files.

**Performance.** During Edge live preview, frames 20–239 averaged **11.33 FPS**.
Server working set was **88.2 MiB idle / 189.4 MiB peak sampled**.
Loopback status API latency was **15.0 ms p50 / 16.0 ms p95** (113 requests).

**Checks.** Edge, Windows launcher with process-scoped bypass, direct Python
startup, frontend build, Ruff and environment doctor passed. Full regression:
252 passed, including real-model tests, with one dependency deprecation warning.

**Blocked.** Field accuracy requires authorized annotated footage. Measured
geometry, approved policy and sustained pilot-load testing remain pending.

**Git.** `feat/p5-validation` from `8b8044e`. Run `git rev-parse --short HEAD` for the commit.

```powershell
python scripts/validate_p5_browser.py --video artifacts/p5/parking.webm --output artifacts/p5/demo
```

Append `--mode pipeline` or `--mode synthetic`. [Setup, input and Windows commands](../docs/control-center.md)
