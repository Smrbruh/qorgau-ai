# Local control center

Status: **implemented**. Local-only FastAPI + SQLite backend, React/Vite control
center, background processing worker, human review, audit log and evidence access.

## 1. Start

From the repository root on Windows, launch the unsigned script with a
process-only execution policy. This also works when `Activate.ps1` is blocked.

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_control_center.ps1
```

To start without running a PowerShell script, provision the Python 3.11
environment and model while connected. The last command starts the provisioned
workspace without network access. Avoid moving the prepared virtual environment
to a different location. The release already contains the built frontend.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[api]'
.\.venv\Scripts\python.exe scripts\download_models.py --model yolox_nano
.\.venv\Scripts\python.exe -m qorgau serve --host 127.0.0.1 --port 8080
```

On Linux or macOS, use the existing shell wrapper.

```bash
./scripts/start_control_center.sh
```

For the optional Performance model or Legacy rollback, follow the
[profile runbook](demo-runbook.md#optional-performance-profile).

Open `http://127.0.0.1:8080`. The first start creates `admin`; set
`QORGAU_ADMIN_PASSWORD` before starting or read the generated password printed once.
There is no default password in the repository. Change it after first login.

Rebuild the UI only when changing frontend source:

```bash
cd frontend
npm ci
npm run build     # outputs frontend/dist, served by FastAPI
```

`npm run dev` proxies `/api` to `127.0.0.1:8080` for development.

## 2. Architecture

```
React SPA (static bundle) ──HTTP──> FastAPI routes
                                      │  SQLite (WAL): users, tokens, sources,
                                      │  zones, sessions, events, evidence, audit
                                      └─ ProcessingManager (one daemon thread)
                                           ├─ pipeline mode: P1 detector+tracker → P2 engine
                                           └─ synthetic mode: scenario → P2 engine
```

* One processing session at a time; extra starts return `409`.
* Frames for the MJPEG preview are JPEG-encoded in memory and never written to disk.
* Evidence defaults to metadata JSON with a SHA-256 for each revision.
* Synthetic replay uses a fixed schematic and carries its mode in the API and
  event review UI.

## 3. API

| Method | Path | Role |
| --- | --- | --- |
| GET | `/api/v1/health` | public |
| POST | `/api/v1/auth/login`, `/logout` | public / auth |
| GET | `/api/v1/auth/me` | any |
| POST | `/api/v1/auth/password` | any (current password required) |
| GET/POST/DELETE | `/api/v1/sources[/{id}]` | read / operator / admin |
| GET | `/api/v1/sources/{id}/frame` | any |
| GET/PUT | `/api/v1/zones[/{source}]` | read / operator |
| POST | `/api/v1/processing/start`, `/stop` | operator |
| GET | `/api/v1/processing/status`, `/sessions` | any |
| GET | `/api/v1/preview.mjpg` | any (cookie) |
| GET | `/api/v1/events`, `/events/{id}` | any |
| POST | `/api/v1/events/{id}/review` | operator |
| GET | `/api/v1/evidence/{event}/{file}` | any (path-validated) |
| GET | `/api/v1/metrics/summary`, `/system` | any |
| GET | `/api/v1/audit` | admin |

## 4. Security model

* **Local accounts**: PBKDF2-HMAC-SHA256 (600,000 iterations for new hashes, per-user salt); no
  external identity provider, no password reset, no email.
* **Sessions**: random 256-bit tokens, stored hashed, `HttpOnly` + `SameSite=Strict`
  cookie (12 h). Bearer tokens are accepted for scripts.
* **CSRF**: cookie-authenticated mutations require `X-Qorgau-CSRF: 1`.
* **RBAC**: `admin` > `operator` > `viewer`, enforced per route.
* **Audit**: login, source/zone changes, processing start/stop, reviews.
* **Evidence**: only files recorded in the DB, resolved under the artifacts root;
  extension allow-list; traversal attempts return 404.
* **Input validation**: Pydantic bounds; zone geometry validated with the engine's
  `PolygonZone` (≥3 points, simple polygon, inside frame). Source paths require a
  decodable file. The API rejects stream URLs and Windows UNC paths.
* **Network**: loopback bind by default; `--allow-remote` is explicit. No CDN, no
  analytics, no outbound calls.
* **Resources**: single job, bounded event list (≤200/page), bounded audit/page,
  bounded JSONL sizes via the pipeline's existing limits.

The default browser transport is loopback HTTP. Remote operation needs a
separately validated TLS deployment. Multi-factor authentication is outside the
current deployment model. Audit links are transactional and tamper-evident.
Signed Ed25519 checkpoints are optional and depend on independent custody.
[Deployment and integrity guidance](../SECURITY.md)

## 5. Operations

* Database: `artifacts/control_center/control_center.sqlite3` (WAL).
* Runs: `artifacts/control_center/runs/<session>/` with `tracks.jsonl`, timeline,
  metrics and evidence metadata.
* Backup: stop the server and copy the SQLite file plus the runs directory.
* Evidence retention applies at startup, hourly, and on writes that exceed quota.
  Default limits are 30 days, 64 MiB and 10,000 evidence files. The newest eligible
  evidence is kept and each eviction records its reason in the audit log. Events,
  reviews and processing history remain available after evidence expires.
* Tracks, timelines, metrics, original clips and backups require separate storage
  management. The retention limits are local demo defaults pending pilot policy.
* Health: `/api/v1/health` (public), `/api/v1/metrics/system` (auth).
* Logs: standard `logging`; no frames, tokens or passwords are logged.

## 6. Verification performed

* `scripts/smoke_control_center.py` — in-process end-to-end flow.
* `scripts/verify_live_http.py` — real HTTP server: static UI, cookie login, CSRF,
  zone save, synthetic run (300 frames → 1 event), evidence download, review,
  audit, traversal attempt.
* `tests/integration/test_api.py` — auth, rate limit, RBAC, CSRF, validation,
  dedup, review, worker persistence.
* Frontend: `npm run build` (TypeScript strict) and
  `scripts/validate_p5_browser.py` against headless Microsoft Edge over loopback.

### Reproduce the P5 demos and benchmark

Install the browser test extra into the existing virtual environment. The
demo uses the first 240 frames of Supercircuits' recording. Wikimedia Commons
marks it as public-domain automated footage. The polygon is configured solely
to exercise the review workflow. [Clip and attribution](https://commons.wikimedia.org/wiki/File:BLK-HDPTZ12_Security_Camera_Parking_Lot_Surveillance_Video.webm)

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[dev,api,browser]'
New-Item -ItemType Directory -Force artifacts/p5 | Out-Null
curl.exe -fL 'https://upload.wikimedia.org/wikipedia/commons/1/14/BLK-HDPTZ12_Security_Camera_Parking_Lot_Surveillance_Video.webm' -o artifacts/p5/parking.webm
Get-FileHash artifacts/p5/parking.webm -Algorithm SHA256
.\.venv\Scripts\python.exe scripts\validate_p5_browser.py --video artifacts/p5/parking.webm --output artifacts/p5/demo
```

The recording SHA-256 is
`ff14641c693dbd1e78b1d22042876b5d3a4068c3301be8d07e504dd592debfaa`.
Start the browser demo with a fresh output directory.
Use `--mode pipeline` or `--mode synthetic` to run one workflow. Synthetic mode
uses the imported clip for source and zone setup, then renders the fixed
scenario from generated observations. Its replay requires no model.

The script uses headless Edge and an isolated loopback server on port 8079.
It generates a temporary operator password, reviews one potential event per mode,
checks evidence digests before and after a process restart, and writes
`result.json` in the output directory. Inference stays on the device.

For an offline demo, download the fixture and model, and provision the browser
extra before disconnecting. Use the same checkout and virtual environment.
After disconnecting, run only the browser validator command using the staged
file. The synthetic mode uses the clip as an import fixture and generates its
own observations. Label that replay clearly during the demonstration.

## 7. Limits

P4 is a control center, not an enforcement system: no fines, no legal verdicts, no
plate/face recognition, no cross-camera identity, no cloud AI. Review decisions are
recorded with the reviewer identity and reason, and remain human decisions.
