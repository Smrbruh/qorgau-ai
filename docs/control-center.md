# Local control center (P3 backend + P4 frontend)

Status: **implemented**. Local-only FastAPI + SQLite backend, React/Vite control
center, background processing worker, human review, audit log and evidence access.

## 1. Start

```bash
# Windows
./scripts/start_control_center.ps1
# Linux / macOS
./scripts/start_control_center.sh
# or directly
python -m qorgau serve --port 8080
```

Open `http://127.0.0.1:8080`. The first start creates `admin`; set
`QORGAU_ADMIN_PASSWORD` before starting or read the generated password printed once.
There is no default password in the repository. Change it after first login.

Rebuild the UI only when changing frontend source:

```bash
cd frontend
npm install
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
* Evidence defaults to metadata JSON with SHA-256; no video frames are stored.
* The synthetic mode renders a schematic and is labelled in the API and UI. It is
  not camera footage.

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

* **Local accounts**: PBKDF2-HMAC-SHA256 (260k iterations, per-user salt); no
  external identity provider, no password reset, no email.
* **Sessions**: random 256-bit tokens, stored hashed, `HttpOnly` + `SameSite=Strict`
  cookie (12 h). Bearer tokens are accepted for scripts.
* **CSRF**: cookie-authenticated mutations require `X-Qorgau-CSRF: 1`.
* **RBAC**: `admin` > `operator` > `viewer`, enforced per route.
* **Audit**: login, source/zone changes, processing start/stop, reviews.
* **Evidence**: only files recorded in the DB, resolved under the artifacts root;
  extension allow-list; traversal attempts return 404.
* **Input validation**: Pydantic bounds; zone geometry validated with the engine's
  `PolygonZone` (≥3 points, simple polygon, inside frame); source paths must exist;
  RTSP/HTTP stream URLs are rejected.
* **Network**: loopback bind by default; `--allow-remote` is explicit. No CDN, no
  analytics, no outbound calls.
* **Resources**: single job, bounded event list (≤200/page), bounded audit/page,
  bounded JSONL sizes via the pipeline's existing limits.

Residual risks: there is no TLS (loopback only; put a reverse proxy in front for a
LAN deployment), no multi-factor authentication, no per-IP throttling beyond login,
and the audit log is append-only by convention, not signed.

## 5. Operations

* Database: `artifacts/control_center/control_center.sqlite3` (WAL).
* Runs: `artifacts/control_center/runs/<session>/` with `tracks.jsonl`, timeline,
  metrics and evidence metadata.
* Backup: stop the server and copy the SQLite file plus the runs directory.
* Retention: delete old run directories and evidence rows together; P5 should add an
  automated retention job.
* Health: `/api/v1/health` (public), `/api/v1/metrics/system` (auth).
* Logs: standard `logging`; no frames, tokens or passwords are logged.

## 6. Verification performed

* `scripts/smoke_control_center.py` — in-process end-to-end flow.
* `scripts/verify_live_http.py` — real HTTP server: static UI, cookie login, CSRF,
  zone save, synthetic run (300 frames → 1 event), evidence download, review,
  audit, traversal attempt.
* `tests/integration/test_api.py` — auth, rate limit, RBAC, CSRF, validation,
  dedup, review, worker persistence.
* Frontend: `npm run build` (TypeScript strict) and HTTP checks of the served bundle.
  No browser automation was available in the environment; UI behaviour was verified
  through the built bundle and the API contract, not via a headless browser.

## 7. Limits

P4 is a control center, not an enforcement system: no fines, no legal verdicts, no
plate/face recognition, no cross-camera identity, no cloud AI. Review decisions are
recorded with the reviewer identity and reason, and remain human decisions.
