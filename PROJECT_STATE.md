# PROJECT_STATE

_Last updated: 2026-11-30 (P3 control center backend + P4 frontend delivery)_

## Objective

Local, CPU-first detection of potential yellow-line stopping/parking events for
**human review** in a municipal control center. No cloud AI, no automatic fines, no
legal verdicts, no face/plate recognition, no cross-camera identity.

## Current phase

* **P0–P2: COMPLETE** (merged in `main` via PR #1; P2 delivered on
  `feat/p1-hardening-p2-intelligence`)
* **P3 backend: COMPLETE** — branch `feat/p3-p4-control-center`
* **P4 frontend: COMPLETE** — same branch
* **P5 field hardening: NOT STARTED** (`docs/p5-handoff.md`)

## Verified commands

```bash
python -m qorgau serve --port 8080          # control center + API + UI
python scripts/smoke_control_center.py      # in-process end-to-end flow
python scripts/verify_live_http.py          # real HTTP server end-to-end
python -m pytest -q                         # 250 passed, 0 failed, 0 skipped
ruff check src tests scripts benchmarks     # clean
cd frontend && npm run build                # TypeScript strict + Vite bundle
```

## P3 — backend

`src/qorgau/api/`:

| Module | Responsibility |
| --- | --- |
| `db.py` | SQLite (WAL) schema: users, tokens, sources, zones, sessions, events, evidence, audit |
| `auth.py` | PBKDF2 passwords, hashed session tokens, RBAC (admin/operator/viewer), CSRF guard, admin bootstrap |
| `schemas.py` | Pydantic input validation (paths, polygons, review actions, bounds) |
| `worker.py` | Single background processing job: real pipeline or synthetic replay, preview, persistence, stop |
| `app.py` | FastAPI routes, MJPEG preview, evidence serving, metrics, audit, static SPA |

Integration: `VisionPipeline` gained `frame_sink`, `event_sink` and `request_stop()`.
Real mode runs YOLOX-Nano + ByteTrack + AST-VDE over a local file. Synthetic mode
replays a fixed scenario through the real engine and is labelled synthetic.

Security: loopback bind by default, HttpOnly+SameSite=Strict cookies, CSRF header on
mutations, per-route roles, login rate limit, path-validated evidence, audited
mutations, no default credentials in the repo.

## P4 — frontend

`frontend/` React 18 + TypeScript + Vite, built bundle committed to
`frontend/dist` so the API serves it offline. Dark municipal theme, restrained yellow
accent, KK/RU/EN switch. Pages: Overview, Live monitoring (REAL/SYNTHETIC modes),
Sources, interactive SVG zone editor, Events & human review, Analytics & health,
Audit (admin), login.

## Actual measured results

| Measurement | Result |
| --- | --- |
| Full test suite | 250 passed, 0 failed, 0 skipped (41 s) |
| P3/P4 tests | 16 (auth, CSRF, RBAC, validation, dedup, worker persistence) |
| Frontend build | 38 modules, JS 186.7 kB (59.1 kB gzip), CSS 11.0 kB |
| Live HTTP flow | login → source → zones → 300-frame synthetic run → 1 event → evidence → review → audit |
| Real pipeline via API | 12-frame run completed, MJPEG preview streamed |
| P1/P2 benchmarks | unchanged from P1.1/P2 reports (no detector/tracker/engine change) |

## Known limitations

1. No browser automation available: UI verified via the built bundle + HTTP contract,
   not a headless browser.
2. No TLS / MFA; intended for loopback or a reverse proxy on a trusted LAN.
3. One processing job at a time; 50+ simultaneous tracks still need a spatial index.
4. Retention policy and scheduled deletion are not implemented (P5).
5. Audit log is append-only by convention, not signed.
6. Real-world event accuracy remains BLOCKED on authorized footage (D-02/D-03/D-06).

## Blockers

| Blocker | Impact |
| --- | --- |
| No authorized footage / geometry / legal policy | real evaluation and calibrated pilot |
| No pilot hardware | throughput validation |
| No GitHub credentials in sandbox | branch not pushed; PR body in `reports/pr-p3-p4.md` |

## Key paths

```
src/qorgau/api/{app,db,auth,schemas,worker}.py
frontend/{src,dist}/...  scripts/{run_control_center,start_control_center.*,smoke_control_center,verify_live_http}.py
docs/{control-center,p5-handoff,architecture,roadmap,threat-model}.md
tests/integration/test_api.py
```

## Git

* Branch: `feat/p3-p4-control-center` (from P2 HEAD `61e6707`)
* Base: `main` (`0574415` for P0–P2 history)
* Publication: **not pushed** — no GitHub credentials; PR body and commands in
  `reports/pr-p3-p4.md`. Do not merge automatically.

## Recommended next steps

1. Push the branch, review and open the PR.
2. Obtain authorized footage/geometry/legal policy and run the real-world protocol.
3. Add retention jobs, TLS/reverse-proxy deployment guidance and browser E2E tests.
4. Add a spatial index before multi-lane real-time claims.
