# Pull request: P3/P4 — Local control center (backend + frontend)

## Summary

Adds a local-only FastAPI + SQLite backend and a React/TypeScript control center on
top of the P0–P2 vision and intelligence stack: persistent sources/zones/events,
background processing, annotated MJPEG preview, human review, RBAC, audit, evidence,
analytics and KK/RU/EN UI. Preserves all P0–P2 behaviour and CLI commands.

## Backend (P3)

* SQLite schema for users, tokens, sources, zones, processing sessions, events,
  evidence and audit (WAL, foreign keys).
* PBKDF2 password hashing, hashed 256-bit session tokens, HttpOnly/SameSite=Strict
  cookies, Bearer support, CSRF header for cookie mutations, login rate limit.
* RBAC: admin / operator / viewer enforced per route; every mutation audited.
* `ProcessingManager`: one background job at a time; real pipeline mode (YOLOX +
  ByteTrack + AST-VDE) and explicitly labelled synthetic replay mode; progress,
  stop, latest-frame preview, event dedup by `event_id`+`revision`.
* Event review API (human-only transitions), evidence metadata with SHA-256 and
  path-validated downloads, metrics/health/audit endpoints.
* Input validation: file paths must exist, stream URLs rejected, polygons validated
  by the engine's `PolygonZone`, bounded page sizes, loopback bind by default.

## Frontend (P4)

* React 18 + TypeScript + Vite, strict TS build, no CDN or external fonts.
* Dark municipal control-center design with restrained yellow accent.
* Pages: Overview (real DB counters), Live monitoring (MJPEG + event feed + explicit
  REAL VIDEO / SYNTHETIC REPLAY labels), Sources, interactive polygon zone editor,
  Events & human review, Analytics & health, Audit, Login.
* KK/RU/EN locale switch persisted locally.
* Built bundle committed (`frontend/dist`) so `qorgau serve` works offline.

## Verification

* `python -m pytest -q` → **250 passed**, 0 failed, 0 skipped.
* `tests/integration/test_api.py` → 16 tests: auth, rate limit, cookie flags, CSRF,
  RBAC, path/URL validation, zone geometry, event dedup, review, audit, worker
  persistence.
* `scripts/smoke_control_center.py` and `scripts/verify_live_http.py` → real HTTP
  flow: static UI + assets, login cookie, CSRF enforcement, zone save, synthetic run
  (300 frames, 1 event), evidence download, review, audit, traversal blocked.
* Real pipeline run over the CC BY 3.0 clip started and completed through the API
  (12 frames) and streamed preview.
* `npm run build` clean (38 modules, 186.7 kB JS / 59.1 kB gzip).
* No browser automation was available; UI was verified through the built bundle and
  the API contract, not a headless browser.

## Security / privacy

Local accounts only, no default password in the repository, no telemetry, no cloud
calls, no CDN, no face/plate recognition. Evidence defaults to metadata JSON; frames
stay in memory for preview. The audit log is append-only by convention.

## Known limitations

No TLS/MFA, single processing job, no retention job, no browser E2E test, and
real-world accuracy remains blocked on authorized footage/geometry/legal policy.
See `docs/control-center.md` and `docs/p5-handoff.md`.

## Publish (no credentials in the sandbox)

```bash
git push -u origin feat/p3-p4-control-center
gh pr create --base main --head feat/p3-p4-control-center \
  --title "P3/P4: Local control center backend and frontend" \
  --body-file reports/pr-p3-p4.md
```

Do not merge automatically.
