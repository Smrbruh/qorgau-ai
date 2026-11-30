# P3 handoff — local storage, review and operator backend

P2 ends with a local engine that writes potential events. P3 adds persistence, a
review workflow, an operator API and a minimal dashboard. **Nothing below is
implemented in P2**; this is the contract to build against.

## 1. Data model to persist

```
Source(id, label, kind, resolution, fps, authorized_by, created_at)
Session(id, source_id, started_at, ended_at, engine_version, config_hash)
Zone(id, source_id, version, type, points, hysteresis_px, flow_direction, valid_from)
Calibration(id, source_id, version, resolution, homography, residuals, reliability)
Event(id, schema_version, session_id, zone_id, track_id, times, durations,
      calibration_mode, context, quality, explanation, lifecycle, review,
      revision, policy_id, first_seen_at)
Evidence(id, event_id, kind, path, sha256, bytes, created_at, retention_until)
ReviewAction(id, event_id, reviewer_id, action, reason, created_at)
AuditLog(id, actor, action, object_type, object_id, at, metadata)
```

Versioning rules: store `schema_version` per event; migrations are append-only; never
rewrite historical event bodies (supersede with a new revision instead).

## 2. Ingestion

* Preferred: the engine writes JSONL (`event_update` records) and P3 tails it,
  deduplicating by `event_id` + `revision`. This keeps P2 and P3 decoupled.
* Alternative: an in-process sink interface. Do not fork the engine.
* Ingestion must be idempotent; sessions are explicit, not inferred from wall time.
* Reject events with unknown `schema_version` rather than guessing.

## 3. Review workflow

```
PENDING_REVIEW --accept--> ACCEPTED
               --reject--> REJECTED
               --cannot decide--> INCONCLUSIVE
```

* Only an authenticated reviewer may transition; the engine never does.
* Every transition writes a `ReviewAction` and an `AuditLog` entry.
* No transition may create a fine, a notice or an enforcement record.
* Retracted (`INCONCLUSIVE`, `queue_context_detected`) events are not counted as
  pending workload.

## 4. Evidence storage

* Keep original frames, annotated frames and metadata **separate**; never overwrite
  originals with enhanced imagery.
* Bounded retention with an explicit policy (customer input, D-07); default proposal:
  30 days for crops, 90 days for metadata, configurable.
* Hash every artifact on write; verify on read; log mismatches.
* Hashes are integrity checks, not a legal chain of custody.
* No uploads; no cloud AI; no plate/face processing. Optional crops may contain people
  and must be access-controlled.

## 5. Suggested HTTP API (future)

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/v1/health` | liveness, engine version, last frame per source |
| GET | `/api/v1/sources` | configured sources and status |
| GET | `/api/v1/zones` | zones with calibration ids and versions |
| GET | `/api/v1/events?status=&zone=&from=&to=&limit=&cursor=` | paged event list |
| GET | `/api/v1/events/{id}` | event detail + evidence references + audit trail |
| POST | `/api/v1/events/{id}/review` | `{action, reason}`; authenticated reviewer only |
| GET | `/api/v1/metrics` | processing FPS, engine latency, degraded sources |

Rules: read-only by default; review is the only mutation; every mutation is audited;
no endpoint deletes events; pagination mandatory; no unauthenticated access outside
`/health`.

## 6. Authentication and boundaries

* Local network only by default (bind to loopback or an explicitly configured
  interface).
* Sessions/cookies with CSRF protection, or a signed local token; no default password.
* Role split: `viewer`, `reviewer`, `admin` (admin can edit zones/calibration).
* The engine process stays offline-oriented; the backend must not call cloud AI.
* Camera credentials stay in the backend secret store, never in the browser, logs or
  event records.

## 7. Retention and privacy

* Retention policy per artifact type, enforced by a scheduled job.
* Deleting evidence must keep the audit record (who, when, why).
* Faces/plates: do not add recognition; if a future legal review requires blurring,
  do it on export, never in the pipeline.
* No publication of footage to repositories or external services.

## 8. Metrics and health

Persist per-session: processed FPS, engine ms/frame, frame quality distribution,
dropped frames, event throughput, degraded-source flags, model SHA-256, policy id.
Alert on: no frames for N seconds, degraded quality ratio above threshold, queue of
unreviewed events above threshold, storage above capacity.

## 9. Compatibility promises to P2

* Event ids are deterministic per episode; P3 must not rewrite them.
* `lifecycle_status` and `review_status` are independent; do not collapse them.
* `motion_summary.unit` decides whether a number is metres or pixels. Never convert.
* `INTERRUPTED` events remain reviewable; `INCONCLUSIVE` queue retractions should be
  filtered from the default pending list.
* P2 tracks are session-scoped; P3 must never merge tracks across sessions or cameras.

## 10. Out of scope for P3

Automatic enforcement, fine calculation, cross-camera identity, cloud inference,
mobile apps, and anything requiring legal certification of evidence.
