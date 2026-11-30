# Event schema (`schema_version` 1.0)

Every event is a **potential** event. `review_status` starts as `PENDING_REVIEW` and
can only be changed by an authorized human review operation (not implemented in P2).
The engine never writes `ACCEPTED` or `REJECTED`.

## 1. JSONL output

`--events-output` (or `analyze-tracks --output`) writes one JSON object per event
update:

```json
{"record_type":"event_update","transition":"created","previous_state":"STATIONARY",
 "current_state":"POTENTIAL_EVENT","event": { ...event... }}
```

`transition` is `created`, `closed`, `interrupted` or `replay_final`. A consumer must
**deduplicate by `event.event_id`** and keep the highest `revision`; updates for one
episode are not separate predictions.

## 2. Event fields

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | `"1.0"` |
| `event_id` | string | deterministic `evt_` + 20 hex chars |
| `source_id` | string | P1 source label (redacted for streams) |
| `session_id` | string | capture session; ids never cross sessions |
| `zone_id`, `zone_version` | string | configured zone identity |
| `track_id` | int | P1 track id (session-scoped, **not** a vehicle identity) |
| `vehicle_class` | string | `car`, `truck`, `bus`, `motorcycle` |
| `start_s` | float | first stationary sample inside the zone |
| `last_observed_s` | float | last frame in which the vehicle was observed |
| `end_s` | float or null | closure time; null while open |
| `observed_stationary_duration_s` | float | observed stationary time only |
| `unobserved_duration_s` | float | accumulated gaps |
| `elapsed_duration_s` | float | `last_observed_s - start_s` |
| `calibration_mode` | string | `calibrated` or `uncalibrated` |
| `calibration_id` | string or null | required in calibrated mode |
| `motion_summary` | object | unit (`m` or `px`), speeds, displacement, thresholds |
| `contextual_state` | string | `ISOLATED_STOP`, `QUEUE_LIKELY`, `TRAFFIC_MOVING`, `CONTEXT_UNKNOWN` |
| `quality_summary` | object | heuristic scores + flags (not probabilities) |
| `explanation` | string | human-readable, ends with "not a legal finding" |
| `evidence_references` | list | local evidence paths, if enabled |
| `lifecycle_status` | string | `OPEN`, `CLOSED`, `INTERRUPTED` |
| `review_status` | string | `PENDING_REVIEW`, `ACCEPTED`, `REJECTED`, `INCONCLUSIVE` |
| `termination_reason` | string | `vehicle_moved`, `zone_exit`, `observation_gap`, `track_expired`, `session_changed`, `stream_ended`, `queue_context_detected`, ... |
| `policy_id`, `policy_version` | string | reproducing the decision |
| `revision` | int | increments on updates |
| `assessment` | object | `score` (features + weights), `gates` (passed/failures) |

## 3. Invariants (enforced at construction)

* all durations finite and `≥ 0`;
* `observed_stationary_duration_s ≤ elapsed_duration_s`;
* `last_observed_s ≥ start_s`; `end_s ≥ start_s` when present;
* `calibration_mode ∈ {calibrated, uncalibrated}`;
* metric units only in calibrated mode (`motion_summary.unit == "m"`);
* `review_status` is `PENDING_REVIEW` or `INCONCLUSIVE` for engine-written events;
* identifiers non-empty; event ids unique per episode.

## 4. Lifecycle vs review

| Example | lifecycle | review |
| --- | --- | --- |
| still stationary inside the zone | `OPEN` | `PENDING_REVIEW` |
| vehicle drove away | `CLOSED` (`vehicle_moved`) | `PENDING_REVIEW` |
| stream lost mid-episode | `INTERRUPTED` (`observation_gap`/`stream_ended`) | `PENDING_REVIEW` |
| queue recognised after an early event | `INTERRUPTED` (`queue_context_detected`) | `INCONCLUSIVE` |
| human rejects | unchanged | `REJECTED` |

`INTERRUPTED` does **not** mean "no event happened"; it means the engine could not
observe the end of the episode. Such events remain reviewable; queue-retracted ones
are `INCONCLUSIVE` and should not be counted as pending workload.

## 5. Evidence

Evidence is local only (`intelligence.evidence_dir`). Metadata JSON is always written;
vehicle crops are **disabled by default** (`save_evidence_frames: false`) because they
may contain people. Every file's SHA-256 is recorded. A hash proves integrity after
writing, not legal chain of custody.

## 6. Versioning

Any breaking change to field names or semantics bumps `schema_version`. Additive
fields keep the version. Consumers must ignore unknown fields and tolerate `null`
for optional timestamps.
