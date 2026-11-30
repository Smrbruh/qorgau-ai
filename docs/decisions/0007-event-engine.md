# ADR 0007 — Event engine: explicit FSM with mandatory gates, score for explanation

* Status: accepted
* Date: 2026-11-30
* Context: P2 event generation

## Context

The engine must turn noisy tracks into explainable potential events, avoid duplicate
events for one stopping episode, stay conservative under occlusion, and never claim a
legal violation. A pure weighted score would let a high score override missing
evidence; a learned classifier would require labelled violation data we do not have.

## Decision

1. One explicit finite-state machine per `(source, session, track, zone)`, with an
   enumerated transition table; illegal transitions raise.
2. **Mandatory gates** decide emission: valid zone/resolution, enough observations,
   stationary evidence, minimum observed duration, coverage, quality, valid metric
   claims. Gates cannot be traded against each other.
3. A transparent weighted score (`Z, M, D, Q` minus `C, U`) is computed **after** the
   gates for prioritisation and explanation only.
4. Episode-scoped durations; observed and unobserved time are separate; gaps freeze the
   timer; long gaps close the episode as `INTERRUPTED`.
5. One event id per uninterrupted episode; deterministic hashing.
6. Review status is human-only; the engine writes `PENDING_REVIEW`.

## Alternatives rejected

| Alternative | Reason |
| --- | --- |
| Pure weighted-sum threshold | Cannot enforce "no duration, no event"; easy to overclaim |
| Learned event classifier | No labelled violation data; would be untrained/fabricated |
| Frame-level classification | Counts the same episode many times; not event-level |
| Emit on every stationary frame | Duplicate events; unusable review queue |
| Queue-agnostic logic | Massive false positives at lights and in traffic |

## Consequences

* Explainable, testable behaviour with 30 scenario tests and clear invariants.
* More conservative than a score-only approach: some true stops with poor coverage are
  missed by design.
* Thresholds remain demonstration defaults until the customer defines the legal policy
  (D-06).
