# ADR 0005 — Repository architecture: modular monolith

* Status: accepted
* Date: 2026-11-30
* Related: `docs/architecture.md`

## Context

A small team (and, for this phase, autonomous agents) must deliver a maintainable
foundation that can grow into zone logic, storage and a dashboard without a rewrite.
The deployment target is a single local machine. Premature distribution would add
operational cost with no benefit.

## Decision

One installable Python package (`src/qorgau`) with a `src/` layout, a single
process, one CLI and explicit internal protocols (`VideoSource`, `Detector`,
`Tracker`). Phases map to packages: `vision/` (P1), later `intelligence/` (P2),
`storage/` and `ui/` (P3). Configuration is a validated YAML file; artifacts are
plain files (MP4, JSONL, JSON). Tests mirror the source layout.

## Alternatives considered

| Alternative | Why rejected |
| --- | --- |
| Microservices + message bus | Operational overhead, no scaling need, harder offline deployment. |
| Notebook-first prototype | Not testable, not shippable, invites hidden state. |
| Framework-heavy layout (FastAPI/Django now) | No server exists in P1; would be an empty shell. |
| Flat single-file script | Cannot hold contracts, tests and future phases; poor reviewability. |
| Plugin architecture with dynamic loading | Unneeded complexity and an extra code-execution surface. |

## Consequences

* Positive: simple to run and reason about, contracts enforced by typing and tests,
  clear extension points, one dependency set, easy packaging for the pilot.
* Negative: a single process cannot use multiple cameras beyond CPU capacity
  (P4 concern); no isolation between stages (acceptable at this scale).
* Reversibility: the protocols allow extracting stages into services later without
  changing the algorithms or the observation schema.
