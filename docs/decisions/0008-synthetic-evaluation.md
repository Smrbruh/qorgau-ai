# ADR 0008 — Evaluation on a deterministic synthetic suite plus baseline ladder

* Status: accepted
* Date: 2026-11-30
* Context: P2 evaluation

## Context

No authorized, annotated yellow-line footage exists. Reporting accuracy numbers on
unannotated footage would be fabrication; evaluating only on one happy-path clip would
hide failure modes (queues, gaps, sessions, boundary cases). Real-world evaluation must
remain explicitly blocked.

## Decision

1. Build a **deterministic scenario generator** (30 behaviours) with known expected
   outcomes and seeds; frames are synthesized observation streams, not rendered video.
2. Split development seeds (`0..29`) from held-out seeds (`1000..1029`); report on
   held-out only, and state that both come from the same generator.
3. Define event matching (same track/zone, onset within tolerance) **before** running
   the comparison; deduplicate by event id.
4. Compare a baseline ladder B0 (presence) → B4 (full engine), plus a one-component
   ablation.
5. Label every result `SYNTHETIC` in JSON and prose; never convert it into real-world
   precision/recall.
6. Keep the real-world protocol (annotation, matching tolerances, held-out footage)
   documented but blocked until footage and policy exist.

## Alternatives rejected

| Alternative | Reason |
| --- | --- |
| Accuracy on the CC BY clip | No annotations; would be invented |
| Only qualitative demos | Not reproducible; hides regressions |
| Random synthetic tests without expectations | Cannot measure recall, only crashes |
| Tuning on the same scenarios used to report | Inflates results; hence the seed split |
| Rendering synthetic video for evaluation | Adds rendering confounds; observation-level tests isolate engine behaviour |

## Consequences

* Reproducible regression signal and honest ablation evidence.
* Strong optimism bias is documented; real-world performance is expected to be lower.
* The harness doubles as a fast offline development loop (no inference required).
