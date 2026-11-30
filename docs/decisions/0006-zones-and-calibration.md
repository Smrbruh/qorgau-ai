# ADR 0006 — Configured polygon zones with optional ground-plane calibration

* Status: accepted
* Date: 2026-11-30
* Context: P2 spatial intelligence

## Context

The case is about stopping inside yellow-line zones, but the system has no authorized
imagery of the actual road markings, no camera geometry and no legal definition of the
zones. Detecting paint automatically would be both unreliable and legally dubious.

## Decision

1. Zones are **operator-configured polygons** with an explicit type (`NO_STOPPING`,
   `NO_PARKING`, `MONITOR_ONLY`), version and source/resolution binding. They are
   validated (≥3 vertices, non-zero area, no self-intersection) and drawn by the
   operator, not inferred.
2. Membership uses a ground-contact approximation (bottom-centre) with **spatial
   hysteresis**, so boundary jitter cannot flicker membership.
3. Calibration is **optional**: a validated homography from ≥4 correspondences enables
   metric reporting; without it the engine reports pixel proxies and never metres.
4. Metric claims require resolution-matched calibration and a point below the horizon;
   otherwise projection raises.

## Alternatives rejected

| Alternative | Reason |
| --- | --- |
| Automatic yellow-line segmentation | No training data, no legal definition, high false-positive risk; would overclaim |
| Zone in metric world coordinates only | Pilot cannot be demonstrated without calibration; uncalibrated mode is required |
| Single global zone per camera | Different lanes/policy areas need different types and thresholds |
| Auto-calibration from lane markings | Unverified research problem; would fabricate geometry |

## Consequences

* Honest, auditable zones that the customer can review and version.
* Metric accuracy depends on operator-provided measurements (D-03), which is a
  documented blocker, not a hidden assumption.
* No claim of automatic road-marking recognition anywhere in the product.
