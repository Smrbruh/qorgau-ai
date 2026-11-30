# ADR 0004 — CPU-first execution and fully offline runtime

* Status: accepted
* Date: 2026-11-30
* Related: mission constraints C6/C7/C8/C14, `docs/requirements.md` NFR-01/NFR-02

## Context

The pilot may run on modest municipal hardware with no GPU and unreliable
connectivity. Cloud AI APIs are prohibited, and a mandatory external service would
make the system unusable in a real deployment. Any network dependency in the
inference path is both a cost and a privacy problem.

## Decision

1. The inference and tracking path performs **no network I/O**. Model weights are
   acquired once, explicitly, through `scripts/download_models.py`, verified by
   SHA-256 and stored locally.
2. The default and only supported execution provider in P1 is
   `CPUExecutionProvider`. `model.device` accepts `cpu` and `auto`; `auto` still
   resolves to CPU in this build. GPU providers are a documented future option, not
   a silently attempted path.
3. Thread count is configurable (`num_threads`, 0 = auto = `min(4, cpu_count)`),
   because CPU-bound inference is the dominant cost.
4. Everything the runtime needs is in the repository plus the two local
   directories `models/` and `data/`.

## Alternatives considered

| Alternative | Why rejected |
| --- | --- |
| Cloud inference | Explicitly prohibited; also adds latency, cost and data-protection risk. |
| GPU-first | No GPU on the reference machine; would exclude the pilot hardware. |
| Runtime model download | Violates offline operation and introduces a supply-chain surface; forbidden by design. |
| Bundling weights in git | Bloats the repository and creates an unchecked binary artifact; manifest + SHA-256 is auditable. |

## Consequences

* Positive: works on a disconnected laptop, predictable latency, no per-request cost,
  verifiable offline behaviour (tested with HTTP blocked), small attack surface.
* Negative: performance is bounded by the CPU; 20 FPS measured on 4 cores, and it
  will be slower on weaker hardware. Night/small-object accuracy remains a model
  limitation, not a deployment trick.
* Verification: `tests/integration/test_real_inference.py::test_inference_does_not_touch_the_network`.
