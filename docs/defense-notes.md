# Technical defense notes (v0.2.0 candidate)

Use these answers for judges/reviewers. Every claim points to a local artifact; nothing
here relies on cloud metrics.

## Claim matrix

| Claim | Can we claim it? | Evidence |
| --- | --- | --- |
| Runs fully locally on CPU | **Yes** | ONNX Runtime CPUExecutionProvider; `qorgau doctor`; offline 8-frame run; no network in runtime |
| Detects/tracks vehicles on the demo clip | **Yes, qualitatively** | annotated demo video, tracks JSONL, browser workflow |
| Potential stopping events for human review | **Yes** | AST-VDE events, review UI, event JSONL, gates/quality in payload |
| Measured synthetic event behaviour (B4 F1 0.690, P5.2) | **Yes, labelled synthetic** | `reports/p5_2-results.json`, `docs/evaluation-protocol.md` |
| Municipal / field detection accuracy | **No — BLOCKED** | no independent annotated traffic-camera scene |
| Legal violation accuracy or fines | **No — never claimed** | events are `PENDING_REVIEW`; no enforcement path |
| 25 FPS target | **No** | Control Center ≈16.7 FPS with preview; V1.3 runtime median 23.8 headless |
| RAM ≤350 MiB | **Yes** | Control Center ≈128 MiB; pipeline ≈123 MiB |
| Preprocessing mismatch identified and measured | **Yes, diagnostic** | V1.3.3 paired experiment, +0.184 mAP50 for BGR on exposed frames |
| Preprocessing candidate is validated | **No — PARTIAL** | one re-evaluated scene; F1 −0.022; throughput −7 %; opt-in only |
| AP/IDF1 correctness audited | **Yes** | AP omission fixed and tested; global IDF1 tested; coverage labelled heuristic |
| Independent validation | **No** | the only held-out scene was already evaluated in V1.2 |

## Likely questions

**"Is this accurate enough for enforcement?"**
No claim of legal accuracy is made. The system produces *potential* events for human
review. Enforcement requires an independent annotated evaluation and a legal policy
(from the customer), neither of which exists.

**"Is the video or data private?"**
All inference is local. The runtime has no cloud/telemetry. Demo footage is the
authorized parking-lot clip or a CC BY 3.0 public clip; no private footage is committed.
Evidence defaults to metadata hashes; crops are off by default.

**"How do you know it is not overfitted to the demo?"**
We distinguish: (a) synthetic scenario results clearly labelled, (b) previously exposed
diagnostic scenes, (c) one re-evaluated held-out scene. No claim of independence for
(c). This is why the candidate stays experimental.

**"Why not ship the BGR candidate?"**
It improves mAP50/IDF1 on one already-exposed scene but lowers F1 slightly and costs
~7 % throughput in the Control Center. The frozen promotion rule requires more
evidence; production defaults remain RGB/0.35/default tracker.

**"What is the biggest risk?"**
Data: no independent annotated traffic-camera scene or event annotations. Second:
small-object recall remains ≈0–0.4 %. Third: night/low-light detection remains weak.

**"What was fixed in the last phase?"**
AP mAP aggregation counted classes with ground truth but no predictions as absent,
inflating mAP; fixed to AP=0 and tested. Global IDF1 replaces a greedy proxy. Coverage
is explicitly heuristic, not an event metric.

**"Does the release preserve v0.1.0?"**
Yes: tag `v0.1.0` and release artifacts are untouched. This candidate adds
documentation, an opt-in config and tests; no model or architecture changes.
