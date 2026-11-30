# P5.2.1 context intelligence

## Failure diagnosis and development

The prior P5.2 diagnostic queue scenes had a median **118.13 px** between adjacent
vehicle centers over 378 settled separations. B4's uncalibrated short-headway
threshold is **70 px**. Projected vehicle size and apparent spacing vary together,
so the experiment scores gaps in apparent vehicle lengths and requires plausible
same-lane alignment and similar scale. It uses chains of adjacent vehicles to
handle subjects at either end of a queue.

A chain alone suppressed independent parked vehicles on development scenes.
Collective mode required aligned, observed advancement before the stopped
cohort qualified for exemption. The temporal dwell latch performed worse under
changing membership. Unconfirmed cohorts retain ordinary B4 review eligibility.

| Development arm | F1 | Recall | Queue FP | Combined misses |
| --- | ---: | ---: | ---: | ---: |
| Original B4 | .657 | .697 | 13 | 3 |
| Normalized headway alone | .588 | .455 | 2 | 3 |
| Headway and collective motion | .800 | .727 | 2 | 3 |
| Temporal dwell latch | .676 | .727 | 13 | 3 |
| Gap handling alone | .694 | .758 | 13 | 3 |
| Collective motion and gap handling | **.825** | **.788** | 3 | 3 |

Fragmentation restarted motion warmup. Repeated missing frames also charged
the same elapsed time multiple times in B4's unobserved-duration accounting.
The candidate counts each missing interval once. Nearby observed endpoints
can preserve pre-event state across a bounded gap. A fragment link requires
a unique, same-session and same-zone match with comparable class, size and
position. The motion estimator adds real samples only and awards zero
stationary dwell through missing intervals. Open review events keep their
original track identity.

Even with oracle identity links, five of eight previous combined-stress
episodes had under 3 s bracketed by consecutive observed frames during the
latent stop. The upper bound ranged from 1.34 to 4.08 s. This limits gains
from association alone under the existing dwell requirement.

## Fresh locked results

The selected implementation and seed protocol were frozen in `a03ce6a`
before opening the fresh evaluation. Development used 42 scenes from seed
base 820000. Evaluation used 112 paired scenes and 88 positive episodes
from seed base 920000 across 14 strata, including independent parked neighbors
and rolling queues. Intervals used 2,000 paired, case-stratified bootstrap
draws. [Lock and fingerprints](p5_2_1-lock.json)

| Held-out measurement | Original B4 | Candidate | Paired change, 95% CI |
| --- | ---: | ---: | --- |
| Precision | .642 | .880 | +.237 [.195, .284] |
| Recall | .795 | .830 | +.034 [−.011, .080] |
| F1 | .711 | **.854** | +.143 [.109, .179] |
| False positives | 39 | 10 | |
| Queue false positives | 32 | 3 | |
| Missed positives | 18 | 15 | |
| Combined-stress misses | 8 | 7 | |
| Duplicate predictions | 2 | 2 | |
| Positive abstentions | 16 | 15 | |
| Positive review coverage | 79.5% | 83.0% | |
| Positive decision coverage | 81.8% | 83.0% | |
| Positive queue-exemption errors | 2 | 0 | |
| Engine latency p50/p95, ms | .267 / 1.226 | .299 / 1.524 | |

An abstention is an unmatched positive with no affirmative queue exemption.
It remains a false negative. Decision coverage counts a matched review event
or an affirmative exemption, including mistaken exemptions. Review coverage
is the share of positives with matched pending-review events. Combined inputs
had detections on 59.1% of in-episode samples across both methods. The candidate
recovered one combined positive and matched 24 of 24 independent parked-neighbor
positives versus 22 with original B4. [Per-case results and intervals](p5_2_1-results.json)

The candidate cleared the synthetic promotion criteria and is available for
opt-in local pipeline runs with `intelligence.enable_context_intelligence: true`
in the run configuration. The original production default remains in place
pending field evidence. Seven combined-stress misses and higher engine
latency remain material limitations. Field accuracy requires authorized
annotated footage. Human review remains mandatory.

## Hybrid index

All measured modes returned identical neighbor evidence. At 16 tracks,
linear queries took 0.197 ms dense and 0.231 ms spread, versus 0.312 and
0.301 ms for a forced grid. At 32 tracks the grid helped the spread case.
The default crossover moved from 16 to 32 tracks, and self-exclusion now
happens inside the search loop. Dense 32–50-track microbenchmarks still
favored linear search.

Two Intel N100 engine trials per build gave median-of-medians of 3.90 → 2.66
ms at 10 tracks and 4.42 → 3.83 ms at 16. The 10-track baseline varied from
2.61 to 5.19 ms. [Index sweep and engine trials](p5_2_1-index.json)

Validation passed with 51 targeted tests and 265 full regression tests,
including real-model tests. Ruff and environment doctor passed. The full suite
reported one dependency warning.

## Reproduce

```powershell
python benchmarks/context_p521.py development --output artifacts/p521-dev.json
python benchmarks/context_p521.py locked --lock reports/p5_2_1-lock.json --output artifacts/p521-locked.json
python benchmarks/context_p521_index.py --output artifacts/p521-index.json
python -c "import json; from qorgau.intelligence.evaluation.harness import stress_test; print(json.dumps(stress_test([10,16],140)))"
```

For engine timings, alternate the P5.2 and P5.2.1 `src` paths in `PYTHONPATH`
in P5.2 → P5.2.1 → P5.2.1 → P5.2 order on the same machine.
