# P5.2 scientific hardening

## Synthetic evaluation

The independent generator starts from analytic braking and departure in road
coordinates, projects through a varied perspective camera, then applies
correlated drift, heavy-tailed noise, irregular timestamps, missed observations,
occlusion and ID splits. Slow movement, boundary jitter, queues, short stops,
calibration errors and combined stress are separate strata. Physical vehicle
identity survives fragmentation in the labels. The labels encode a demo policy,
including queue exemption. Human review remains mandatory.

The pilot took 9.05 s. The final 36.3 s run used 36 tuning scenes and 96 held-out
scenes with disjoint seeds and 64 held-out positive episodes. All methods received
identical held-out observations. Matching used physical identity, zone, temporal
overlap, a 2.75 s early grace period and nearest onset. Extra eligible predictions
count as duplicates within false positives. Brackets give 95% intervals from
2,000 paired whole-scene bootstrap draws stratified by scenario. Onset is
mean absolute error in seconds over matched events.

| Method | Precision | Recall | F1 | False positives | Duplicates | Onset MAE, s |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | .287 [.243–.331] | .609 [.516–.703] | .390 [.330–.450] | 97 [91–103] | 9 [8–11] | 2.245 [2.070–2.416] |
| B1 | .464 [.440–.489] | .703 [.656–.750] | .559 [.528–.588] | 52 [48–55] | 6 [3–8] | 1.846 [1.618–2.083] |
| B2 | .460 [.422–.495] | .625 [.547–.688] | .530 [.479–.577] | 47 [43–52] | 5 [2–8] | 1.733 [1.420–2.029] |
| B3 | .549 [.521–.578] | .781 [.719–.828] | .645 [.609–.679] | 41 [37–45] | 5 [2–7] | .797 [.559–1.045] |
| B4 | .617 [.583–.650] | .781 [.719–.828] | .690 [.653–.726] | 31 [27–35] | 0 [0–0] | 1.179 [.894–1.437] |

B4's paired F1 gain over B3 was .044 [.027–.060] on this mix. B4 still produced
27 of its 31 false positives in the uncalibrated queue stratum and missed all
eight combined-stress positives. Exact and corrupted calibration each matched
8 of 16 paired positives. The calibration contrast is limited to these
corruptions and scenes. Field accuracy remains blocked pending authorized
annotated footage.

Thirteen one-factor settings covered duration, speed, boundary hysteresis,
observation gap, coverage and queue neighbor count. The tuning-selected
0.75× speed thresholds raised tuning F1 from .615 to .640 and scored .676 on
held-out scenes versus .690 for the shipped policy. The shipped policy
was retained. [Seeds, counts and intervals](p5_2-results.json)

## Engine overhead and fixes

Context assessment accounted for about 60% of profiled observe time at 100
tracks on P5.1. P5.2 projects neighbors once per frame and queries a radius grid
with the existing exact distance, alignment and headway rules. Indexed and
linear event traces matched in pixel and calibrated scenes.

| Concurrent tracks | Median ms/frame, P5.1 → P5.2 | P95 ms/frame, P5.1 → P5.2 |
| ---: | ---: | ---: |
| 10 | 2.39 → 2.74 | 4.26–5.47 → 4.00–6.05 |
| 50 | 21.88 → 17.07 | 36.30–37.41 → 20.82–20.93 |
| 100 | 64.38 → 37.34 | 78.30–88.77 → 46.39–47.55 |
| 200 | 207.49 → 89.90 | 254.33–371.56 → 105.27–106.37 |

These Intel N100 engine-only timings summarize two trials per build, with
medians taken across trial medians. The 10-track median increased 0.35 ms.
At 200 tracks the engine alone exceeded a 50 ms frame budget.
[Raw timing trials](p5_2-overhead.json)

B2 now requires stationary time where it previously could fall back to time
inside the zone. Session interruptions propagate at the previous session's
video timestamp. Queue retractions propagate the inconclusive revision to
event consumers.

Validation passed with 56 targeted tests and 261 tests in the full regression,
including real-model tests. Ruff and environment doctor passed. The full suite
reported one dependency warning.

## Reproduce

```powershell
python benchmarks/scientific_p52.py --output reports/p5_2-results.json
python -c "import json; from qorgau.intelligence.evaluation.harness import stress_test; print(json.dumps(stress_test([10,50,100,200],100)))"
```

For timings, switch `PYTHONPATH` between the `src` directories for P5.1
(`5426f3d`) and P5.2, running P5.1 → P5.2 → P5.2 → P5.1 with five-second
gaps. The harness excludes the first 20 of 100 frames per trial. Use the
same Python environment, hardware and power settings.
