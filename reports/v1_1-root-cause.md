# V1.1 root-cause analysis

## Finding

The original four-second windows were too short for the configured cold-start
motion history and dwell gates. Perfect publisher boxes and identities still
produced zero events. Separately, the production vision chain delivered a
spatially matched track for only **3 of the 14** stationary targets. An
eight-second diagnostic window produced **1 of 4** matches from the vision
chain and **4 of 4** with either box oracle, for both engines. No production
change was applied. These are exposed diagnostics, and municipal accuracy
and pilot deployment remain blocked.

## Evaluation audit

- Reproduced both V1 scenes' detection counts and SHA-256 observation digests
  exactly using the pinned 416 model and default configuration. The protocol's
  maximum-cardinality, then maximum-IoU detector matcher is class agnostic.
  IDF1 uses a sequence-global assignment over framewise IoU ≥ .50 support.
  Event scoring then uses the associated identity and temporal IoU ≥ .30.
  Zero initial event outputs precede and are independent of event matching.
- Joined all **2,014** active V1 rows by frame and identity. Box fields agreed
  exactly with the publisher's occlusion JSON, which supplies the independent
  `stopped` flags. All active GT rows passed ROI filtering. Native boxes were
  interpreted as `xywh` and converted and clipped in source coordinates.
  Shifting GT by −1 px on both axes changed pooled detection TP from 791 to
  789. The metadata does not establish a stronger pixel-origin convention.
- Round-tripped source boxes through the 1920 × 1080 → 416 letterbox and its
  inverse with 0 px maximum error in the check. The detector uses top-left content padding and separate realized
  scales. Its ROI code restores crop-local boxes, adds the configured crop
  offset and clips against the input frame. V1 used no detector crop. Its
  dataset mask was applied symmetrically at clipped bottom centers, including
  the observations supplied to both AST-VDE arms.
- The selected 1-based JPEG indices map to `(frame - 1)/30` seconds using the
  publisher rate. Original clips span 0–3.9667 seconds on that timebase.
  The 14 occupancy episodes are clipped at the right boundary and 13 already
  occupy the first frame. The GT flag identifies stationary occupancy. It
  does not establish prohibited stopping, lane legality or queue membership.
- The detector class filter accepts COCO car, motorcycle, bus and truck after
  best-class selection and before NMS. Publisher classes and the evaluation's
  class-agnostic vehicle envelope are broader. Oracle inputs map electric
  transport to bus, trailer to truck and van to car; native bus, car,
  motorcycle and truck retain their equivalent classes. Oracle boxes enter
  ByteTrack with confidence 1.0.

## Vision failure attribution

At the reporting threshold .35, V1 had 1,223 missed boxes. Of these, **789**
had no IoU ≥ .50 allowed post-NMS detection even at the .10 floor, and **434**
had a qualifying detection below .35. The first group can include localization,
model coverage, class filtering and NMS effects. This instrumentation cannot
distinguish those upstream causes. Among predictions above .35, precision was
54.3% below .50, 79.5% from .50 to .59 and 86.6% at .60 or higher.

| Independent GT stratum | Matched / labels | Recall |
| --- | ---: | ---: |
| Height <48 px | 0 / 265 | 0.0% |
| Height 48–95 px | 179 / 750 | 23.9% |
| Height ≥96 px | 612 / 999 | 61.3% |
| Explicit occlusion | 26 / 1,098 | 2.4% |
| No explicit occlusion | 765 / 916 | 83.5% |
| Upper half, by bottom center | 319 / 1,282 | 24.9% |
| Lower half, by bottom center | 472 / 732 | 64.5% |

Size, visible fraction, region and scene overlap. These strata do not identify
independent causal effects. Scene_05 recall was .252 and scene_06 recall .644.
Scene_06 produced 251 of the 280 false positives. The machine results retain
per-scene strata, including publisher visibility, grid region, class and score.

## Paired oracles and per-target attribution

| Window / observations | Tracking IDF1 | B4 TP / FP / FN | Experimental TP / FP / FN |
| --- | --- | --- | --- |
| V1, predicted + ByteTrack | .391 pooled | 0 / 0 / 14 | 0 / 0 / 14 |
| V1, publisher boxes + ByteTrack | .995 / .995 by scene | 0 / 0 / 14 | 0 / 0 / 14 |
| V1, publisher boxes and identities | 1.000 / 1.000 | 0 / 0 / 14 | 0 / 0 / 14 |
| Eight seconds, predicted + ByteTrack | .617 | 1 / 0 / 3 | 1 / 0 / 3 |
| Eight seconds, publisher boxes + ByteTrack | .914 | 4 / 0 / 0 | 4 / 0 / 0 |
| Eight seconds, publisher boxes and identities | 1.000 | 4 / 0 / 0 | 4 / 0 / 0 |

The V1 time gate is decisive. An ideal uninterrupted track requires at least
1.2 seconds of history (80% of the 1.5-second motion window) before stationary
accumulation can start, then 3.0 seconds of qualifying observed dwell. The
best direct-oracle dwell was 2.700 seconds for B4 and 2.733 for the experiment.
Queue decisions were present in the oracle traces but were unnecessary to
explain the original misses. Observation quality below the gate occurred on
zero traced original target frames.

### All original targets

Detection columns count independently matched frames at .10, .35 and .60.
The last two columns describe actual matched ByteTrack observations in the
target interval. The full artifact adds every arm's motion states, dwell,
warm-up, quality and geometry failures, context decisions and event matching.

| Sequence | Publisher ID | Detections at .10 / .35 / .60 | Matched track frames | Longest same-ID run |
| --- | ---: | --- | ---: | ---: |
| 22 | 1 | 120 / 120 / 73 | 113 | 113 |
| 22 | 2 | 120 / 115 / 16 | 35 | 35 |
| 22 | 3 | 117 / 48 / 0 | 0 | 0 |
| 22 | 4 | 103 / 2 / 0 | 0 | 0 |
| 22 | 5 | 72 / 0 / 0 | 0 | 0 |
| 22 | 6 | 25 / 0 / 0 | 0 | 0 |
| 22 | 7 | 10 / 0 / 0 | 0 | 0 |
| 22 | 8 | 102 / 10 / 0 | 0 | 0 |
| 22 | 10 | 0 / 0 / 0 | 0 | 0 |
| 22 | 11 | 4 / 0 / 0 | 0 | 0 |
| 26 | 2 | 120 / 120 / 120 | 119 | 119 |
| 26 | 3 | 120 / 120 / 0 | 0 | 0 |
| 26 | 5 | 3 / 0 / 0 | 0 | 0 |
| 26 | 6 | 0 / 0 / 0 | 0 | 0 |

For example, sequence 26 target 3 scored at least .35 in all 120 frames but
never had an IoU-matched detection at the .60 new-track threshold. Lowering
the detector's reporting threshold alone cannot change this. Three targets
had one contiguous matched ID each. The other eleven had no spatially
matched track, so the evidence points to absent track coverage on those
targets rather than switches between multiple matched IDs.

The extra 120 frames in sequence 26 were replayed contiguously with the
original 120. Target 2 was matched once both arms had enough time. Targets
3, 5 and 6 still lacked matched tracks and were all recovered by both oracles.
On publisher identities, B4 recorded 30 and 46 passing-gate queue-hold frames
for targets 3 and 6. The experiment recorded 31 and 47. Target 2 also had
15 passing-gate unknown-context settling frames in each arm. These are allowed
policy transitions and all four oracle targets eventually emitted. The
annotation lacks independent queue truth to establish whether a hold was
correct on the road. For the sole uncensored match in the direct oracle, onset
errors were .467 s (B4) and .433 s (experiment). The actual-chain match was
left-censored.
The observed transition traces provide no evidence of an event creation or
event matching defect causing the V1 zeros.

## Development-only Pareto comparison

The first 48 frames of each development sequence, `seq_01_evening` and
`seq_04_morning`, were selected from official training scenes before the
comparisons. Measured on the Windows Intel N100 using CPU ONNX Runtime.
Vision-stage time covers quality assessment, enhancement when applied,
detector and tracker. It excludes JPEG decoding and scoring. Wall cost is
the mean of the two scene medians. CPU cost is the mean process CPU time
per frame, summed across threads by the OS. The frontier marks strict
F1/cost non-domination separately for each cost axis. Small timing
differences from single passes are not reliable speedups.

| Configuration | Precision | Recall | F1 | Wall ms | CPU ms | Frontier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 416 default, .35 | .832 | .334 | .476 | 23.93 | 87.08 | |
| 416, reporting .25 | .750 | .383 | .507 | 23.86 | 86.10 | Wall and CPU |
| 416, reporting .50 | .909 | .246 | .387 | 24.75 | 89.84 | |
| 416, fixed normalized crop [.15, .15, .70, .75] | .601 | .287 | .388 | 23.99 | 87.24 | |
| 416, conditional CLAHE | .832 | .334 | .476 | 24.97 | 94.24 | |
| 416, tagged-demo normalization only | Undefined | 0 | 0 | 25.08 | 85.61 | CPU, unusable outputs |
| 640 requested | Blocked | Blocked | Blocked | | | |

The pinned ONNX graph rejects 640 × 640. A comparison requires a compatible
verified 640 artifact. All development frames were classified normal, so
conditional CLAHE fired zero times. Its effectiveness on genuinely dark
frames was not tested here. Reporting thresholds leave the detector's .10
floor and ByteTrack's .50 association/.60 spawn settings intact. Thus
development IDF1 stayed identical across the three reporting thresholds.
The pinned-release source demo applies RGB ImageNet normalization, unlike
QORGAU's input. Applying just that normalization with QORGAU's geometry
produced zero reportable detections on these clips. The discrepancy alone
does not justify changing the deployed model interface. [Tagged upstream demo](https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/0.1.1rc0/demo/ONNXRuntime/onnx_inference.py) · [Tagged preprocessing](https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/0.1.1rc0/yolox/data/data_augment.py)

## Smallest evidence-supported next steps

1. Correct the evaluation window before changing AST-VDE. Use longer contiguous
   spans with pre-roll and label left/right censoring separately. Establish
   uncensored stop, resume and queue cases before scoring onset or exemptions.
2. Use fresh development scenes to test a narrow tracker-spawn change against
   FP, ID switches and track coverage. Select cases with sustained sub-.60
   matches and independently labelled stationary targets. The .25 reporting
   result alone cannot recover track IDs.
3. Prioritize localization and visibility for small or occluded vehicles.
   Use a verified 640 export or a documented region on fresh development scenes.
   The fixed crop tested here does not support deployment. Validate any candidate
   once on new, physically disjoint evaluation scenes.

## Reproduction

SVMOT is used for noncommercial research under the publisher's CC BY-NC 4.0
license. The extension uses only original held-out scene_06. Development
uses scene_01 and scene_02 and no frames from either exposed V1 scene. The
additional selected ZIP spans total 138,320,363 bytes; both private manifests
record the individual member hashes. Raw JPEGs and labels remain outside
Git. The evaluator is local and uses the pinned model. [SVMOT release](https://zenodo.org/records/19468203)

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/fetch_v1_svmot.py ..\svmot-v1-private --jobs 4
& $py scripts/fetch_v1_1_svmot.py ..\svmot-v1-1-private
& $py scripts/diagnose_v1_1.py ..\svmot-v1-private ..\svmot-v1-1-private --output ..\v1-1-results.json
```

Ruff and 68 targeted tests passed. [Per-target traces, stratified counts, hashes and Pareto metrics](v1_1-root-cause-results.json)
