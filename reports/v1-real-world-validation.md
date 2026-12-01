# QORGAU V1 independent real-recording evaluation

## Scope and protocol

This noncommercial research exercise evaluates public real traffic recordings
with publisher annotations. The evaluation has no legal parking labels or
surveyed municipal zones. **Municipal accuracy and pilot deployment remain
BLOCKED.** The original B4 default and v0.1.0 release remain intact.

[Protocol](v1-evaluation-protocol.json) was committed as `6928d77` before
inference. Scene selection uses the first sequence in each official held-out
physical scene and the first 120 contiguous frames of each sequence. The
four other physical scenes were reserved for development and did not undergo
development inference. No threshold, policy or algorithm was tuned.

## Dataset screening

| Candidate | Provenance, availability and labels | Decision |
| --- | --- | --- |
| SVMOT v1.0 | Parshikov and collaborators, Moscow Institute of Physics and Technology. CC BY-NC 4.0. Open 18,336,278,868-byte ZIP, official scene split, MOT rows and independent `stopped` flags in `occlusion.json`. Exact HTTP 206 spans were verified. | Selected for noncommercial bounded research. [Zenodo release](https://zenodo.org/records/19468203) |
| Stationary-vehicle candidate | Khan and Kelly, Liverpool John Moores University. CC BY 4.0. The public v1 file listing gives a 7,881,710,264-byte archive. Its small data description confirms annotated frames and Pascal VOC/YOLO labels. It does not document persistent identity or stopped-episode truth. | Metadata and description inspected. Media not acquired. [Mendeley record](https://data.mendeley.com/datasets/5d8k5bkb93/1) |
| AI City Challenge | Organizer lists Track 4 for public download. The 2021 inventory gives 100 training and 150 test clips at roughly 15 minutes each. The relevant truth is anomaly time intervals with crashes or stalls and different handling of routine congestion. Benchmark download access and evaluation registration are distinct. Archive byte size and redistribution terms were not independently verified. | Media not acquired. [Dataset access](https://www.aicitychallenge.org/ai-city-challenge-dataset-access/) · [Track 4 semantics](https://www.aicitychallenge.org/2021-data-and-evaluation/) |

SVMOT publisher archive SHA-256 is recorded in the protocol for identification.
The full archive hash was not independently verified because only selected spans
were fetched. The acquisition script independently verifies the publisher's
scene manifest hash, exact ranges, member sizes and ZIP CRCs. It computes SHA-256
for each selected small file and JPEG. Raw images, annotations and observations
stay outside Git. The Mendeley description matched the publisher SHA-256
`f0715ec680c01496284a46d712bd917d1d60f5fe09cf46f74adfc4a764f59659`.

## Reproduction

Use the existing local CPU environment with the pinned verified YOLOX-Nano
weights. Use SVMOT solely for research compatible with its license.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/fetch_v1_svmot.py ..\svmot-v1-private --jobs 4
& $py scripts/evaluate_v1_svmot.py ..\svmot-v1-private --output ..\v1-svmot-metrics.json
```

Only the acquisition command accesses the internet. The evaluator scores
aggregate results locally and checks the private member manifest. It excludes
boxes whose clipped bottom centers fall outside the publisher ROI. Detection
uses the default high confidence threshold and one-to-one IoU ≥ 0.50.
The identity score uses per-sequence global assignment and sums ID counts
before calculating IDF1. This is class-agnostic, includes retained publisher
vehicle classes and does not apply MOTChallenge ignore-class rules. [Identity metric reference](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/identity.py)

The fetcher reuses local members after CRC verification and honors rate-limit
retry delays. A full-archive response, a byte-budget violation or an incomplete
selection stops acquisition. No clips from other datasets replace failed scenes.

For the paired comparison, both arms receive the same frozen recorded detector
and ByteTrack observations and frame quality. An uncalibrated full-frame
demonstration polygon supplies engine geometry. Publisher `stopped` runs of at
least 90 contiguous in-ROI frames define stationary occupancy targets. Event
matching uses global track identity plus temporal IoU ≥ 0.30. A stopped vehicle
can be waiting lawfully and can be suppressed by context gates. These scores
compare review signals with labelled stationary occupancy.

## Measured results

The selected member spans total **160,908,630 bytes**. All 249 members passed CRC
and length checks. Evaluation ran on Windows, Intel N100 with four logical CPUs,
Python 3.11.9, OpenCV 4.14.0 and ONNX Runtime CPU 1.32.0. The selected directory
names in the official scene split govern identity and grouping. The archive's
internal sequence metadata uses the aliases `seq_20_morning` and
`seq_25_evening` for those two directories. Both declared 30 FPS and the
requested JPEG counts and dimensions matched.

| Held-out scene | Frames | Detection TP / FP / FN | Precision | Recall | IDF1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| scene_05, seq_22_morning | 120 | 326 / 29 / 966 | .918 | .252 | .223 |
| scene_06, seq_26_evening | 120 | 465 / 251 / 257 | .649 | .644 | .615 |
| Pooled | 240 | 791 / 280 / 1,223 | **.739** | **.393** | **.391** |

The pooled ID counts were 497 IDTP, 33 IDFP and 1,517 IDFN. The conditional
95% intervals for detection precision and recall were **[.697, .781]** and
**[.352, .432]**, from 2,000 seeded resamples of contiguous one-second blocks
within each scene. These intervals condition on the two short clips. Two
physical scenes cannot support scene-population uncertainty bounds for IDF1 or
event metrics. HOTA was outside the frozen scoring implementation.

| Paired engine | Stationary targets | Matched | False alarms | Misses | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Original B4 | 14 | 0 | 0 | 14 | Undefined | 0 | 0 |
| Experimental collective + gaps | 14 | 0 | 0 | 14 | Undefined | 0 | 0 |

Both arms emitted zero review events. Ten targets were in scene_05 and four
were in scene_06. All 14 continued to the end of the window and 13 were already
stopped at its start. Onset error is undefined because there were no matches.
The four-second windows and the poor detector/tracker coverage limit what can
be inferred about long stops or about the differences between the engines.
The measured absence of false alarms accompanies complete misses on this subset.

| Stage p50 / p95, ms per frame | scene_05 | scene_06 |
| --- | ---: | ---: |
| Frame-quality assessment, detector and tracker | 29.65 / 48.56 | 32.37 / 60.81 |
| B4 observe | 0.239 / 0.583 | 0.701 / 1.155 |
| Experimental observe | 0.247 / 0.599 | 0.715 / 1.189 |

The vision timing starts after JPEG decoding. The per-arm timings cover
`observe` on the same in-memory observations, with alternating arm order.
They exclude UI, database and evidence writing.

## Failure cases and verification

- In scene_05, frame 88 yielded two matched boxes, one false positive and nine
  missed boxes. This scene had .125 identity recall across the window.
- In scene_06, frame 15 yielded three matched boxes, four false positives
  and three misses. The evening window accounted for 251 of 280 false
  positives on the two clips.
- Independent stopped labels were complete for the retained labelled
  observations. Both engines missed every occupancy target. The narrower
  distinction between misses from tracking coverage and policy gates was
  outside this run.

The scorer's matching and censoring edge cases passed, along with 48 targeted
tracker, intelligence and pipeline tests. [Machine-readable metrics and member hashes](v1-real-world-metrics.json)
