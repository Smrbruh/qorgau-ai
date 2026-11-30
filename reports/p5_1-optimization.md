# P5.1 vision optimization

Windows 11 Intel N100, Balanced plan, ONNX Runtime 1.32, four inference threads.
Paired P5/optimized runs used the same 240-frame 1080p clip window, polygon and
Edge. FPS samples started at frames 20–22 and ended at frames 238–240.
Order was P5 → optimized → optimized → P5 with eight-second gaps. CPU temperature
was unavailable. [P5 input and setup](../docs/control-center.md)

| Application measurement | P5 | Optimized |
| --- | ---: | ---: |
| FPS by run | 11.23, 10.45 | 14.06, 18.26 |
| Median FPS | 10.84 | **16.16 (+49%)** |
| Peak working set, MiB | 189.0–189.3 | 187.6–188.7 |
| Status API p95, ms | 31–32 | 16–32 |
| Median quality stage, ms | 4.11 | 1.28 |

Preview rendered 88–110 of 240 frames including the final frame. All frames still
reached inference and AST-VDE. All four runs matched 728 track rows, 240 timeline
rows and one event after removing run IDs and review metadata. Restart checks passed.

| Experiment | Result |
| --- | --- |
| Night, eight manually boxed vehicles | TP/FP/FN at IoU ≥0.5: plain 5/1/3, gamma 5/3/3, CLAHE and auto 6/0/2. CLAHE took 179 ms median versus 24 ms plain, including detection. |
| Glare | Highlight compression matched plain on the three headlight frames. |
| Distant daytime ROI, 19 boxes | Full frame 6/0/13, ROI 13/2/6 inside the scored window. |
| Camera motion | Peak fitted shift 8.28 px at 800 px width on the night pan versus 0.51 px at 640 px on the fixed view. |
| CPU runtimes | ONNX Runtime 16.89/21.48 ms p50/p95 versus OpenVINO 72.11/86.82 ms at FP32, 30 calls each. Disabling ORT spinning also reduced throughput. |
| Sampling | Fixed/adaptive skipped 120/6 frames. Video times stayed monotonic. Event start moved from 1.600 s to 1.733/1.667 s. |

Experimental settings stay disabled. Field accuracy remains blocked. The official
Megvii ONNX matched the existing digest. [Checkpoint rebuild investigation](../docs/model-selection.md#official-onnx-and-checkpoint-export)

Ruff and doctor passed. Tests passed in the targeted run (26) and final regression
(254, including real-model tests). The full suite emitted one dependency warning.

## Reproduce

Use the P5 browser command in both checkouts with fresh output directories and
the same absolute parking clip path. Point `PYTHONPATH` at each checkout's `src`
and put the verified weights in both `models` directories. The browser writes
`result.json` and per-run `metrics.json`.

```powershell
python benchmarks/vision_p51.py --day data/raw/gothenburg.ogv --night artifacts/p5/night.webm
```

Use `--parking <clip> --zones <run>/zones.yaml` for sampling. For the runtime
comparison, install `openvino==2026.4.1` with `--no-deps --target` outside the
app, add that directory to `PYTHONPATH`, and append `--openvino`.
The annotation JSON pins both clips. These twelve frames give scoped diagnostic
box checks. [Day recording](https://commons.wikimedia.org/wiki/File:Changing_lanes_in_Gothenburg_ubt.ogv) · [Night recording](https://commons.wikimedia.org/wiki/File:Cars_Passing_by_at_Night.webm)
