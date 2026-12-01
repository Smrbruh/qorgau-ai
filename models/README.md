# Models

Weights are **not** committed to this repository and are never downloaded by the
runtime. `models/manifest.json` is the single source of truth for what the code
loads, where it came from, its license and its SHA-256.

## Current model

| Field | Value |
| --- | --- |
| Name | `yolox_nano` |
| Version | `0.1.1rc0` (Megvii's YOLOX release weights tag) |
| File | `models/yolox_nano.onnx` (ONNX, 3,659,407 bytes) |
| SHA-256 | `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d` |
| Backend | ONNX Runtime, `CPUExecutionProvider` |
| Input | `1 x 3 x 416 x 416` NCHW RGB, 0..255 (no mean/std normalisation) |
| Output | `1 x 3549 x 85` raw YOLOX head (`tx,ty,tw,th,obj,cls...`) |
| Classes | COCO 80; this project uses `car`, `motorcycle`, `bus`, `truck` |
| License | Apache-2.0 (code and weights, Megvii-BaseDetection/YOLOX) |

## Acquiring the weights

```bash
python scripts/download_models.py --list
python scripts/download_models.py --model yolox_nano
```

The script downloads to a temporary file, verifies the manifest SHA-256, and only
then performs an atomic `os.replace` into `models/`. A corrupted download is
discarded and nothing is installed. Re-downloading requires `--force`.

## License and provenance

* Code and model weights: Apache-2.0, Copyright Megvii Inc. See
  `THIRD_PARTY_NOTICES.md`.
* The manifest points to the official Megvii ONNX asset. P6 downloaded it into a
  fresh directory and verified its byte length and SHA-256. [Upstream release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)
* The manifest's SHA-256 was measured by this project. It pins the distributed
  ONNX bytes. Rebuilding an equivalent export from the upstream checkpoint is
  a separate provenance check. See [model selection](../docs/model-selection.md).
* If a provenance-hardened build is required, export the ONNX yourself from
  `yolox_nano.pth` (see `docs/model-selection.md`) and update the manifest with
  the new checksum.

## Adding a model

1. Verify the license of the **weights** separately from the source code.
2. Record the pinned URL, expected SHA-256, input size and class mapping in
   `models/manifest.json`.
3. Add a class-mapping note if the model is not COCO-80.
4. Only then teach the detector to load it (one detector implementation per
   model family; no silent fallbacks).

## V2.4 learned profiles

Three research profiles are now registered in `models/manifest.json`; weights are
git-ignored and were produced by the UVH-26 experiments:

| Profile | Manifest name | Input | Output | SHA-256 |
| --- | --- | --- | --- | --- |
| performance | `qorgau_v2_2_416` | 416 | 1?3549?9 | `6fa7b4d2…4e85` |
| balanced | `qorgau_v2_2_640` | 640 | 1?8400?9 | `d8ad08b0…6360` |
| precision | `qorgau_v2_3_768` | 768 | 1?12096?9 | `d18861c1…96c2` |

Select with `QORGAU_PROFILE=performance` (Control Center) or `--config
configs/profiles/performance.yaml` (CLI). Unset or `legacy` restores the production
`yolox_nano` model. These weights are **research-use only** until UVH-26 underlying
image rights and weight redistribution are confirmed. See
`docs/model-selection.md` and `reports/v2_4-competition-readiness.md`.
