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

The UVH-26 fine-tuning exports use the fixed contracts below. Obtain a compatible
file through separately authorized provisioning. The public downloader does not
provide these weights.

| Profile | Required path | Input | Output | Size |
| --- | --- | ---: | ---: | ---: |
| Performance | `models/profiles/v2_2_416.onnx` | 416 × 416 | `1 × 3549 × 9` | 3.58 MiB |
| Balanced | `models/profiles/v2_2_640.onnx` | 640 × 640 | `1 × 8400 × 9` | 3.69 MiB |
| Precision | `models/profiles/v2_3_768.onnx` | 768 × 768 | `1 × 12096 × 9` | 3.78 MiB |

Each learned model uses BGR float32 input in 0–255, static NCHW and top-left
letterboxing padded to 114. The decoded head returns cx/cy/w/h in model pixels,
objectness and four class probabilities. The decoder uses objectness × class
probability, per-class NMS and inverse letterboxing. Learned classes
car/motorcycle/bus/truck map to runtime IDs 2/3/5/7. Both Legacy and learned
profiles use ONNX Runtime CPU. The Legacy raw head follows a separate decode path.

Check the provisioned file against the full SHA-256 digest in the manifest.
The runtime checks the same pin when loading the model.

```powershell
Get-FileHash models/profiles/v2_2_416.onnx -Algorithm SHA256
```

For the Control Center, set `QORGAU_PROFILE=performance` and restart. For
standalone CLI runs, pass `--config configs/profiles/performance.yaml`.
An explicit `QORGAU_CONFIG_PATH` overrides server profile selection. Set the
profile to `legacy` or unset it and restart to restore the default.

Learned exports remain outside Git while redistribution rights are under review.
[Model manifest](manifest.json) · [Runbook](../docs/demo-runbook.md#optional-performance-profile) · [Research record](../docs/competition-research.md)
