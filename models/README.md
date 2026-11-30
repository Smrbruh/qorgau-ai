# Models

Weights are **not** committed to this repository and are never downloaded by the
runtime. `models/manifest.json` is the single source of truth for what the code
loads, where it came from, its license and its SHA-256.

## Current model

| Field | Value |
| --- | --- |
| Name | `yolox_nano` |
| Version | `0.1.1rc0` (weights tag of Megvii's YOLOX release; repository release 0.3.0 is the latest) |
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
* This specific ONNX artifact is hosted on Hugging Face
  (`hr16/yolox-onnx`, Apache-2.0) and is a re-upload of the export produced by
  Megvii's `tools/export_onnx.py`; Megvii does not host a pre-built ONNX binary
  for YOLOX-Nano.
* No upstream checksum is published for the ONNX file. The manifest therefore
  records the SHA-256 **observed by this project** on 2026-11-30. That protects
  against corruption and silent replacement of the pinned copy; it does not prove
  the export is bit-identical to Megvii's `.pth` weights. This residual risk is
  tracked as R3 in `docs/threat-model.md`.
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
