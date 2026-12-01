# V1.3 GPU runbook (NVIDIA Brev)

Status: **prepared, not executed.** No paid GPU instance was provisioned. Cloud
training also requires confirming that the hackathon rules allow external compute;
that confirmation is the owner's decision.

## 1. Local CPU smoke (performed)

```bash
python scripts/v1_3_train.py --synthetic-smoke --smoke --epochs 1 \
  --batch 2 --device cpu --export artifacts/v1_3_smoke/vision_nano.onnx
```

Measured on the Intel N100: **1.09 s/epoch for 5 images** (batch 2, 416×416,
MobileNetV3-Small + head, CPU), ONNX export `1×3×416×416 → 1×9×26×26`, numerical
parity max abs diff **4.29e-06**. A synthetic 6-image smoke is not a real epoch; it
only validates the loop, checkpointing and export path.

## 2. Exact Brev commands (owner approval required)

Install the CLI ([Brev CLI docs](https://docs.nvidia.com/brev/cli/cli-overview)):

```bash
brew install brevdev/homebrew-brev/brev        # macOS
# Linux/WSL:
curl -fsSL https://raw.githubusercontent.com/brevdev/brev-cli/main/bin/install-latest.sh | bash
brev login
```

Dry-run first (no cost):

```bash
brev create qorgau-vision-nano --type g6.xlarge --min-disk 100 --dry-run
```

Create the cheapest suitable instance (L4 24 GB, ~$0.80–1.00/h depending on region):

```bash
brev create qorgau-vision-nano \
  --type g6.xlarge,g5.xlarge \
  --min-disk 100 \
  --startup-script @scripts/v1_3_brev_setup.sh
```

A10G fallback (`g5.xlarge`) is requested only if the L4 type is unavailable. The
startup script clones `research/v1-3-training-foundation`, installs pinned CUDA 12.1
wheels, checks `nvidia-smi`, and runs a GPU smoke; it does **not** download data.

Connect and run:

```bash
brev shell qorgau-vision-nano
cd ~/qorgau
.venv/bin/python scripts/v1_3_train.py \
  --manifest datasets/vehicles/dataset_manifest.json \
  --epochs 20 --batch 16 --amp --device cuda --workers 8 \
  --resume auto --patience 5 \
  --export artifacts/v1_3_train/vision_nano.onnx
```

Stop/delete immediately after the run to stop billing:

```bash
brev stop qorgau-vision-nano
brev delete qorgau-vision-nano      # only after copying artifacts out
```

## 3. Experiment plan and budget

First experiment (target **$3–5**, hard stop **$7** with owner approval):

| Item | Value |
| --- | --- |
| GPU | L4 24 GB (`g6.xlarge`) or A10G |
| Data | Open Images vehicle subset, commercial-safe license gate; 5–15k images |
| Recipe | fine-tune MobileNetV3-Small head, 416 px, batch 16, AMP, 20 epochs, early stop |
| Evaluation | held-out physical scenes from the same manifest; never trained on |
| Checkpoints | `last.pt` + `best.pt`, resume supported |

Cost is **projected, not measured on GPU**:

```
cost = hourly_rate × (startup_minutes + epochs × gpu_epoch_seconds × (1+eval_overhead)) / 3600
```

With the measured CPU epoch as a sanity floor (1.09 s for 5 images ≈ 0.22 s/image),
a 10k-image epoch is ≥36 min on this CPU. A GPU is expected to be 20–50× faster on
this workload, i.e. roughly 45–110 s/epoch. Projection at $0.85/h:

| GPU s/epoch | 20 epochs | Est. cost incl. 10 min startup |
| --- | --- | --- |
| 45 | 15 min | ≈ $0.35 |
| 90 | 30 min | ≈ $0.57 |
| 180 | 60 min | ≈ $1.00 |

Therefore the first experiment should cost **well under $3** unless startup or data
preparation dominates. The $3–5 budget allows 4–8 such runs for ablations. **These are
projections; replace them with the measured GPU epoch duration before spending.**

## 4. Compliance and safety gates

* Confirm hackathon rules permit external GPU compute (owner sign-off).
* Only datasets whose license permits the intended use; the converter refuses
  non-commercial manifests unless `--research-only`.
* No raw data, weights or credentials in Git; `.gitignore` covers them.
* No automatic provisioning: a human creates and deletes the instance.
* Log the instance type, hourly rate, start/stop time and measured epoch time in
  `reports/v1_3-training-foundation.md`.
* If the instance exceeds the agreed budget, stop it and report; do not continue.

## 5. Reproduction on CPU (this repository)

The training entry point is backend-agnostic (`--device cpu|cuda`), checkpointing and
early stopping work identically. Data preparation:

```bash
python scripts/v1_3_dataset.py prepare \
  --coco annotations/instances.json --images images \
  --out datasets/vehicles --name openimages-vehicles \
  --license "CC BY 4.0 annotations" --commercial-use \
  --source-url https://storage.googleapis.com/openimages/web/index.html \
  --scene-regex "^([^/]+)/"
```
