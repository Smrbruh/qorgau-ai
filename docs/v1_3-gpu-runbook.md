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

## 5. V1.3.1 GPU pilot (audited plan)

**Primary experiment:** four-class fine-tune of the official YOLOX-Nano (Apache-2.0),
initialised from `yolox_nano.pth`. **Fallback:** QORGAU-Vision-Nano stride-16/w64
(fresh head) if YOLOX integration blocks progress. See
`docs/decisions/0009-detector-architecture.md` and
`docs/v1_3_1-training-config.md`.

### Step 0 — no-cost pre-flight

```bash
# Local: the budget gate must pass before provisioning anything.
python scripts/v1_3_1_budget.py --epoch-seconds <measured_gpu_epoch_s> \
  --epochs 20 --hourly-rate <rate> --budget 3.00 --hard-stop 7.00
```

If `<measured_gpu_epoch_s>` is unknown, run the one-epoch GPU smoke first (step 2)
and re-run the gate. No instance may run without a passing gate.

### Step 1 — provision (owner approval, once)

```bash
brev create qorgau-v1-3-1-pilot --type g6.xlarge,g5.xlarge --min-disk 100 \
  --startup-script @scripts/v1_3_brev_setup.sh
brev shell qorgau-v1-3-1-pilot
```

Budget rule: L4/A10G only, no multi-GPU, no >$7 without written owner approval.
Record `date -u`, instance type and hourly rate in the report.

### Step 2 — measure one GPU epoch, then gate

```bash
cd ~/qorgau
# YOLOX (primary)
git clone --depth 1 --branch v0.3.0 https://github.com/Megvii-BaseDetection/YOLOX.git third_party/yolox
python -m pip install -r third_party/yolox/requirements.txt
python -m pip install -e third_party/yolox
# Prepare a 4-class YOLOX exp and dataset from the audited manifest (do not download
# non-commercial data). One epoch only:
python -m yolox.tools.train -f <exp.py> -d 1 -b 16 --fp16 -o \
  -c artifacts/v1_3_1/yolox_nano.pth --epochs 1
# Record seconds/epoch, then gate:
python scripts/v1_3_1_budget.py --epoch-seconds <epoch_s> --epochs 20 \
  --hourly-rate <rate> --budget 3.00
```

### Step 3 — run and persist checkpoints

```bash
python -m yolox.tools.train -f <exp.py> -d 1 -b 16 --fp16 -o \
  -c artifacts/v1_3_1/yolox_nano.pth --epochs 20
sha256sum YOLOX_outputs/<exp>/last_epoch_ckpt.pth YOLOX_outputs/<exp>/best_ckpt.pth
```

Checkpoint rules: keep `last` and `best`; model selection uses held-out detection
mAP50/mAP50-95 (`src/qorgau/training/metrics.py`), never training loss. Copy the two
checkpoints and the metrics JSON off-instance before deletion.

Fallback fresh-head run (checkpoint/resume already verified on CPU):

```bash
python scripts/v1_3_train.py --manifest datasets/vehicles/dataset_manifest.json \
  --epochs 20 --batch 16 --amp --device cuda --workers 8 --stride 16 \
  --resume auto --patience 5 --export artifacts/v1_3_train/vision_nano.onnx
sha256sum artifacts/v1_3_train/last.pt artifacts/v1_3_train/best.pt
```

Resume check (must start at epoch N and restore best mAP):

```bash
python scripts/v1_3_train.py ... --resume auto --epochs 21
```

### Step 4 — stop and report

```bash
brev stop qorgau-v1-3-1-pilot
# after copying artifacts:
brev delete qorgau-v1-3-1-pilot
```

Report: measured epoch seconds, total instance hours, actual cost, mAP50/mAP50-95,
precision/recall, size-stratified recall, checkpoint hashes and any stop-rule trigger.
Accuracy claims require a physical-scene-disjoint annotated evaluation set; generic
Open Images plans are image-level only.

## 7. V1.3.2 official YOLOX execution plan

Pinned upstream: `third_party/yolox` submodule at YOLOX `0.3.0`, commit
`419778480ab6ec0590e5d3831b3afb3b46ab2aa3` (Apache-2.0). The 4-class experiment is
`training/yolox_exp/qorgau_nano_4cls.py`. GPU readiness: **PARTIAL** — integration,
CPU smoke and export verified locally; no GPU and no independent traffic-camera
validation set exist.

```bash
# 0. Local, no cost: prepare the re-headed init checkpoint and verify transfer.
python scripts/v1_3_2_yolox.py transfer
python scripts/v1_3_2_yolox.py smoke          # CPU loss step, reload, export, parity
python scripts/v1_3_1_budget.py --epoch-seconds 999 --epochs 1 --hourly-rate 0.85 \
  --budget 3.00                                  # placeholder until the GPU epoch is measured

# 1. Provision only after owner approval and hackathon-compliance confirmation.
brev create qorgau-v1-3-2-yolox --type g6.xlarge,g5.xlarge --min-disk 100 \
  --startup-script @scripts/v1_3_brev_setup.sh
brev shell qorgau-v1-3-2-yolox
cd ~/qorgau

# 2. Isolated training environment + pinned upstream.
python3.11 -m venv .venv-yolox
.venv-yolox/bin/pip install --upgrade pip wheel
.venv-yolox/bin/pip install -r requirements-training-cu121.txt
.venv-yolox/bin/pip install -e third_party/yolox --no-deps
nvidia-smi

# 3. Dataset (must be legally usable; Open Images is a supplement only).
python scripts/v1_3_2_prepare_yolox.py --manifest <dataset_manifest.json> \
  --output datasets/vehicles_yolox
export QORGAU_DATA_DIR=datasets/vehicles_yolox
# Expected: datasets/vehicles_yolox/annotations_{train,val}.json + coco_report.json

# 4. Measure exactly one GPU epoch, then gate.
.venv-yolox/bin/python -m yolox.tools.train -f training/yolox_exp/qorgau_nano_4cls.py \
  -d 1 -b 16 --fp16 -o -c artifacts/v1_3_2/yolox_nano_4cls_init.pth --epochs 1
python scripts/v1_3_1_budget.py --epoch-seconds <measured> --epochs 20 \
  --hourly-rate <rate> --budget 3.00
# REFUSED output means: stop and report; do not continue.

# 5. Full run (20 epochs, early stopping handled by the trainer's best checkpoint).
.venv-yolox/bin/python -m yolox.tools.train -f training/yolox_exp/qorgau_nano_4cls.py \
  -d 1 -b 16 --fp16 -o -c artifacts/v1_3_2/yolox_nano_4cls_init.pth --epochs 20
sha256sum YOLOX_outputs/qorgau_nano_4cls/best_ckpt.pth \
          YOLOX_outputs/qorgau_nano_4cls/last_epoch_ckpt.pth

# 6. Export (the export graph includes YOLOX's decoded output).
.venv-yolox/bin/python third_party/yolox/tools/export_onnx.py \
  -f training/yolox_exp/qorgau_nano_4cls.py \
  -c YOLOX_outputs/qorgau_nano_4cls/best_ckpt.pth \
  --output-name artifacts/v1_3_2/yolox_nano_4cls.onnx --opset 17
# Parity/contract check on the CPU box: run scripts/v1_3_2_yolox.py smoke before
# training, and keep the ONNX hash in the report; do not trust an unverified export.

# 7. Download artifacts (from the local machine; address from `brev ls`).
#    scp <user>@<host>:~/qorgau/artifacts/v1_3_2/yolox_nano_4cls.onnx .
#    scp <user>@<host>:~/qorgau/YOLOX_outputs/qorgau_nano_4cls/best_ckpt.pth .
#    scp <user>@<host>:~/qorgau/YOLOX_outputs/qorgau_nano_4cls/*.json .

# 8. Stop billing immediately; delete after copying artifacts.
brev stop qorgau-v1-3-2-yolox
brev delete qorgau-v1-3-2-yolox
```

Stop rules: budget gate refuses; validation mAP stays 0 after 2 epochs; checkpoint
cannot resume; dataset license/scene isolation unverifiable; any security control
bypass. Record instance type, hourly rate, start/stop time, measured epoch seconds and
actual cost in the report. Accuracy requires the independent traffic-camera
evaluation set, which is currently BLOCKED (`docs/v1_3_2-data-readiness.md`).

## 8. Reproduction on CPU (this repository)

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
