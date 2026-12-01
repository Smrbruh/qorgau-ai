#!/usr/bin/env bash
# QORGAU-Vision-Nano GPU setup for an NVIDIA Brev instance (Ubuntu 22.04, CUDA 12.1).
# Does not download datasets. Requires an approved experiment budget.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/Smrbruh/qorgau-ai.git}"
BRANCH="${BRANCH:-research/v1-3-training-foundation}"
WORKDIR="${WORKDIR:-$HOME/qorgau}"

echo "[1/5] workspace"
mkdir -p "$WORKDIR"
if [[ ! -d "$WORKDIR/.git" ]]; then
  git clone --branch "$BRANCH" "$REPO_URL" "$WORKDIR"
fi
cd "$WORKDIR"

echo "[2/5] python env"
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip wheel
.venv/bin/python -m pip install -r requirements-training-cu121.txt

echo "[3/5] sanity"
nvidia-smi
.venv/bin/python - <<'PY'
import torch, torchvision
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available; check the Brev instance and driver")
PY

echo "[4/5] data placeholder"
mkdir -p datasets artifacts/v1_3_train
cat <<'NOTE'
Data is intentionally NOT downloaded here. Transfer a prepared dataset manifest
(dataset_manifest.json + labels; images may stay on a mounted volume) and run:

  .venv/bin/python scripts/v1_3_train.py \
      --manifest datasets/vehicles/dataset_manifest.json \
      --epochs 20 --batch 16 --amp --device cuda --workers 8 \
      --resume auto --patience 5 \
      --export artifacts/v1_3_train/vision_nano.onnx

Only use datasets whose license allows your intended use
(docs/v1_3-dataset-inventory.md). Keep raw data and weights out of Git.
NOTE

echo "[5/5] smoke"
.venv/bin/python scripts/v1_3_train.py --synthetic-smoke --smoke --epochs 1 \
    --batch 4 --device cuda --amp --export artifacts/v1_3_train/smoke.onnx
echo "OK: environment ready; nothing was uploaded."
