#!/usr/bin/env bash
# V2.1.1 — one-shot UVH-26 YOLOX-Nano pilot on an L40S 48GB instance.
#
# Owner-approved cloud training only; production inference stays local. Run from the
# repository root on the provisioned instance:
#
#   bash scripts/v2_1_1_run_pilot.sh
#
# Budget: $5 maximum at $1.18/h (≈4.2 h). The script refuses to start a phase if the
# elapsed-time projection would exceed the budget. No instance is provisioned here.
set -euo pipefail

HOURLY=1.18
BUDGET=5.00
MAX_SECONDS=14400          # 4 h hard elapsed guard (leaves ~0.2 h headroom)
TRAIN_IMAGES="${TRAIN_IMAGES:-1200}"
VAL_IMAGES="${VAL_IMAGES:-300}"
FINAL_EVAL="${FINAL_EVAL:-200}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-32}"
WORK="${WORK:-datasets/uvh26}"
START=$(date +%s)

log() { printf '\n[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
elapsed_hours() { python3 -c "print(($(date +%s)-$START)/3600)"; }
cost_so_far() { python3 -c "print(round(($(date +%s)-$START)/3600*$HOURLY,2))"; }
guard() {
  local now elapsed
  now=$(date +%s); elapsed=$((now-START))
  if [ "$elapsed" -gt "$MAX_SECONDS" ]; then
    echo "ABORT: elapsed ${elapsed}s exceeds the ${MAX_SECONDS}s budget guard." >&2
    echo "Artifacts so far are under YOLOX_outputs/ and artifacts/; stop and delete the instance." >&2
    exit 3
  fi
  echo "elapsed $(elapsed_hours)h, approx \$$(cost_so_far) of \$$BUDGET"
}

log "0/8 budget and host check"
guard
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA required for the pilot"
print("device", torch.cuda.get_device_name(0))
PY

log "1/8 isolated environment"
python3 -m venv .venv-pilot
# shellcheck disable=SC1091
source .venv-pilot/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install -r requirements-training-cu121.txt
python -m pip install -e . --no-deps
python -m pip install -e third_party/yolox --no-deps
python -c "import torch, torchvision, onnxruntime, pycocotools; print('deps OK')"

log "2/8 transfer init checkpoint"
mkdir -p artifacts/v1_3_1 artifacts/v1_3_2
if [ ! -f artifacts/v1_3_2/yolox_nano_4cls_init.pth ]; then
  if [ ! -f artifacts/v1_3_1/yolox_nano.pth ]; then
    curl -L --fail --max-time 300 -o artifacts/v1_3_1/yolox_nano.pth \
      https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth
  fi
  python scripts/v1_3_2_yolox.py transfer
fi
sha256sum artifacts/v1_3_2/yolox_nano_4cls_init.pth

log "3/8 dataset preparation (GPU instance disk only)"
guard
python scripts/v2_1_prepare_data.py --work-dir "$WORK" \
  --train-images "$TRAIN_IMAGES" --val-images "$VAL_IMAGES" --final-eval "$FINAL_EVAL"

log "4/8 one-epoch timing gate"
guard
T0=$(date +%s)
QORGAU_DATA_DIR="$WORK" QORGAU_MAX_EPOCH=1 python -m yolox.tools.train \
  -f training/yolox_exp/qorgau_uvh26_4cls.py -d 1 -b "$BATCH" --fp16 -o \
  -c artifacts/v1_3_2/yolox_nano_4cls_init.pth
EPOCH_SECONDS=$(( $(date +%s) - T0 ))
echo "measured one GPU epoch: ${EPOCH_SECONDS}s"
python scripts/v1_3_1_budget.py --epoch-seconds "$EPOCH_SECONDS" --epochs "$EPOCHS" \
  --hourly-rate "$HOURLY" --budget "$BUDGET" --hard-stop 5.00

log "5/8 full ${EPOCHS}-epoch training"
guard
QORGAU_DATA_DIR="$WORK" QORGAU_MAX_EPOCH="$EPOCHS" python -m yolox.tools.train \
  -f training/yolox_exp/qorgau_uvh26_4cls.py -d 1 -b "$BATCH" --fp16 -o \
  -c artifacts/v1_3_2/yolox_nano_4cls_init.pth
BEST="YOLOX_outputs/qorgau_uvh26_4cls/best_ckpt.pth"
test -f "$BEST" || { echo "missing $BEST"; exit 4; }
sha256sum "$BEST" YOLOX_outputs/qorgau_uvh26_4cls/last_epoch_ckpt.pth

log "6/8 ONNX export"
guard
python third_party/yolox/tools/export_onnx.py \
  -f training/yolox_exp/qorgau_uvh26_4cls.py -c "$BEST" \
  --output-name artifacts/v2_1_1/yolox_nano_uvh26.onnx --opset 17 --decode_in_inference --no-onnxsim
ls -lh artifacts/v2_1_1/yolox_nano_uvh26.onnx
sha256sum artifacts/v2_1_1/yolox_nano_uvh26.onnx

log "7/8 final evaluation (reserved 200 images, never trained on)"
guard
python scripts/v2_1_1_final_eval.py --work-dir "$WORK" \
  --finetuned artifacts/v2_1_1/yolox_nano_uvh26.onnx \
  --output artifacts/v2_1_1/final_metrics.json

log "8/8 package artifacts"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
tar -czf "artifacts/v2_1_1/pilot_${STAMP}.tar.gz" \
  "$BEST" YOLOX_outputs/qorgau_uvh26_4cls/last_epoch_ckpt.pth \
  artifacts/v2_1_1/yolox_nano_uvh26.onnx artifacts/v2_1_1/final_metrics.json \
  "$WORK/pilot_manifest.json" YOLOX_outputs/qorgau_uvh26_4cls/train_log.txt 2>/dev/null || true
sha256sum artifacts/v2_1_1/pilot_${STAMP}.tar.gz
echo "elapsed $(elapsed_hours)h; approx \$$(cost_so_far) at \$$HOURLY/h"
echo "Transfer artifacts/v2_1_1/* off the instance, then STOP/DELETE it immediately."
echo "Attribution: UVH-26 (IISc AIM), CC BY 4.0; cite arXiv:2511.02563; indicate resized/remapped labels."
