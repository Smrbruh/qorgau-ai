#!/usr/bin/env bash
# V2.1.1 — one-shot UVH-26 YOLOX-Nano pilot on an approved L40S 48GB instance.
# Run from the repository root on the provisioned instance. No instance is provisioned
# here; production inference stays local.
set -euo pipefail

HOURLY=1.18
BUDGET=5.00
TRANSFER_RESERVE=900          # 15 min to package/download artifacts
TRAIN_IMAGES="${TRAIN_IMAGES:-1200}"
VAL_IMAGES="${VAL_IMAGES:-300}"
FINAL_EVAL="${FINAL_EVAL:-200}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-32}"
WORK="${WORK:-datasets/uvh26}"
START=$(date +%s)
# Rental start must be the provisioning time (billing starts before this script).
RENTAL_START="${RENTAL_START_EPOCH:-$START}"
if [ "$RENTAL_START" = "$START" ]; then
  echo "WARNING: RENTAL_START_EPOCH not set; using script start. Export the provider" >&2
  echo "provisioning epoch for a true remaining-time guard." >&2
fi
DEADLINE=$((RENTAL_START + 15254 - TRANSFER_RESERVE))   # $5 / 1.18/h minus reserve

log() { printf '\n[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
remaining() { echo $((DEADLINE - $(date +%s))); }
cost_so_far() { python3 -c "print(round(($(date +%s)-$RENTAL_START)/3600*$HOURLY,2))"; }
guard() {
  local rem; rem=$(remaining)
  if [ "$rem" -le 300 ]; then
    echo "ABORT: only ${rem}s of budgeted rental time remain (transfer reserve kept)." >&2
    echo "Artifacts so far: YOLOX_outputs/, artifacts/. Stop and delete the instance." >&2
    exit 3
  fi
  echo "remaining $((rem / 60)) min; approx \$$(cost_so_far) of \$$BUDGET"
}
run_limited() {
  local rem; rem=$(remaining)
  if [ "$rem" -le 0 ]; then echo "ABORT: no time remaining" >&2; exit 3; fi
  timeout --signal=TERM "$rem" "$@"
}

log "0/9 host and repository checks"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -f .gitmodules ] && git submodule update --init --recursive
if [ ! -d third_party/yolox/yolox ]; then
  echo "ABORT: pinned YOLOX submodule missing after init" >&2
  exit 2
fi
mkdir -p artifacts/v1_3_1 artifacts/v1_3_2 artifacts/v2_1_1 YOLOX_outputs datasets
guard

log "1/9 isolated environment"
python3 -m venv .venv-pilot
# shellcheck disable=SC1091
source .venv-pilot/bin/activate
python -m pip install --upgrade pip wheel
run_limited python -m pip install -r requirements-training-cu121.txt
python -m pip install -e . --no-deps
python -m pip install -e third_party/yolox --no-deps

log "2/9 CUDA checks after dependency installation"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA required for the pilot"
print("device", torch.cuda.get_device_name(0))
PY
guard

log "3/9 transfer init checkpoint and provision baseline ONNX"
python scripts/download_models.py --model yolox_nano
if [ ! -f artifacts/v1_3_2/yolox_nano_4cls_init.pth ]; then
  if [ ! -f artifacts/v1_3_1/yolox_nano.pth ]; then
    curl -L --fail --max-time 300 -o artifacts/v1_3_1/yolox_nano.pth \
      https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth
  fi
  python scripts/v1_3_2_yolox.py transfer
fi
sha256sum artifacts/v1_3_2/yolox_nano_4cls_init.pth models/yolox_nano.onnx

log "4/9 dataset preparation (GPU instance disk only)"
guard
run_limited python scripts/v2_1_prepare_data.py --work-dir "$WORK" \
  --train-images "$TRAIN_IMAGES" --val-images "$VAL_IMAGES" --final-eval "$FINAL_EVAL"

log "5/9 one-epoch timing gate (isolated output namespace)"
guard
rm -rf YOLOX_outputs/qorgau_uvh26_timing
T0=$(date +%s)
QORGAU_DATA_DIR="$WORK" QORGAU_MAX_EPOCH=1 run_limited python -m yolox.tools.train \
  -f training/yolox_exp/qorgau_uvh26_4cls.py -d 1 -b "$BATCH" --fp16 -o \
  -c artifacts/v1_3_2/yolox_nano_4cls_init.pth -expn qorgau_uvh26_timing
EPOCH_SECONDS=$(( $(date +%s) - T0 ))
echo "measured one GPU epoch: ${EPOCH_SECONDS}s"
python scripts/v1_3_1_budget.py --epoch-seconds "$EPOCH_SECONDS" --epochs "$EPOCHS" \
  --hourly-rate "$HOURLY" --budget "$BUDGET" --hard-stop 5.00

log "6/9 full ${EPOCHS}-epoch training (clean checkpoint namespace)"
guard
# Timing outputs cannot promote into the real run: separate -expn above + clean dir.
rm -rf YOLOX_outputs/qorgau_uvh26_4cls
QORGAU_DATA_DIR="$WORK" QORGAU_MAX_EPOCH="$EPOCHS" run_limited python -m yolox.tools.train \
  -f training/yolox_exp/qorgau_uvh26_4cls.py -d 1 -b "$BATCH" --fp16 -o \
  -c artifacts/v1_3_2/yolox_nano_4cls_init.pth
BEST="YOLOX_outputs/qorgau_uvh26_4cls/best_ckpt.pth"
test -f "$BEST" || { echo "ABORT: missing $BEST" >&2; exit 4; }
sha256sum "$BEST" YOLOX_outputs/qorgau_uvh26_4cls/last_epoch_ckpt.pth

log "7/9 ONNX export and PyTorch/ONNX parity"
guard
run_limited python third_party/yolox/tools/export_onnx.py \
  -f training/yolox_exp/qorgau_uvh26_4cls.py -c "$BEST" \
  --output-name artifacts/v2_1_1/yolox_nano_uvh26.onnx --opset 17 \
  --decode_in_inference --no-onnxsim
python scripts/v2_1_1_verify_parity.py --checkpoint "$BEST" \
  --onnx artifacts/v2_1_1/yolox_nano_uvh26.onnx \
  --output artifacts/v2_1_1/onnx_parity.json

log "8/9 final evaluation (reserved 200 images, never trained on)"
guard
run_limited python scripts/v2_1_1_final_eval.py --work-dir "$WORK" \
  --finetuned artifacts/v2_1_1/yolox_nano_uvh26.onnx \
  --output artifacts/v2_1_1/final_metrics.json

log "9/9 package artifacts (fail on any error)"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
tar -czf "artifacts/v2_1_1/pilot_${STAMP}.tar.gz" \
  "$BEST" YOLOX_outputs/qorgau_uvh26_4cls/last_epoch_ckpt.pth \
  artifacts/v2_1_1/yolox_nano_uvh26.onnx artifacts/v2_1_1/final_metrics.json \
  artifacts/v2_1_1/onnx_parity.json "$WORK/pilot_manifest.json"
sha256sum artifacts/v2_1_1/pilot_${STAMP}.tar.gz > artifacts/v2_1_1/SHA256SUMS
echo "elapsed $(python3 -c "print(round(($(date +%s)-$RENTAL_START)/3600,2))")h; approx \$$(cost_so_far)"
echo "Transfer artifacts/v2_1_1/* off the instance, then STOP/DELETE it immediately."
echo "Attribution: UVH-26 (IISc AIM), CC BY 4.0; cite arXiv:2511.02563; disclose resizing/remapping."
