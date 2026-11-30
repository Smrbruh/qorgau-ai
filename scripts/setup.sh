#!/usr/bin/env bash
# QORGAU AI - Linux (and macOS) setup
#
#   bash scripts/setup.sh            # install package + dev tools
#   bash scripts/setup.sh --models   # also download verified weights
#
# Creates a Python 3.11 virtual environment, installs the package in editable
# mode, optionally downloads weights and finishes with the environment audit.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
echo "==> repository: $REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3.11}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "error: $PYTHON_BIN not found. Install Python 3.11 or set PYTHON_BIN." >&2
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "==> creating .venv with $PYTHON_BIN"
  "$PYTHON_BIN" -m venv .venv
else
  echo "==> reusing existing .venv"
fi

echo "==> installing dependencies (editable install + dev tools)"
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"

if [ "${1:-}" = "--models" ]; then
  echo "==> downloading verified model weights"
  .venv/bin/python scripts/download_models.py --model yolox_nano
fi

echo "==> environment audit"
.venv/bin/python scripts/doctor.py

cat <<'EOF'

Done. Activate the environment with:
    source .venv/bin/activate
Then run:
    python -m qorgau --help
EOF
