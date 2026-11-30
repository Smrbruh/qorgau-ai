#!/usr/bin/env bash
# Start the QORGAU AI control center on Linux/macOS.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

python_bin="${PYTHON:-python3}"
if [[ ! -x ".venv/bin/python" ]]; then
  echo "Creating virtual environment..."
  "$python_bin" -m venv .venv
fi
.venv/bin/python -m pip install --quiet --disable-pip-version-check -e ".[api]"

if [[ ! -f "frontend/dist/index.html" ]]; then
  echo "Frontend bundle missing; build with: cd frontend && npm install && npm run build"
fi

exec .venv/bin/python -m qorgau serve --host 127.0.0.1 --port 8080
