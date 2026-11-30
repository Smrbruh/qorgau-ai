#!/usr/bin/env python
"""Benchmark entry point (shim around ``python -m qorgau benchmark``).

Kept as a separate script because CI and the reports refer to it, and because it
is convenient to run from a checkout. All measurement logic lives in
``qorgau.benchmark`` so there is exactly one implementation.

Usage:
    python benchmarks/benchmark_vision.py --source data/raw/clip.mp4 \
        --frames 300 --warmup 30 --output artifacts/benchmark.json
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from qorgau.cli import main
except ModuleNotFoundError:  # pragma: no cover - fresh clone path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from qorgau.cli import main  # type: ignore[no-redef]

if __name__ == "__main__":
    raise SystemExit(main(["benchmark", *sys.argv[1:]]))
