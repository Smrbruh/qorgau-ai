#!/usr/bin/env python
"""Evaluation entry point (shim around ``python -m qorgau benchmark-intelligence``).

Kept because CI and the reports refer to it. All logic lives in
``qorgau.intelligence.evaluation``.

    python benchmarks/evaluate_intelligence.py --output-dir artifacts/evaluation
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from qorgau.cli import main
except ModuleNotFoundError:  # pragma: no cover - fresh clone
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from qorgau.cli import main  # type: ignore[no-redef]

if __name__ == "__main__":
    argv = list(sys.argv[1:])
    if "--output-dir" in argv:
        index = argv.index("--output-dir")
        argv[index] = "--output"
    raise SystemExit(main(["benchmark-intelligence", *argv]))
