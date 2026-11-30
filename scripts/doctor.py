#!/usr/bin/env python
"""Thin wrapper around ``python -m qorgau doctor`` for discoverability.

Exists so operators can run ``python scripts/doctor.py --json`` from a fresh
clone without remembering the module invocation. All logic lives in
``qorgau.cli``.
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
    raise SystemExit(main(["doctor", *sys.argv[1:]]))
