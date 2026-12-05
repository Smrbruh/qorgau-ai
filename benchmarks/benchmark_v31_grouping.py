"""Measure metadata grouping capacity with synthetic 64-bit hashes."""

from __future__ import annotations

import argparse
import json
import random
import time

from qorgau.research.data import _components
from qorgau.vision.metrics import read_process_ram_mb


def measure(rows: int, seed: int, *, shared_band: bool) -> dict:
    rng = random.Random(seed)
    hashes = [
        (rng.getrandbits(52) << 12) if shared_band else rng.getrandbits(64) for _ in range(rows)
    ]
    examples = [
        {
            "dataset": "synthetic",
            "scene": str(i),
            "camera": None,
            "sequence": None,
            "sha256": str(i),
            "dhash": f"{value:016x}",
        }
        for i, value in enumerate(hashes)
    ]
    diagnostics: dict = {}
    started = time.perf_counter()
    groups = _components(examples, 4, diagnostics)
    return {
        "rows": rows,
        "groups": len(groups),
        "seed": seed,
        "shared_band": shared_band,
        "seconds": time.perf_counter() - started,
        "peak_process_rss_mib": read_process_ram_mb(peak=True),
        **diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    workloads = [measure(args.rows, args.seed, shared_band=shared) for shared in (False, True)]
    print(json.dumps({"synthetic": True, "workloads": workloads}, indent=2))


if __name__ == "__main__":
    main()
