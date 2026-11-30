"""Measure equivalent neighbor-query modes on the same dense and spread frames."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from qorgau.intelligence.geometry import Point
from qorgau.intelligence.queue import Neighbor, NeighborIndex


def sweep() -> dict:
    rng = np.random.default_rng(4111)
    variants = {"grid": 0, "hybrid_16": 16, "hybrid_32": 32, "linear": 10000}
    original_cutoff = NeighborIndex.grid_min_tracks
    out = {}
    try:
        for label, width in (("dense", 440), ("spread", 1200)):
            out[label] = {}
            for size in (10, 16, 32, 50, 100, 200):
                samples: dict = {name: [] for name in variants}
                for sample in range(24):
                    neighbors = [
                        Neighbor(i, Point(*point), 0.0, True)
                        for i, point in enumerate(rng.uniform(0, width, (size, 2)))
                    ]
                    by_mode = list(variants.items())
                    reference = None
                    for name, minimum in by_mode if sample % 2 == 0 else by_mode[::-1]:
                        NeighborIndex.grid_min_tracks = minimum
                        start = time.perf_counter_ns()
                        index = NeighborIndex(neighbors)
                        rows = [
                            index.collect(row.point, row.track_id, 150, (1.0, 0.0))
                            for row in neighbors
                        ]
                        samples[name].append((time.perf_counter_ns() - start) / 1e6)
                        signature = [
                            sorted(row, key=lambda value: value[0].track_id) for row in rows
                        ]
                        if reference is None:
                            reference = signature
                        elif signature != reference:
                            raise RuntimeError("neighbor lookup modes disagree")
                out[label][size] = {
                    name: np.quantile(values, (0.5, 0.95)).round(5).tolist()
                    for name, values in samples.items()
                }
    finally:
        NeighborIndex.grid_min_tracks = original_cutoff
    return {"seed": 4111, "samples_per_cell": 24, "units": "query-all ms, p50/p95", "results": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(sweep(), indent=2) + "\n", encoding="utf-8")
