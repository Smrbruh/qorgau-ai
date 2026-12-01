"""V2.4 edge benchmark: legacy detector vs V2.2/V2.3 profiles.

Runs the real VisionPipeline (decode + preprocess + inference + postprocess +
ByteTrack) on the authorized local demonstration clip. Model loading is measured
separately. Profiles are alternated between rounds to spread thermal/measurement
bias. This is application FPS, not inference-only FPS.

    python scripts/v2_4_benchmark_profiles.py --frames 120 --rounds 3
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from qorgau.config import load_config
from qorgau.vision.pipeline import VisionPipeline

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "legacy": None,
    "performance": ROOT / "configs" / "profiles" / "performance.yaml",
    "balanced": ROOT / "configs" / "profiles" / "balanced.yaml",
    "precision": ROOT / "configs" / "profiles" / "precision.yaml",
}
PIPELINE_OVERRIDES = {
    "pipeline": {
        "preview": False,
        "output_video": None,
        "tracks_output": None,
        "metrics_output": None,
        "events_output": None,
        "evidence_dir": None,
        "zones_path": None,
        "write_timeline": False,
    },
    "intelligence": {
        "zones_path": None,
        "policy_path": None,
        "events_output": None,
        "evidence_dir": None,
    },
}


def run_once(name: str, path: Path | None, video: str, frames: int) -> dict:
    config = load_config(path, overrides=PIPELINE_OVERRIDES)
    started = time.perf_counter()
    pipeline = VisionPipeline.from_config(config, video)
    load_ms = (time.perf_counter() - started) * 1000.0
    try:
        result = pipeline.run(max_frames=frames, warmup_frames=5)
    finally:
        pipeline.close()
    return {
        "profile": name,
        "model": config.model.name,
        "input_size": list(config.model.input_size),
        "architecture": config.model.architecture,
        "load_ms": round(load_ms, 2),
        "metrics": result.metrics.to_dict(),
    }


def median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=str(ROOT / "data/raw/gothenburg.ogv"))
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", default=str(ROOT / "reports/v2_4-edge-benchmark.json"))
    args = parser.parse_args(argv)
    orders = [list(PROFILES)] + [list(reversed(PROFILES))]
    runs: list[dict] = []
    for round_index in range(args.rounds):
        order = orders[round_index % 2]
        for name in order:
            record = run_once(name, PROFILES[name], args.video, args.frames)
            record["round"] = round_index + 1
            runs.append(record)
            metrics = record["metrics"]
            print(
                f"round {round_index + 1} {name:11s} load={record['load_ms']:7.1f} ms "
                f"app_fps={metrics['processed_fps']:.2f} "
                f"ram={metrics['ram_rss_mb']} MB"
            )

    summary: dict[str, dict] = {}
    for name in PROFILES:
        member = [run for run in runs if run["profile"] == name]
        fps = [run["metrics"]["processed_fps"] for run in member]
        end_to_end = [run["metrics"]["latencies"]["frame_total_ms"]["p95_ms"] for run in member]
        p99 = [run["metrics"]["latencies"]["frame_total_ms"]["p99_ms"] for run in member]
        summary[name] = {
            "model": member[0]["model"],
            "input_size": member[0]["input_size"],
            "load_ms_median": median([run["load_ms"] for run in member]),
            "app_fps_median": median(fps),
            "app_fps_runs": [round(value, 3) for value in fps],
            "end_to_end_p50_ms_median": median(
                [run["metrics"]["latencies"]["frame_total_ms"]["median_ms"] for run in member]
            ),
            "end_to_end_p95_ms_median": median(end_to_end),
            "end_to_end_p99_ms_median": median([value for value in p99 if value is not None]),
            "preprocess_ms_median": median(
                [run["metrics"]["latencies"]["preprocess_ms"]["mean_ms"] for run in member]
            ),
            "inference_ms_median": median(
                [run["metrics"]["latencies"]["inference_ms"]["mean_ms"] for run in member]
            ),
            "postprocess_ms_median": median(
                [run["metrics"]["latencies"]["postprocess_ms"]["mean_ms"] for run in member]
            ),
            "tracking_ms_median": median(
                [run["metrics"]["latencies"]["tracking_ms"]["mean_ms"] for run in member]
            ),
            "ram_rss_mb_median": median(
                [run["metrics"]["ram_rss_mb"] for run in member if run["metrics"]["ram_rss_mb"]]
            ),
            "cpu_percent_median": median(
                [run["metrics"]["cpu_percent"] for run in member if run["metrics"]["cpu_percent"]]
            ),
            "frames_per_run": args.frames,
            "rounds": args.rounds,
        }

    payload = {
        "benchmark": "V2.4 edge profiles, application pipeline",
        "video": args.video,
        "source_note": "authorized local Gothenburg CC BY 3.0 demonstration clip",
        "frames_per_run": args.frames,
        "rounds": args.rounds,
        "warmup_frames": 5,
        "order": "alternating forward/reverse profile order per round",
        "runs": runs,
        "summary": summary,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
