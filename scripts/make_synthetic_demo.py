#!/usr/bin/env python
"""Write a synthetic observation stream to P1-compatible JSONL for replay demos.

This produces a *synthetic* track file and timeline sidecar from the deterministic
scenario suite. It exists so that the offline replay path and the event schema can
be demonstrated without running the neural network, and so that replay can be
tested with known behaviour.

    python scripts/make_synthetic_demo.py --scenario stop_inside --seed 1002 \
        --out-dir artifacts/demo
    python -m qorgau analyze-tracks \
        --input artifacts/demo/synthetic_tracks.jsonl \
        --zones configs/zones.example.yaml --output artifacts/demo/synthetic_events.jsonl

Synthetic output is NOT real-world evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from qorgau.intelligence.evaluation.harness import scenario_frames
    from qorgau.intelligence.evaluation.scenarios import build_scenario
except ModuleNotFoundError:  # pragma: no cover - fresh clone
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from qorgau.intelligence.evaluation.harness import scenario_frames
    from qorgau.intelligence.evaluation.scenarios import build_scenario


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic observation stream writer")
    parser.add_argument("--scenario", default="stop_inside")
    parser.add_argument("--seed", type=int, default=1002)
    parser.add_argument("--out-dir", default="artifacts/demo")
    args = parser.parse_args(argv)

    spec = build_scenario(args.scenario, args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "synthetic_tracks.jsonl"
    timeline_path = out_dir / "synthetic_tracks.timeline.jsonl"
    with (
        tracks_path.open("w", encoding="utf-8") as tracks,
        timeline_path.open("w", encoding="utf-8") as timeline,
    ):
        for frame in scenario_frames(spec):
            for track in frame.tracks:
                payload = dict(track.to_dict())
                payload["frame_id"] = frame.frame_id
                payload["video_time_s"] = round(frame.timestamp_s, 6)
                tracks.write(json.dumps(payload, separators=(",", ":")) + "\n")
            timeline.write(
                json.dumps(
                    {
                        "frame_id": frame.frame_id,
                        "video_time_s": round(frame.timestamp_s, 6),
                        "session_id": frame.session_id,
                        "width": frame.width,
                        "height": frame.height,
                        "observation_count": len(frame.tracks),
                        "quality_flag": None if frame.quality is None else frame.quality.flag.value,
                        "quality": None if frame.quality is None else frame.quality.to_dict(),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
    print(f"scenario {spec.name}: {len(list(scenario_frames(spec)))} frames")
    print(f"tracks  : {tracks_path}")
    print(f"timeline: {timeline_path}")
    print(
        "note: the zone file must cover this synthetic source; use "
        "configs/zones.synthetic-demo.yaml"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
