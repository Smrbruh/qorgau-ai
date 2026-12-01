"""V1.3 runtime benchmark: decode, vision, tracker-only and combined candidates.

Measures, on the same clip and host:

* decode-only throughput,
* detector-only (decode + preprocess + inference + NMS),
* full pipeline with the default tracker,
* full pipeline with the persistent tracker recovery configuration,
* full pipeline with persistent tracker + runtime options (combined),
* tracker-only association cost on cached detections,
* annotation + JPEG preview cost.

Tracking "quality" proxies are reported from the emitted tracks (fragmentation, mean
track length, unique ids, events). Without ground truth these are not accuracy
metrics; IDF1 is not claimed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qorgau.config import load_config  # noqa: E402
from qorgau.contracts import FramePacket, TimestampOrigin  # noqa: E402
from qorgau.models import load_manifest  # noqa: E402
from qorgau.vision.detector import YOLOXOnnxDetector  # noqa: E402
from qorgau.vision.metrics import read_process_ram_mb  # noqa: E402
from qorgau.vision.pipeline import VisionPipeline  # noqa: E402
from qorgau.vision.sources import FileVideoSource  # noqa: E402
from qorgau.vision.visualization import annotate_frame  # noqa: E402

PERSISTENT = {
    "track_thresh": 0.30,
    "new_track_thresh": 0.35,
    "min_hits": 3,
    "match_thresh": 0.85,
    "max_lost_seconds": 2.5,
    "max_lost_frames": 75,
}


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((p / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def summarize(ms: list[float]) -> dict:
    return {
        "count": len(ms),
        "mean_ms": round(statistics.fmean(ms), 3) if ms else None,
        "median_ms": round(statistics.median(ms), 3) if ms else None,
        "p95_ms": round(percentile(ms, 95), 3),
        "min_ms": round(min(ms), 3) if ms else None,
        "max_ms": round(max(ms), 3) if ms else None,
    }


def decode_only(source: Path, frames: int) -> dict:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {source}")
    times: list[float] = []
    decoded = 0
    started = time.perf_counter()
    while decoded < frames:
        begin = time.perf_counter()
        ok, _image = capture.read()
        times.append((time.perf_counter() - begin) * 1000.0)
        if not ok:
            break
        decoded += 1
    elapsed = time.perf_counter() - started
    capture.release()
    return {
        "frames": decoded,
        "wall_s": round(elapsed, 3),
        "fps": round(decoded / elapsed, 2) if elapsed else 0.0,
        "per_frame": summarize(times),
    }


def build_detector(config):
    entry = load_manifest(config.model.resolved_manifest_path())[config.model.name]
    return YOLOXOnnxDetector(config.model, entry)


def detector_only(config, source: Path, frames: int) -> dict:
    detector = build_detector(config)
    detector.warmup(2)
    video = FileVideoSource(str(source), config)
    video.open()
    total = 0
    detections = 0
    started = time.perf_counter()
    while total < frames:
        packet = video.read()
        if packet is None:
            break
        detections += len(detector.detect(packet))
        total += 1
    elapsed = time.perf_counter() - started
    video.close()
    timings = detector.last_timings
    return {
        "frames": total,
        "fps": round(total / elapsed, 2) if elapsed else 0.0,
        "detections_per_frame": round(detections / total, 3) if total else 0,
        "last_stage_ms": timings,
    }


def track_proxies(tracks_path: Path) -> dict:
    per_track: dict[tuple[str, int], int] = {}
    by_frame: dict[int, int] = {}
    frame_ids: set[int] = set()
    with tracks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["source_id"], row["track_id"])
            per_track[key] = per_track.get(key, 0) + 1
            frame_ids.add(row["frame_id"])
            by_frame[row["frame_id"]] = by_frame.get(row["frame_id"], 0) + 1
    lengths = list(per_track.values())
    returns = sum(1 for count in by_frame.values() if count == 0)
    return {
        "tracks": len(per_track),
        "mean_track_observations": round(statistics.fmean(lengths), 2) if lengths else 0,
        "min_track_observations": min(lengths) if lengths else 0,
        "fragmented_tracks": sum(1 for length in lengths if length <= 2),
        "tracks_per_frame_mean": round(statistics.fmean(by_frame.values()), 2) if by_frame else 0,
        "empty_frames": returns,
    }


def run_pipeline(config, source: Path, frames: int, run_dir: Path, label: str) -> dict:
    tracks_path = run_dir / f"{label}.tracks.jsonl"
    pipeline_config = replace(
        config.pipeline,
        output_video=None,
        preview=False,
        tracks_output=str(tracks_path),
        metrics_output=None,
        events_output=None,
        evidence_dir=None,
        zones_path=None,
        write_timeline=False,
        draw_labels=False,
    )
    config = replace(config, pipeline=pipeline_config)
    pipeline = VisionPipeline.from_config(config, str(source))
    rss_before = read_process_ram_mb() or 0.0
    try:
        result = pipeline.run(max_frames=frames)
    finally:
        pipeline.close()
    rss_after = read_process_ram_mb() or 0.0
    metrics = result.metrics
    payload = {
        "label": label,
        "frames": result.frames_processed,
        "wall_s": round(metrics.measured_seconds, 3),
        "fps": round(metrics.processed_fps, 2),
        "frame_total": summarize([s.mean_ms for s in [metrics.latencies["frame_total_ms"]]]),
        "stages": {
            stage: summarize([metrics.latencies[stage].mean_ms])
            for stage in metrics.latencies
            if stage
            in (
                "decode_ms",
                "preprocess_ms",
                "inference_ms",
                "postprocess_ms",
                "tracking_ms",
                "quality_ms",
                "frame_total_ms",
            )
        },
        "peak_rss_mib": metrics.ram_rss_mb,
        "rss_before_mib": round(rss_before, 1),
        "rss_after_mib": round(rss_after, 1),
        "tracks_created": metrics.total_tracks_created,
        "events_emitted": result.events_emitted,
        "tracker": {
            "track_thresh": config.tracker.track_thresh,
            "new_track_thresh": config.tracker.new_track_thresh,
            "min_hits": config.tracker.min_hits,
            "max_lost_seconds": config.tracker.max_lost_seconds,
            "class_aware": config.tracker.class_aware,
        },
        "proxies": track_proxies(tracks_path) if tracks_path.exists() else {},
        "latency_samples": {stage: metrics.latencies[stage].count for stage in metrics.latencies},
    }
    return payload


def tracker_microbench(config, source: Path, frames: int) -> dict:
    from qorgau.vision.tracker import ByteTracker

    detector = build_detector(config)
    video = FileVideoSource(str(source), config)
    video.open()
    cached: list[list] = []
    while len(cached) < frames:
        packet = video.read()
        if packet is None:
            break
        cached.append(detector.detect(packet))
    video.close()
    if not cached:
        return {"frames": 0}
    tracker = ByteTracker(config.tracker)
    times: list[float] = []
    for index, detections in enumerate(cached):
        packet = FramePacket(
            frame_id=index,
            source_id="bench",
            timestamp_s=index / 30.0,
            monotonic_s=time.perf_counter(),
            image=np.zeros((2, 2, 3), dtype=np.uint8),
            frame_index=index,
            timestamp_origin=TimestampOrigin.CONTAINER,
        )
        begin = time.perf_counter()
        tracker.update(detections, packet)
        times.append((time.perf_counter() - begin) * 1000.0)
    return {"frames": len(times), "per_frame": summarize(times)}


def preview_microbench(config, source: Path, frames: int) -> dict:
    capture = cv2.VideoCapture(str(source))
    ok, image = capture.read()
    capture.release()
    if not ok:
        return {"ok": False}
    times: list[float] = []
    for _ in range(frames):
        begin = time.perf_counter()
        annotate_frame(image, [], fps=30.0, timestamp_s=1.0, frame_id=1, source_label="bench")
        cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        times.append((time.perf_counter() - begin) * 1000.0)
    return {"per_frame": summarize(times)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/raw/gothenburg.ogv")
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", default="reports/v1_3-runtime.json")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rest", type=float, default=3.0, help="seconds between runs")
    parser.add_argument("--thread-sweep", action="store_true", default=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    source = ROOT / args.source
    if not source.is_file():
        raise SystemExit(f"source missing: {source}")
    run_dir = ROOT / "artifacts" / "v1_3_runtime"
    run_dir.mkdir(parents=True, exist_ok=True)

    base_config = load_config(
        overrides={
            "model": {"num_threads": args.threads},
            "pipeline": {"preview": False, "output_video": None, "draw_hud": True},
        }
    )
    persistent_config = load_config(
        overrides={
            "model": {"num_threads": args.threads},
            "tracker": PERSISTENT,
            "pipeline": {"preview": False, "output_video": None},
        }
    )
    combined_config = load_config(
        overrides={
            "model": {"num_threads": args.threads},
            "tracker": PERSISTENT,
            "pipeline": {
                "preview": False,
                "output_video": None,
                "draw_hud": False,
                "draw_labels": False,
                "metrics_max_samples": 4000,
            },
        }
    )

    report: dict = {
        "label": "WIN32-N100 idle-host benchmark",
        "source": str(source.relative_to(ROOT)),
        "frames": args.frames,
        "warmup": args.warmup,
        "threads": args.threads,
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "measurements": {},
    }
    report["measurements"]["decode_only"] = decode_only(source, args.frames + args.warmup)
    report["measurements"]["preview_annotation_jpeg"] = preview_microbench(base_config, source, 40)
    report["measurements"]["detector_only"] = detector_only(base_config, source, args.frames)
    if args.thread_sweep:
        sweep = {}
        for threads in (1, 2, 4):
            sweep_config = load_config(overrides={"model": {"num_threads": threads}})
            result = detector_only(sweep_config, source, min(120, args.frames))
            sweep[str(threads)] = {
                "fps": result["fps"],
                "preprocess_ms": result["last_stage_ms"].get("preprocess_ms"),
                "inference_ms": result["last_stage_ms"].get("inference_ms"),
                "postprocess_ms": result["last_stage_ms"].get("postprocess_ms"),
            }
        report["measurements"]["thread_sweep"] = sweep
    report["measurements"]["tracker_only_association"] = tracker_microbench(
        base_config, source, min(args.frames, 120)
    )

    runs: dict[str, list] = {
        label: []
        for label in (
            "baseline_default_tracker",
            "persistent_tracker",
            "combined_persistent_runtime",
        )
    }
    configs = {
        "baseline_default_tracker": base_config,
        "persistent_tracker": persistent_config,
        "combined_persistent_runtime": combined_config,
    }
    # Round-robin interleaving reduces the effect of thermal drift on arm ordering.
    for repeat in range(args.repeats):
        for label, config in configs.items():
            payload = run_pipeline(config, source, args.frames, run_dir, f"{label}_r{repeat}")
            payload["repeat"] = repeat
            runs[label].append(payload)
            print(
                f"{label} r{repeat}: {payload['fps']:.2f} FPS, "
                f"frames {payload['frames']}, events {payload['events_emitted']}, "
                f"tracks {payload['tracks_created']}, proxy {payload['proxies'].get('tracks')}"
            )
            time.sleep(args.rest)
    report["measurements"]["pipeline"] = {
        label: {
            "runs": payloads,
            "fps_mean": round(statistics.fmean(p["fps"] for p in payloads), 2),
            "fps_values": [p["fps"] for p in payloads],
        }
        for label, payloads in runs.items()
    }
    report["measurements"]["rss_after_all_mib"] = round(read_process_ram_mb() or 0.0, 1)
    report["notes"] = [
        "Tracking proxies are not accuracy metrics; no ground truth was available.",
        "The host was idle; run-to-run variance on the N100 is large.",
        "Persistent tracker changes only association/confirmation, never adds predicted "
        "boxes to AST-VDE.",
    ]
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
