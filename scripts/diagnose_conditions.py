#!/usr/bin/env python
"""Diagnostic harness for illumination, ROI and enhancement effects (P1.1).

This is a *diagnostic* tool, not an accuracy evaluation: the clips used have no
ground-truth annotations, so the output reports detection counts, confidence
distributions, quality flags and latency. It never labels a detection correct or
incorrect.

Examples
--------
    python scripts/diagnose_conditions.py --source data/raw/gothenburg.ogv \
        --frames 120 --output artifacts/diagnostics_day.json

    python scripts/diagnose_conditions.py --source data/raw/avtocesta.webm \
        --frames 120 --enhance --output artifacts/diagnostics_night.json

    python scripts/diagnose_conditions.py --source data/raw/gothenburg.ogv \
        --frames 120 --compare-roi 0.15,0.35,0.7,0.6 \
        --output artifacts/diagnostics_roi.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

try:
    import cv2

    from qorgau.config import DEFAULT_CONFIG_PATH, load_config
    from qorgau.contracts import FramePacket, QualityFlag, TimestampOrigin
    from qorgau.vision.detector import create_detector
    from qorgau.vision.metrics import hardware_info, read_process_ram_mb
    from qorgau.vision.quality import assess_frame_quality, enhance_frame
except ModuleNotFoundError:  # pragma: no cover - fresh clone
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import cv2

    from qorgau.config import DEFAULT_CONFIG_PATH, load_config
    from qorgau.contracts import FramePacket, QualityFlag, TimestampOrigin
    from qorgau.vision.detector import create_detector
    from qorgau.vision.metrics import hardware_info, read_process_ram_mb
    from qorgau.vision.quality import assess_frame_quality, enhance_frame


def parse_roi(value: str) -> tuple[float, float, float, float]:
    parts = [float(part) for part in value.split(",")]
    if len(parts) != 4 or any(not 0.0 <= part <= 1.0 for part in parts):
        raise argparse.ArgumentTypeError("expected x,y,w,h in [0, 1]")
    return (parts[0], parts[1], parts[2], parts[3])


def detections_in_roi(detections, roi, width: int, height: int) -> int:
    """Count detections whose ground-contact point falls inside the ROI."""
    x, y, w, h = roi
    x0, y0 = x * width, y * height
    x1, y1 = (x + w) * width, (y + h) * height
    count = 0
    for detection in detections:
        gx, gy = detection.bbox.center[0], detection.bbox.y2
        if x0 <= gx <= x1 and y0 <= gy <= y1:
            count += 1
    return count


def run(args: argparse.Namespace) -> dict:
    config = load_config(args.config, overrides={"model": {"num_threads": args.threads}})
    detector = create_detector(config.model)
    detector.warmup()

    roi_detector = None
    if args.compare_roi is not None:
        roi_model = replace(config.model, inference_roi=args.compare_roi)
        roi_detector = create_detector(roi_model)
        roi_detector.warmup()

    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        raise SystemExit(f"could not open video source: {args.source}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    quality_counts: Counter[str] = Counter()
    rows: list[dict] = []
    counts: list[int] = []
    high_counts: list[int] = []
    confidences: list[float] = []
    latencies: list[float] = []
    enhanced_counts: list[int] = []
    enhanced_latencies: list[float] = []
    roi_counts: list[int] = []
    roi_full_counts: list[int] = []
    roi_latencies: list[float] = []

    for index in range(args.frames):
        ok, image = capture.read()
        if not ok or image is None:
            break
        packet = FramePacket(
            frame_id=index,
            source_id=str(args.source),
            timestamp_s=index / float(fps),
            monotonic_s=time.perf_counter(),
            image=image,
            frame_index=index,
            timestamp_origin=TimestampOrigin.FRAME_INDEX_FALLBACK,
        )
        quality = assess_frame_quality(image)
        quality_counts[quality.flag.value] += 1

        started = time.perf_counter()
        detections = detector.detect(packet)
        latencies.append((time.perf_counter() - started) * 1000.0)
        counts.append(len(detections))
        high_counts.append(sum(1 for d in detections if d.confidence >= args.high))
        confidences.extend(d.confidence for d in detections)

        row = {
            "frame_id": index,
            "quality_flag": quality.flag.value,
            "mean_luma": round(quality.mean_luma, 2),
            "contrast": round(quality.contrast, 2),
            "detections": len(detections),
            "detections_high": high_counts[-1],
            "mean_confidence": round(statistics.fmean([d.confidence for d in detections]), 4)
            if detections
            else None,
        }

        if args.enhance and quality.flag is QualityFlag.LOW_LIGHT:
            enhanced_image, method = enhance_frame(image, quality)
            if method:
                enhanced_packet = replace(packet, image=enhanced_image)
                started = time.perf_counter()
                enhanced = detector.detect(enhanced_packet)
                enhanced_latencies.append((time.perf_counter() - started) * 1000.0)
                enhanced_counts.append(len(enhanced))
                row["enhanced_detections"] = len(enhanced)
                row["enhancement"] = method
        if roi_detector is not None and args.compare_roi is not None:
            started = time.perf_counter()
            roi_detections = roi_detector.detect(packet)
            roi_latencies.append((time.perf_counter() - started) * 1000.0)
            roi_counts.append(len(roi_detections))
            roi_full_counts.append(
                detections_in_roi(detections, args.compare_roi, packet.width, packet.height)
            )
            row["roi_detections"] = len(roi_detections)
            row["full_detections_in_roi"] = roi_full_counts[-1]
        rows.append(row)

    capture.release()

    def summarise(values: list[float] | list[int]) -> dict:
        if not values:
            return {"count": 0}
        array = [float(v) for v in values]
        return {
            "count": len(array),
            "mean": round(statistics.fmean(array), 3),
            "median": round(statistics.median(array), 3),
            "min": round(min(array), 3),
            "max": round(max(array), 3),
        }

    summary = {
        "source": str(args.source),
        "resolution": [width, height],
        "source_fps": round(float(fps), 3),
        "source_frames": total_frames,
        "frames_measured": len(rows),
        "thresholds": {"high": args.high, "detector_floor": config.model.low_confidence_threshold},
        "quality_counts": dict(quality_counts),
        "detections_per_frame": summarise(counts),
        "detections_high_per_frame": summarise(high_counts),
        "confidence": summarise(confidences),
        "latency_ms": summarise(latencies),
        "peak_rss_mb": None if (ram := read_process_ram_mb()) is None else round(ram, 1),
        "hardware": hardware_info(),
        "conditions": {
            "day_reference": "data/raw/gothenburg.ogv (daytime motorway)",
            "night": "data/raw/avtocesta.webm (night motorway, headlights only)",
        },
        "note": (
            "Diagnostic measurements only. The clips have no ground-truth annotations, so "
            "these numbers are not precision/recall and must not be reported as accuracy."
        ),
    }
    if enhanced_counts:
        summary["enhanced"] = {
            "low_light_frames": len(enhanced_counts),
            "detections_per_frame": summarise(enhanced_counts),
            "latency_ms": summarise(enhanced_latencies),
        }
    if roi_counts:
        summary["roi_comparison"] = {
            "roi": list(args.compare_roi),
            "roi_crop_detections_per_frame": summarise(roi_counts),
            "full_frame_detections_in_roi_per_frame": summarise(roi_full_counts),
            "roi_crop_latency_ms": summarise(roi_latencies),
            "full_frame_latency_ms": summarise(latencies),
        }
    summary["per_frame"] = rows
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QORGAU AI condition diagnostics")
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--high", type=float, default=0.35)
    parser.add_argument("--enhance", action="store_true")
    parser.add_argument("--compare-roi", type=parse_roi, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    summary = run(args)
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"diagnostics written to {target}")
    print(
        f"frames={summary['frames_measured']} "
        f"detections/frame={summary['detections_per_frame'].get('mean')} "
        f"quality={summary['quality_counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
