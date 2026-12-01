"""Bounded, staged V1.2 CPU research. The application defaults are untouched."""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from diagnose_v1_1 import Scene, identity, read_manifest, replay, score_frame
from evaluate_v1_svmot import inside, latency, pairs, ratios, stationary
from fetch_v1_2_svmot import COUNT, LOCK, WINDOWS
from fetch_v1_svmot import ROOT, private_root
from qorgau.config import load_config
from qorgau.contracts import BoundingBox, Track, TrackState, iou_matrix
from qorgau.intelligence.policies import load_policy
from qorgau.vision.detector import nms
from qorgau.vision.metrics import read_process_ram_mb
from qorgau.vision.quality import assess_frame_quality
from qorgau.vision.tracker import ByteTracker
from v1_2_detectors import MODELS, build

PRE_ROLL = 45
SCREEN = {
    "nano": {"model": "nano"},
    "tiny": {"model": "tiny"},
    "s640": {"model": "small"},
    "tiny_normalized": {"model": "tiny", "normalize": True},
    "s640_normalized": {"model": "small", "normalize": True},
    "nano_openvino": {"model": "nano", "backend": "openvino"},
    "nanodet": {"model": "nanodet"},
    "nanodet_int8": {"model": "nanodet_int8"},
    "v10n": {"model": "v10n"},
    "nano_tile": {"model": "nano", "tile": True},
    "nano_agnostic_nms": {"model": "nano", "agnostic": True},
}
TRACKERS = {
    "default": {},
    "persistent": {"track_thresh": 0.30, "new_track_thresh": 0.35, "min_hits": 3},
    "persistent_recovery": {
        "track_thresh": 0.30,
        "new_track_thresh": 0.35,
        "min_hits": 3,
        "match_thresh": 0.85,
        "max_lost_seconds": 2.5,
        "max_lost_frames": 75,
    },
    "persistent_class_flexible": {
        "track_thresh": 0.30,
        "new_track_thresh": 0.35,
        "min_hits": 3,
        "class_aware": False,
    },
    "iou": {},
}


class ObservedIoU:
    """Alternative tracker with observation-only outputs and short history."""

    def __init__(self):
        self.active = {}
        self.next_id = 1

    def update(self, detections, packet):
        self.active = {
            k: t for k, t in self.active.items() if packet.timestamp_s - t.last_seen_s <= 0.75
        }
        eligible = sorted(
            (d for d in detections if d.confidence >= 0.25), key=lambda d: -d.confidence
        )
        available = set(self.active)
        output = []
        for detection in eligible:
            matches = [
                (self.active[i].bbox.iou(detection.bbox), -i)
                for i in available
                if self.active[i].class_id == detection.class_id
            ]
            overlap, neg_id = max(matches, default=(0, 0))
            previous = self.active.get(-neg_id) if overlap >= 0.30 else None
            if previous is None:
                if detection.confidence < 0.35:
                    continue
                track_id, first, hits = self.next_id, packet.timestamp_s, 1
                self.next_id += 1
            else:
                track_id, first, hits = previous.track_id, previous.first_seen_s, previous.hits + 1
                available.remove(track_id)
            track = Track(
                track_id,
                packet.source_id,
                packet.frame_id,
                packet.timestamp_s,
                detection.bbox,
                detection.class_id,
                detection.class_name,
                detection.confidence,
                first,
                packet.timestamp_s,
                TrackState.CONFIRMED if hits >= 3 else TrackState.TENTATIVE,
                hits,
                hits,
                packet.session_id,
            )
            self.active[track_id] = track
            if hits >= 3:
                output.append(track)
        return output


def dedup(detections):
    if not detections:
        return []
    boxes = np.array([d.bbox.as_tuple() for d in detections])
    indexes = nms(boxes, np.array([d.confidence for d in detections]), 0.45)
    return [detections[i] for i in indexes]


def detect(detector, packet, options):
    detections = detector.detect(packet)
    # At most one extra observed tile, on every third frame with sparse far-field support.
    tiled = (
        options.get("tile")
        and packet.frame_id % 3 == 1
        and sum(
            d.bbox.height < 96 and d.confidence >= 0.35 and d.bbox.y2 < 0.65 * packet.height
            for d in detections
        )
        < 3
    )
    if tiled:
        w, h = packet.width, packet.height
        x0, y0 = w // 5, h // 8
        crop = packet.image[y0 : 5 * h // 8, x0 : 4 * w // 5]
        for item in detector.detect(replace(packet, image=crop)):
            x1, y1, x2, y2 = item.bbox.as_tuple()
            box = BoundingBox(x1 + x0, y1 + y0, x2 + x0, y2 + y0).clip(w, h)
            detections.append(replace(item, bbox=box))
    return dedup(detections) if tiled or options.get("agnostic") else detections, bool(tiled)


def quality_slice(strata):
    for key, labels in (
        ("small", ("height", "small_<48")),
        ("occluded", ("explicit_occlusion", "True")),
    ):
        bins = strata[labels[0]][labels[1]]
        yield (
            key,
            {
                "tp": bins["tp"],
                "fn": bins["fn"],
                "recall": ratios(bins["tp"], 0, bins["fn"])["recall"],
            },
        )


def collect(scene, detector, options, pre_roll):
    counts, records, times, peaks = np.zeros(3, dtype=int), [], [], []
    strict_iou = np.zeros(3, dtype=int)
    strata = defaultdict(lambda: defaultdict(Counter))
    confidence = defaultdict(Counter)
    calls = 0
    dummy = np.zeros((1, 1, 3), dtype=np.uint8)
    for packet in scene.packets():
        start = time.perf_counter()
        packet.quality = assess_frame_quality(packet.image)
        detections, tiled = detect(detector, packet, options)
        times.append((time.perf_counter() - start) * 1000)
        if packet.frame_id > pre_roll:
            calls += tiled
            kept = [d for d in detections if inside(d.bbox, scene.mask)]
            ground = scene.rows[packet.frame_id]
            values, reported = score_frame(scene, ground, kept, 0.35, strata)
            counts += values
            matches = len(
                pairs(iou_matrix([r[0] for r in ground.values()], [d.bbox for d in reported]), 0.75)
            )
            strict_iou += (matches, len(reported) - matches, len(ground) - matches)
            for label, bucket in strata["prediction_score"].items():
                confidence[label].update(bucket)
            strata["prediction_score"].clear()
        if packet.frame_id % 8 == 0:
            peaks.append(read_process_ram_mb())
        records.append((replace(packet, image=dummy), tuple(detections)))
    elapsed = times[pre_roll:]
    return records, {
        "detection": ratios(*counts),
        "detection_iou75": ratios(*strict_iou),
        "size_and_occlusion": dict(quality_slice(strata)),
        "confidence_reliability": confidence,
        "latency_ms": latency(elapsed),
        "vision_fps": 1000 / float(np.mean(elapsed)),
        "sampled_rss_mib": max(peaks, default=0),
        "extra_tile_calls": calls,
        "scored_frames": len(elapsed),
    }


def clip_events(events, start):
    clipped = {}
    for key, event in events.items():
        last = event.end_s if event.end_s is not None else event.last_observed_s
        if last <= start:
            continue
        if event.start_s >= start:
            clipped[key] = event
        else:
            # Scoring-only view, keeping all reported observations and engine evidence unchanged.
            clipped[key] = SimpleNamespace(
                track_id=event.track_id,
                start_s=start,
                end_s=event.end_s,
                last_observed_s=event.last_observed_s,
                contextual_state=event.contextual_state,
            )
    return SimpleNamespace(events=clipped)


def compare_tracker(scene, records, cfg, policy, name, pre_roll):
    tracker = (
        ObservedIoU()
        if name == "iou"
        else ByteTracker(replace(cfg.tracker, **TRACKERS[name]), scene.seq)
    )
    frames, times = [], []
    for packet, detections in records:
        start = time.perf_counter()
        tracks = tracker.update(detections, packet)
        times.append((time.perf_counter() - start) * 1000)
        frames.append(
            __import__(
                "qorgau.intelligence.engine", fromlist=["FrameObservations"]
            ).FrameObservations(
                scene.seq,
                scene.seq,
                packet.frame_id,
                packet.timestamp_s,
                scene.width,
                scene.height,
                tuple(t for t in tracks if inside(t.bbox, scene.mask)),
                packet.quality,
            )
        )
    ids, by_frame, mapping = identity(scene, frames[pre_roll:])
    cutoff = pre_roll / scene.fps
    targets = [
        (i, max(a, cutoff), b, left or a < cutoff, right)
        for i, a, b, left, right in scene.targets
        if b - max(a, cutoff) >= 3 - 1e-9
    ]
    coverage = []
    for i, a, b, left, right in targets:
        span = range(round(a * scene.fps) + 1, round(b * scene.fps) + 1)
        trace = [by_frame[n].get(i) for n in span]
        coverage.append(
            {
                "gt_id": i,
                "start_s": a,
                "end_s": b,
                "left_censored": left,
                "right_censored": right,
                "observed": sum(x is not None for x in trace),
                "frames": len(trace),
                "distinct_matched_ids": len({x for x in trace if x is not None}),
            }
        )
    engines = replay(scene, cfg, policy, frames)
    return {
        "identity": ids,
        "coverage": coverage,
        "latency_ms": latency(times[pre_roll:]),
        "events": {
            key: stationary(
                clip_events(engine.events, cutoff), targets, mapping, scene.count / scene.fps
            )
            for key, engine in engines.items()
        },
    }


def stage(root, models, settings, count, trackers, split):
    cfg = load_config(ROOT / "configs/default.yaml")
    policy = load_policy(ROOT / "configs/demo_policy.yaml")
    pre_roll = PRE_ROLL if trackers else 0
    detector = build(
        settings["model"],
        models,
        cfg,
        settings.get("backend", "ort"),
        settings.get("normalize", False),
    )
    result = {}
    try:
        for seq in WINDOWS[split].values():
            scene = Scene(root, seq, count)
            records, stats = collect(scene, detector, settings, pre_roll)
            stats["trackers"] = {
                key: compare_tracker(scene, records, cfg, policy, key, pre_roll) for key in trackers
            }
            result[seq] = stats
    finally:
        detector.close()
    combined = ratios(
        *[sum(s["detection"][k] for s in result.values()) for k in ("tp", "fp", "fn")]
    )
    vision_slices = {}
    for label in ("small", "occluded"):
        tp, fn = (
            sum(scene["size_and_occlusion"][label][key] for scene in result.values())
            for key in ("tp", "fn")
        )
        vision_slices[label] = {"tp": tp, "fn": fn, "recall": ratios(tp, 0, fn)["recall"]}
    tracking = {}
    for key in trackers:
        rows = [scene["trackers"][key] for scene in result.values()]
        coverage = [target for row in rows for target in row["coverage"]]
        tracking[key] = {
            "identity": ratios(
                *[sum(row["identity"][k] for row in rows) for k in ("tp", "fp", "fn")]
            ),
            "stationary_track_coverage": ratios(
                sum(t["observed"] for t in coverage),
                0,
                sum(t["frames"] - t["observed"] for t in coverage),
            )["recall"],
            "stationary_targets": len(coverage),
            "events": {
                arm: ratios(
                    *[sum(row["events"][arm][k] for row in rows) for k in ("tp", "fp", "fn")]
                )
                for arm in ("B4", "experimental")
            },
        }
    return {
        "settings": settings,
        "scenes": result,
        "detection": combined,
        "size_and_occlusion": vision_slices,
        "aggregated_trackers": tracking,
        "mean_scene_vision_fps": float(np.mean([s["vision_fps"] for s in result.values()])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "confirm", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("--openvino-path", type=Path)
    parser.add_argument("--recipes", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.openvino_path:
        sys.path.insert(0, str(args.openvino_path.resolve()))
    root = private_root(args.data)
    manifest = read_manifest(root)
    split = "evaluation" if args.mode == "evaluate" else "development"
    if manifest["split"] != split:
        raise ValueError("data split does not match requested mode")
    recipes = args.recipes or list(SCREEN)
    if args.mode == "evaluate":
        frozen = json.loads(LOCK.read_text(encoding="utf-8"))
        for filename, digest in frozen["source_hashes"].items():
            if (
                hashlib.sha256((ROOT / filename).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                != digest
            ):
                raise ValueError("selected candidate source drift")
        if frozen["recipe"] != SCREEN[frozen["candidate"]]:
            raise ValueError("candidate settings differ from the lock")
        recipes = list(dict.fromkeys(("nano", frozen["candidate"])))
    output = {}
    for key in recipes:
        names = (
            []
            if args.mode == "screen"
            else ["default", frozen["tracker"]]
            if args.mode == "evaluate"
            else list(TRACKERS)
        )
        names = list(dict.fromkeys(names))
        print(key, flush=True)
        try:
            output[key] = stage(
                root, args.models, SCREEN[key], 24 if args.mode == "screen" else COUNT, names, split
            )
        except (ImportError, RuntimeError) as exc:
            if args.mode != "screen":
                raise
            output[key] = {"status": "BLOCKED", "reason": str(exc).splitlines()[0][:160]}
    payload = {
        "mode": args.mode,
        "split": split,
        "manifest": manifest,
        "models": {SCREEN[k]["model"]: MODELS[SCREEN[k]["model"]] for k in recipes},
        "window_frames": 24 if args.mode == "screen" else COUNT,
        "pre_roll_frames": 0 if args.mode == "screen" else PRE_ROLL,
        "results": output,
    }
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
