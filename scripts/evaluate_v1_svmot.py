"""Score an already-fetched SVMOT subset locally, with no inference-time network."""

from __future__ import annotations

import argparse
import configparser
import csv
import hashlib
import itertools
import json
import platform
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from fetch_v1_svmot import PROTOCOL, ROOT, private_root
from qorgau.config import load_config
from qorgau.contracts import BoundingBox, FramePacket, TimestampOrigin, iou_matrix
from qorgau.intelligence.context_experiment import ContextIntelligenceEngine
from qorgau.intelligence.engine import FrameObservations, ViolationEngine
from qorgau.intelligence.geometry import Point, PolygonZone
from qorgau.intelligence.policies import load_policy
from qorgau.vision.assignment import linear_sum_assignment
from qorgau.vision.detector import create_detector
from qorgau.vision.quality import QualityThresholds, assess_frame_quality
from qorgau.vision.tracker import ByteTracker


def pairs(overlap, threshold):
    """Maximum valid cardinality, then maximum overlap."""
    valid = overlap >= threshold
    reward = valid * (overlap + min(overlap.shape) + 1)
    rows, cols = linear_sum_assignment(-reward)
    return [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if valid[i, j]]


def ratios(tp, fp, fn):
    def ratio(n, d):
        return float(n / d) if d else None

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def latency(values):
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))}


def inside(box, mask):
    h, w = mask.shape
    x1, y1, x2, y2 = box.as_tuple()
    x1, x2 = np.clip([x1, x2], 0, w)
    y1, y2 = np.clip([y1, y2], 0, h)
    return x2 > x1 and y2 > y1 and mask[min(int(y2), h - 1), int((x1 + x2) / 2)] >= 128


def episodes(stopped, fps, frame_count):
    runs = []
    for identity, frames in stopped.items():
        for _, chunk in itertools.groupby(enumerate(frames), key=lambda item: item[1] - item[0]):
            span = [frame for _, frame in chunk]
            if len(span) >= fps * 3:
                runs.append(
                    (
                        identity,
                        (span[0] - 1) / fps,
                        span[-1] / fps,
                        span[0] == 1,
                        span[-1] == frame_count,
                    )
                )
    return sorted(runs)


def stationary(engine, truth, mapping, end):
    predictions = sorted(engine.events.values(), key=lambda event: (event.track_id, event.start_s))
    matrix = np.zeros((len(predictions), len(truth)))
    for i, prediction in enumerate(predictions):
        start = prediction.start_s
        stop = min(
            end, prediction.end_s if prediction.end_s is not None else prediction.last_observed_s
        )
        for j, (identity, a, b, _, _) in enumerate(truth):
            if mapping.get(prediction.track_id) == identity:
                matrix[i, j] = max(0, min(stop, b) - max(start, a)) / (max(stop, b) - min(start, a))
    matches = pairs(matrix, 0.3)
    pred_seen, truth_seen = map(set, zip(*matches, strict=True)) if matches else (set(), set())
    errors = [abs(predictions[i].start_s - truth[j][1]) for i, j in matches if not truth[j][3]]
    return {
        **ratios(len(matches), len(predictions) - len(matches), len(truth) - len(matches)),
        "uncensored_onset_mae_s": float(np.mean(errors)) if errors else None,
        "uncensored_onset_n": len(errors),
        "misses": [
            {
                "gt_id": row[0],
                "start_s": row[1],
                "end_s": row[2],
                "left_censored": row[3],
                "right_censored": row[4],
            }
            for j, row in enumerate(truth)
            if j not in truth_seen
        ],
        "false_alarms": [
            {"track_id": item.track_id, "start_s": item.start_s, "context": item.contextual_state}
            for i, item in enumerate(predictions)
            if i not in pred_seen
        ],
    }


def evaluate_sequence(folder, sequence, count, fps, cfg, policy, detector, class_count):
    info = configparser.ConfigParser()
    info.read(folder / "seqinfo.ini", encoding="utf-8")
    meta = info["Sequence"]
    width, height = meta.getint("imwidth"), meta.getint("imheight")
    if meta.getint("framerate") != fps or meta.getint("seqlength") < count:
        raise ValueError(f"unexpected frame count or rate: {sequence}")
    mask = cv2.imread(str(folder / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (height, width) or not np.any(mask >= 128):
        raise ValueError(f"invalid ROI: {sequence}")
    ground = defaultdict(dict)
    stopped = defaultdict(list)
    annotations = {
        f["frame_id"]: {
            o["object_id"]: o["stopped"] for o in f["objects"] if type(o.get("stopped")) is bool
        }
        for f in json.loads((folder / "occlusion.json").read_text(encoding="utf-8"))
        if 1 <= f["frame_id"] <= count
    }
    excluded = 0
    stationary_complete = set(annotations) == set(range(1, count + 1))
    with (folder / "gt/gt.txt").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            frame, identity = map(int, row[:2])
            if not 1 <= frame <= count or row[6] != "1":
                continue
            if len(row) != 9 or not 0 <= int(row[7]) < class_count:
                raise ValueError(f"unexpected GT row schema: {sequence}")
            x, y, w, h = map(float, row[2:6])
            box = BoundingBox(x, y, x + w, y + h)
            if not inside(box, mask):
                excluded += 1
                continue
            if identity in ground[frame]:
                raise ValueError(f"duplicate GT identity: {sequence}")
            ground[frame][identity] = box.clip(width, height)
            value = annotations.get(frame, {}).get(identity)
            if value is None:
                stationary_complete = False
            if value is True:
                stopped[identity].append(frame)
    if not ground:
        raise ValueError(f"empty evaluation labels: {sequence}")

    zone = PolygonZone(
        "demo_roi",
        "Demonstration ROI",
        sequence,
        (Point(0, 0), Point(width, 0), Point(width, height), Point(0, height)),
        resolution=(width, height),
    )
    flags = {
        key: getattr(cfg.intelligence, key)
        for key in (
            "enable_context",
            "enable_quality_gates",
            "enable_occlusion_handling",
            "enable_spatial_hysteresis",
            "enable_robust_motion",
        )
    }
    engines = {
        "B4": ViolationEngine([zone], policy, **flags),
        "experimental": ContextIntelligenceEngine(
            [zone],
            policy,
            context_mode="collective",
            gaps=flags["enable_occlusion_handling"],
            **flags,
        ),
    }
    detector_times, observations = [], []
    engine_times = {key: [] for key in engines}
    tracker = ByteTracker(cfg.tracker, sequence)
    quality = QualityThresholds(
        low_light_mean_luma=cfg.quality.low_light_mean_luma,
        low_light_median_luma=cfg.quality.low_light_median_luma,
        low_light_dark_ratio=cfg.quality.low_light_dark_ratio,
        glare_mean_luma=cfg.quality.glare_mean_luma,
        glare_saturated_ratio=cfg.quality.glare_saturated_ratio,
        low_contrast=cfg.quality.low_contrast,
        degraded_contrast=cfg.quality.degraded_contrast,
    )
    associations = defaultdict(int)
    gt_ids, pred_ids = set(), set()
    ground_count = track_count = 0
    count_rows = []
    digest = hashlib.sha256()
    for index in range(1, count + 1):
        image = cv2.imread(str(folder / f"img/{index:04}.jpg"))
        if image is None or image.shape[:2] != (height, width):
            raise ValueError(f"invalid image: {sequence} frame {index}")
        frame = FramePacket(
            index,
            sequence,
            (index - 1) / fps,
            time.monotonic(),
            image,
            index,
            TimestampOrigin.FRAME_INDEX_FALLBACK,
            session_id=sequence,
        )
        started = time.perf_counter_ns()
        frame.quality = assess_frame_quality(image, quality)
        detections = detector.detect(frame)
        tracks = tuple(t for t in tracker.update(detections, frame) if inside(t.bbox, mask))
        detector_times.append((time.perf_counter_ns() - started) / 1e6)
        gt = ground[index]
        boxes = list(gt.values())
        kept = [
            d.bbox
            for d in detections
            if d.confidence >= cfg.model.confidence_threshold and inside(d.bbox, mask)
        ]
        valid = pairs(iou_matrix(boxes, kept), 0.5)
        count_rows.append([len(valid), len(kept) - len(valid), len(boxes) - len(valid)])
        track_boxes = [track.bbox for track in tracks]
        ids = list(gt)
        gt_ids.update(ids)
        pred_ids.update(t.track_id for t in tracks)
        ground_count += len(ids)
        track_count += len(tracks)
        for row, col in zip(*np.where(iou_matrix(boxes, track_boxes) >= 0.5), strict=True):
            associations[ids[row], tracks[col].track_id] += 1
        record = FrameObservations(
            sequence, sequence, index, frame.timestamp_s, width, height, tracks, frame.quality
        )
        observations.append(record)
        digest.update(json.dumps(asdict(record), sort_keys=True).encode() + b"\n")
    truth_ids, predicted_ids = sorted(gt_ids), sorted(pred_ids)
    weights = np.array([[associations[a, b] for b in predicted_ids] for a in truth_ids])
    rows, cols = linear_sum_assignment(-weights)
    mapping = {
        predicted_ids[j]: truth_ids[i] for i, j in zip(rows, cols, strict=True) if weights[i, j]
    }
    idtp = int(weights[rows, cols].sum())
    for index, record in enumerate(observations):
        order = tuple(engines) if index % 2 == 0 else tuple(reversed(engines))
        for key in order:
            started = time.perf_counter_ns()
            engines[key].observe(record)
            engine_times[key].append((time.perf_counter_ns() - started) / 1e6)
    targets = episodes({i: sorted(indices) for i, indices in stopped.items()}, fps, count)
    arm_results = {}
    for key, engine in engines.items():
        engine.finalize("evaluation_window_end")
        arm_results[key] = {
            "event_count": len(engine.events),
            "latency_ms": latency(engine_times[key]),
            "stationary": stationary(engine, targets, mapping, count / fps)
            if stationary_complete
            else None,
        }
    return {
        "publisher_seqinfo_name": meta["name"],
        "frames": count,
        "gt_outside_roi": excluded,
        "detection": ratios(*np.sum(count_rows, axis=0)),
        "identity": ratios(idtp, track_count - idtp, ground_count - idtp),
        "pipeline_quality_detector_tracker_latency_ms": latency(detector_times),
        "paired_observations_sha256": digest.hexdigest(),
        "stationary_labels_complete": stationary_complete,
        "stationary_episodes": len(targets) if stationary_complete else None,
        "arms": arm_results,
        "detection_worst_frames": [
            {"frame": i + 1, "tp": row[0], "fp": row[1], "fn": row[2]}
            for i, row in sorted(enumerate(count_rows), key=lambda v: -(v[1][1] + v[1][2]))[:3]
        ],
    }, np.asarray(count_rows)


def summarize(results, counts):
    rng = np.random.default_rng(41092)
    draws = np.zeros((2000, 3), dtype=int)
    for sequence in counts:
        blocks = sequence.reshape(-1, 30, 3).sum(axis=1)
        draws += blocks[rng.integers(len(blocks), size=(len(draws), len(blocks)))].sum(axis=1)
    sampled = [ratios(*row) for row in draws]
    output = {"detection": ratios(*np.concatenate(counts).sum(axis=0))}
    intervals = {}
    for key in ("precision", "recall"):
        defined = [row[key] for row in sampled if row[key] is not None]
        intervals[key] = np.percentile(defined, [2.5, 97.5]).tolist() if defined else None
    output["detection_conditional_95_percent_interval"] = intervals
    output["identity"] = ratios(
        *[sum(s["identity"][key] for s in results.values()) for key in ("tp", "fp", "fn")]
    )
    output["stationary"] = {}
    for arm in ("B4", "experimental"):
        rows = [s["arms"][arm]["stationary"] for s in results.values()]
        output["stationary"][arm] = (
            ratios(*[sum(row[key] for row in rows) for key in ("tp", "fp", "fn")])
            if all(row is not None for row in rows)
            else None
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = private_root(args.input)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest["member_sha256"].items():
        file = (root / name).resolve()
        if (
            not file.is_relative_to(root)
            or hashlib.sha256(file.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("private subset manifest mismatch")
    cfg = load_config(ROOT / protocol["config"])
    policy = load_policy(ROOT / protocol["policy"])
    if (
        hashlib.sha256(cfg.model.resolved_path().read_bytes()).hexdigest()
        != protocol["model_sha256"]
    ):
        raise ValueError("model bytes differ from the frozen protocol")
    detector = create_detector(cfg.model)
    results, counts = {}, []
    class_count = len((root / "classes.txt").read_text(encoding="utf-8").splitlines())
    try:
        for scene, sequence in protocol["evaluation"].items():
            results[scene], rows = evaluate_sequence(
                root / "data" / sequence,
                sequence,
                protocol["frame_count_per_sequence"],
                protocol["expected_fps"],
                cfg,
                policy,
                detector,
                class_count,
            )
            counts.append(rows)
    finally:
        detector.close()
    payload = {
        "status": "measured_public_research_subset",
        "protocol_sha256": hashlib.sha256(
            PROTOCOL.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "private_subset_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "dataset_member_sha256": manifest["member_sha256"],
        "selected_archive_bytes": manifest["selected_archive_bytes"],
        "environment": {
            "platform": platform.system(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
        },
        "configuration": {
            k: hashlib.sha256((ROOT / protocol[k]).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for k in ("config", "policy")
        },
        "model_sha256": protocol["model_sha256"],
        "scenes": results,
        "aggregate": summarize(results, counts),
        "hota": None,
        "municipal_validation": "BLOCKED",
    }
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload["aggregate"], indent=2))


if __name__ == "__main__":
    main()
