"""V1.3.4 validation gate: frozen threshold/tracker selection and fresh evaluation.

Stage ``dev`` reads only the four previously exposed development/private scenes,
selects one confidence threshold and one tracker, and writes a frozen candidate file.
Stage ``fresh`` reads the V1.2 held-out physical scene once, using the frozen candidate
and production RGB, with no tuning.

    python scripts/v1_3_4_validation.py --stage dev
    python scripts/v1_3_4_validation.py --stage fresh
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v1_3_3_preprocess as prev  # noqa: E402
from qorgau.config import load_config  # noqa: E402
from qorgau.contracts import Detection as QDetection  # noqa: E402
from qorgau.contracts import FramePacket, TimestampOrigin  # noqa: E402
from qorgau.training.metrics import (  # noqa: E402
    Detection as MetricDetection,
)
from qorgau.training.metrics import (  # noqa: E402
    GroundTruth,
    evaluate_detections,
)
from qorgau.vision.assignment import linear_sum_assignment  # noqa: E402
from qorgau.vision.tracker import ByteTracker  # noqa: E402

THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
PERSISTENT = {
    "track_thresh": 0.30,
    "new_track_thresh": 0.35,
    "min_hits": 3,
    "match_thresh": 0.85,
    "max_lost_seconds": 2.5,
    "max_lost_frames": 75,
}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def idf1_global(gt_frames: list[dict], pred_frames: list[dict]) -> dict:
    pair_counts: dict[int, Counter] = defaultdict(Counter)
    gt_total = pred_total = 0
    for gt, pred in zip(gt_frames, pred_frames, strict=True):
        gt_total += len(gt["ids"])
        pred_total += len(pred["ids"])
        if not gt["ids"] or not pred["ids"]:
            continue
        iou = iou_matrix(np.asarray(gt["boxes"]), np.asarray(pred["boxes"]))
        rows, cols = linear_sum_assignment(-iou)
        for row, col in zip(rows.tolist(), cols.tolist(), strict=True):
            if iou[row, col] >= 0.5:
                pair_counts[int(gt["ids"][row])][int(pred["ids"][col])] += 1
    gt_ids = sorted(pair_counts)
    pred_ids = sorted({pid for counter in pair_counts.values() for pid in counter})
    if gt_ids and pred_ids:
        counts = np.zeros((len(gt_ids), len(pred_ids)))
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                counts[i, j] = pair_counts[gid][pid]
        rows, cols = linear_sum_assignment(-counts)
        idtp = float(
            sum(counts[row, col] for row, col in zip(rows.tolist(), cols.tolist(), strict=True))
        )
    else:
        idtp = 0.0
    return {
        "idf1": round(2 * idtp / max(1, gt_total + pred_total), 6),
        "idtp": idtp,
        "gt_frames": gt_total,
        "pred_frames": pred_total,
        "mapped_tracks": len(gt_ids),
    }


def collect(scenes: list[dict], session, color: str, variant: str) -> list[dict]:
    payload = []
    for scene in scenes:
        frames = []
        for index, image_path in enumerate(scene["images"]):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            tensor, transform = prev.preprocess_variant(image, color, "center")
            detections = prev.detect_frame(
                session,
                tensor,
                transform,
                color,
                index,
                scene["name"],
                index / scene["fps"],
                score_threshold=0.05,
            )
            gt_rows = scene["gt"].get(index + 1, [])
            frames.append(
                {
                    "preds": [
                        {"box": list(det.bbox.as_tuple()), "score": det.confidence}
                        for det in detections
                    ],
                    "gt": [
                        {
                            "id": row["id"],
                            "box": list(row["box"]),
                            "occluded": row["occluded_fraction"],
                        }
                        for row in gt_rows
                    ],
                }
            )
        payload.append({"scene": scene["name"], "fps": scene["fps"], "frames": frames})
    return payload


def evaluate_detection(records: list[dict], threshold: float) -> dict:
    predictions, ground_truth = [], []
    tp = fp = fn = small_total = small_hit = occluded_total = occluded_hit = 0
    for scene in records:
        for frame in scene["frames"]:
            preds = [row for row in frame["preds"] if row["score"] >= threshold]
            gt = frame["gt"]
            predictions.append(
                [MetricDetection(tuple(row["box"]), row["score"], 0) for row in preds]
            )
            ground_truth.append([GroundTruth(tuple(row["box"]), 0) for row in gt])
            iou = iou_matrix(
                np.asarray([row["box"] for row in preds]).reshape(-1, 4),
                np.asarray([row["box"] for row in gt]).reshape(-1, 4),
            )
            rows, cols = (
                linear_sum_assignment(-iou)
                if iou.size
                else (np.array([], dtype=int), np.array([], dtype=int))
            )
            matched = [
                (r, c)
                for r, c in zip(rows.tolist(), cols.tolist(), strict=True)
                if iou[r, c] >= 0.5
            ]
            matched_gt = {c for _, c in matched}
            tp += len(matched)
            fp += len(preds) - len(matched)
            fn += len(gt) - len(matched)
            for index, row in enumerate(gt):
                x1, y1, x2, y2 = row["box"]
                if min(x2 - x1, y2 - y1) < 32:
                    small_total += 1
                    small_hit += int(index in matched_gt)
                if row["occluded"] >= 0.3:
                    occluded_total += 1
                    occluded_hit += int(index in matched_gt)
    metrics = evaluate_detections(predictions, ground_truth, score_threshold=threshold).to_dict()
    return {
        "precision": round(tp / max(1, tp + fp), 6),
        "recall": round(tp / max(1, tp + fn), 6),
        "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "map50": metrics["map50"],
        "map50_95": metrics["map50_95"],
        "small_recall": round(small_hit / max(1, small_total), 6),
        "small_total": small_total,
        "occluded_recall": round(occluded_hit / max(1, occluded_total), 6),
        "occluded_total": occluded_total,
    }


def evaluate_tracking(records: list[dict], threshold: float, tracker_name: str) -> dict:
    base = load_config().tracker
    config = base if tracker_name == "default" else dataclasses.replace(base, **PERSISTENT)
    gt_frames, pred_frames = [], []
    stationary_total = stationary_hit = 0
    for scene in records:
        tracker = ByteTracker(config, source_id=scene["scene"])
        history: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
        gt_track: list[dict] = []
        pred_track: list[dict] = []
        for index, frame in enumerate(scene["frames"]):
            detections = [
                QDetection(
                    frame_id=index,
                    source_id=scene["scene"],
                    timestamp_s=index / scene["fps"],
                    bbox=__import__("qorgau.contracts", fromlist=["BoundingBox"]).BoundingBox(
                        *row["box"]
                    ),
                    class_id=2,
                    class_name="car",
                    confidence=row["score"],
                )
                for row in frame["preds"]
                if row["score"] >= threshold
            ]
            packet = FramePacket(
                frame_id=index,
                source_id=scene["scene"],
                timestamp_s=index / scene["fps"],
                monotonic_s=0.0,
                image=np.zeros((2, 2, 3), dtype=np.uint8),
                frame_index=index,
                timestamp_origin=TimestampOrigin.CONTAINER,
                session_id=f"v134-{tracker_name}",
            )
            tracks = tracker.update(detections, packet)
            pred_track.append(
                {
                    "ids": [track.track_id for track in tracks],
                    "boxes": [list(track.bbox.as_tuple()) for track in tracks],
                }
            )
            gt_track.append(
                {
                    "ids": [row["id"] for row in frame["gt"]],
                    "boxes": [row["box"] for row in frame["gt"]],
                }
            )
            iou = iou_matrix(
                np.asarray([row["box"] for row in frame["gt"]]).reshape(-1, 4),
                np.asarray([list(track.bbox.as_tuple()) for track in tracks]).reshape(-1, 4),
            )
            for row_index, row in enumerate(frame["gt"]):
                x1, y1, x2, y2 = row["box"]
                history[row["id"]].append((index, (x1 + x2) / 2, (y1 + y2) / 2))
                samples = history[row["id"]]
                if len(samples) >= 21:
                    past = next((sample for sample in samples if sample[0] >= index - 20), None)
                    if past is not None:
                        displacement = (
                            (samples[-1][1] - past[1]) ** 2 + (samples[-1][2] - past[2]) ** 2
                        ) ** 0.5
                        if displacement < 8.0:
                            stationary_total += 1
                            matched = bool(iou.size) and iou[row_index].max() >= 0.5
                            stationary_hit += int(matched)
        gt_frames.extend(gt_track)
        pred_frames.extend(pred_track)
    identity = idf1_global(gt_frames, pred_frames)
    return {
        **identity,
        "stationary_coverage": round(stationary_hit / max(1, stationary_total), 6),
        "stationary_frames": stationary_total,
        "tracker": tracker_name,
    }


def select_candidate(sweep: list[dict], precision_floor: float = 0.55) -> dict:
    eligible = [row for row in sweep if row["precision"] >= precision_floor]
    return max(eligible or sweep, key=lambda row: (row["f1"], row["map50"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "fresh", "all"), default="dev")
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--model", default=str(ROOT / "models" / "yolox_nano.onnx"))
    parser.add_argument("--output-dir", default=str(ROOT / "reports"))
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args(argv)

    import onnxruntime as ort

    from qorgau.vision.metrics import hardware_info

    work = Path(args.work_root)
    output_dir = Path(args.output_dir)
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])

    def load(dataset: str, name: str) -> dict:
        scene = prev.load_scene(work / dataset / "data" / name)
        if args.max_frames:
            scene["images"] = scene["images"][: args.max_frames]
        return scene

    candidate_path = output_dir / "v1_3_4-candidate.json"
    dev = [
        load("svmot-v1-2-dev", "seq_01_evening"),
        load("svmot-v1-2-dev", "seq_04_morning"),
        load("svmot-v1-private", "seq_22_morning"),
        load("svmot-v1-private", "seq_26_evening"),
    ]
    dev_bgr = collect(dev, session, "bgr", "candidate")
    sweep = []
    for threshold in THRESHOLDS:
        detection = evaluate_detection(dev_bgr, threshold)
        sweep.append({"threshold": threshold, **detection})
        print(
            json.dumps(
                {
                    "threshold": threshold,
                    "f1": detection["f1"],
                    "precision": detection["precision"],
                    "map50": detection["map50"],
                }
            )
        )
    selected = select_candidate(sweep)
    trackers = {}
    for name in ("default", "persistent_recovery"):
        trackers[name] = evaluate_tracking(dev_bgr, selected["threshold"], name)
        print(json.dumps({"tracker": name, **trackers[name]}))
    best_tracker = max(
        trackers, key=lambda name: (trackers[name]["idf1"], trackers[name]["stationary_coverage"])
    )
    candidate = {
        "frozen": True,
        "preprocessing": "BGR centered",
        "score_threshold": selected["threshold"],
        "tracker": best_tracker,
        "tracker_config": {} if best_tracker == "default" else PERSISTENT,
        "dev_metrics": selected,
        "dev_tracking": trackers[best_tracker],
        "sweep": sweep,
        "tracker_comparison": trackers,
        "hardware": hardware_info(),
    }
    candidate_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    print(f"candidate: {candidate_path}")

    result = {"dev": {"candidate": candidate}, "fresh": {}}
    if args.stage in ("fresh", "all"):
        fresh = prev.load_scene(work / "svmot-v1-2-fresh" / "data" / "seq_13_evening")
        fresh["images"] = fresh["images"][45:192]  # frozen pre-roll
        for label, color, threshold, tracker in (
            ("candidate_bgr", "bgr", selected["threshold"], best_tracker),
            ("production_rgb", "rgb", 0.35, "default"),
        ):
            records = collect([fresh], session, color, label)
            result["fresh"][label] = {
                "preprocessing": color,
                "score_threshold": threshold,
                "tracker": tracker,
                "detection": evaluate_detection(records, threshold),
                "tracking": evaluate_tracking(records, threshold, tracker),
            }
            print(
                json.dumps(
                    {
                        "label": label,
                        **result["fresh"][label]["detection"],
                        "idf1": result["fresh"][label]["tracking"]["idf1"],
                    }
                )
            )
        (output_dir / "v1_3_4-fresh.json").write_text(
            json.dumps(result["fresh"], indent=2) + "\n", encoding="utf-8"
        )
    (output_dir / "v1_3_4-dev.json").write_text(
        json.dumps(result["dev"], indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
