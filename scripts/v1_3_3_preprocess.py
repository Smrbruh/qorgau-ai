"""V1.3.3 paired preprocessing experiment on exposed SVMOT diagnostic scenes.

Four configurations, identical ONNX weights, frames, score threshold and tracker:

A RGB + centered letterbox (production)
B BGR + centered letterbox
C RGB + top-left letterbox
D BGR + top-left letterbox (official YOLOX)

Scenes: V1.2 development + V1 private (all previously exposed). The frozen V1.2 fresh
scene is deliberately **not** read. Metrics are diagnostic, not independent validation.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qorgau.config import load_config  # noqa: E402
from qorgau.contracts import (  # noqa: E402
    BoundingBox,
    Detection,
    FramePacket,
    TimestampOrigin,
)
from qorgau.training.metrics import (  # noqa: E402
    Detection as MetricDetection,
)
from qorgau.training.metrics import (  # noqa: E402
    GroundTruth,
    evaluate_detections,
)
from qorgau.training.preprocessing import (  # noqa: E402
    INPUT,
    VARIANTS,
    preprocess_variant,
)  # noqa: E402
from qorgau.vision.detector import (  # noqa: E402
    decode_yolox_output,
    nms,
)
from qorgau.vision.tracker import ByteTracker  # noqa: E402

VEHICLE_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
SCENES = ("svmot-v1-2-dev", "svmot-v1-private")


def load_gt(scene_dir: Path) -> dict[int, list[dict]]:
    rows: dict[int, list[dict]] = {}
    for line in (scene_dir / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        values = line.split(",")
        frame, track_id = int(values[0]), int(values[1])
        x, y, w, h = (float(v) for v in values[2:6])
        if w < 2 or h < 2:
            continue
        rows.setdefault(frame, []).append(
            {"id": track_id, "box": (x, y, x + w, y + h), "occluded_fraction": 0.0}
        )
    occlusion_path = scene_dir / "occlusion.json"
    if occlusion_path.is_file():
        for entry in json.loads(occlusion_path.read_text(encoding="utf-8")):
            frame = int(entry["frame_id"])
            for item in entry.get("objects", []):
                x, y, w, h = item["bbox"]
                area = max(1.0, w * h)
                covered = sum(
                    max(0.0, occ["occlusion_bbox"][2]) * max(0.0, occ["occlusion_bbox"][3])
                    for occ in item.get("occlusions", [])
                )
                fraction = min(1.0, covered / area)
                for row in rows.get(frame, []):
                    if row["id"] == int(item["object_id"]):
                        row["occluded_fraction"] = fraction
    return rows


def load_scene(scene_dir: Path) -> dict:
    info = {}
    for line in (scene_dir / "seqinfo.ini").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip()
    images = sorted((scene_dir / "img").glob("*.jpg"))
    return {
        "name": info.get("name", scene_dir.name),
        "fps": float(info.get("framerate", 30)),
        "width": int(info.get("imwidth", 1920)),
        "height": int(info.get("imheight", 1080)),
        "images": images,
        "gt": load_gt(scene_dir),
    }


def detect_frame(
    session,
    tensor,
    transform,
    variant_color,
    frame_id,
    source_id,
    timestamp_s,
    score_threshold: float = 0.25,
) -> list[Detection]:
    name = session.get_inputs()[0].name
    raw = session.run(None, {name: tensor})[0]
    boxes, scores = decode_yolox_output(
        raw, (INPUT, INPUT), num_classes=80, strides=(8, 16, 32), score_floor=0.05
    )
    keep = []
    for index in range(len(boxes)):
        class_id = int(np.argmax(scores[index]))
        score = float(scores[index][class_id])
        if score < score_threshold or class_id not in VEHICLE_NAMES:
            continue
        keep.append((index, class_id, score))
    if not keep:
        return []
    indices = [item[0] for item in keep]
    source_boxes = transform.to_source(boxes[indices])
    kept = nms(source_boxes, np.asarray([item[2] for item in keep]), 0.45)
    return [
        Detection(
            frame_id=frame_id,
            source_id=source_id,
            timestamp_s=timestamp_s,
            bbox=BoundingBox(*[float(v) for v in source_boxes[index]]),
            class_id=keep[index][1],
            class_name=VEHICLE_NAMES[keep[index][1]],
            confidence=keep[index][2],
        )
        for index in kept
    ]


def greedy_match(pred_boxes: np.ndarray, gt_boxes: np.ndarray, iou_threshold: float = 0.5):
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return []
    x1 = np.maximum(pred_boxes[:, None, 0], gt_boxes[None, :, 0])
    y1 = np.maximum(pred_boxes[:, None, 1], gt_boxes[None, :, 1])
    x2 = np.minimum(pred_boxes[:, None, 2], gt_boxes[None, :, 2])
    y2 = np.minimum(pred_boxes[:, None, 3], gt_boxes[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    area_g = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    union = area_p[:, None] + area_g[None, :] - inter
    iou = np.where(union > 0, inter / union, 0.0)
    pairs = sorted(
        ((iou[i, j], i, j) for i in range(len(pred_boxes)) for j in range(len(gt_boxes))),
        reverse=True,
    )
    used_p, used_g, matched = set(), set(), []
    for value, i, j in pairs:
        if value < iou_threshold:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matched.append((i, j))
    return matched


def run_variant(
    session, scenes: list[dict], variant: str, output_dir: Path, max_frames: int | None
) -> dict:
    color, padding = VARIANTS[variant]
    from collections import Counter, defaultdict

    tracker = None
    metric_predictions: list[list[MetricDetection]] = []
    metric_gt: list[list[GroundTruth]] = []
    tp = fp = fn = 0
    small_total = small_hit = occluded_total = occluded_hit = 0
    track_gt_frames = 0
    track_pred_frames = 0
    pair_votes: dict[int, Counter] = defaultdict(Counter)
    stationary_total = stationary_hit = 0
    latencies: list[float] = []
    for scene in scenes:
        tracker = ByteTracker(load_config().tracker, source_id=scene["name"])
        history: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
        frames = scene["images"][:max_frames] if max_frames else scene["images"]
        for frame_index, image_path in enumerate(frames):
            timestamp = frame_index / scene["fps"]
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            started = time.perf_counter()
            tensor, transform = preprocess_variant(image, color, padding)
            detections = detect_frame(
                session,
                tensor,
                transform,
                color,
                frame_index,
                f"{scene['name']}",
                timestamp,
            )
            latencies.append((time.perf_counter() - started) * 1000.0)
            gt_rows = scene["gt"].get(frame_index + 1, [])
            gt_boxes = np.asarray([row["box"] for row in gt_rows], dtype=np.float64).reshape(-1, 4)
            pred_boxes = np.asarray(
                [d.bbox.as_tuple() for d in detections], dtype=np.float64
            ).reshape(-1, 4)
            matched = greedy_match(pred_boxes, gt_boxes)
            matched_gt = {j for _, j in matched}
            tp += len(matched)
            fp += len(pred_boxes) - len(matched)
            fn += len(gt_boxes) - len(matched)
            metric_predictions.append(
                [
                    MetricDetection(tuple(pred_boxes[i]), float(detections[i].confidence), 0)
                    for i in range(len(pred_boxes))
                ]
            )
            metric_gt.append([GroundTruth(tuple(box), 0) for box in gt_boxes])
            for j, row in enumerate(gt_rows):
                width = row["box"][2] - row["box"][0]
                height = row["box"][3] - row["box"][1]
                if min(width, height) < 32 or width * height < 32 * 32:
                    small_total += 1
                    small_hit += int(j in matched_gt)
                if row["occluded_fraction"] >= 0.3:
                    occluded_total += 1
                    occluded_hit += int(j in matched_gt)
                history[row["id"]].append(
                    (
                        frame_index,
                        (row["box"][0] + row["box"][2]) / 2,
                        (row["box"][1] + row["box"][3]) / 2,
                    )
                )
                # Stationary: centre moved < 8 px over the previous 1 s (>= 20 frames).
                samples = history[row["id"]]
                if len(samples) >= 21:
                    past = next(
                        (sample for sample in samples if sample[0] >= frame_index - 20), None
                    )
                    if past is not None:
                        displacement = (
                            (samples[-1][1] - past[1]) ** 2 + (samples[-1][2] - past[2]) ** 2
                        ) ** 0.5
                        if displacement < 8.0:
                            stationary_total += 1
                            stationary_hit += int(j in matched_gt)
            packet = FramePacket(
                frame_id=frame_index,
                source_id=scene["name"],
                timestamp_s=timestamp,
                monotonic_s=time.perf_counter(),
                image=np.zeros((2, 2, 3), dtype=np.uint8),
                frame_index=frame_index,
                timestamp_origin=TimestampOrigin.CONTAINER,
                session_id=f"v133-{variant}",
            )
            tracks = tracker.update(detections, packet)
            track_pred_frames += len(tracks)
            track_gt_frames += len(gt_boxes)
            if tracks and gt_boxes.size:
                pred_track_boxes = np.asarray([t.bbox.as_tuple() for t in tracks], dtype=np.float64)
                pairs = greedy_match(pred_track_boxes, gt_boxes)
                for i, j in pairs:
                    pair_votes[gt_rows[j]["id"]][tracks[i].track_id] += 1
    # IDF1 approximation: map each GT id to its most frequently matched predicted id.
    mapping = {gt_id: counter.most_common(1)[0][0] for gt_id, counter in pair_votes.items()}
    # Recompute IDTP with the mapping (second pass over votes is already sufficient for
    # a greedy diagnostic: sum of the winning pair counts).
    idtp = sum(counter.most_common(1)[0][1] for counter in pair_votes.values())
    idf1 = 2 * idtp / max(1, track_gt_frames + track_pred_frames)
    detection = evaluate_detections(metric_predictions, metric_gt, score_threshold=0.25)
    metrics = detection.to_dict()
    latency = {
        "mean_ms": round(statistics.fmean(latencies), 3) if latencies else None,
        "median_ms": round(statistics.median(latencies), 3) if latencies else None,
        "p95_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 3)
        if latencies
        else None,
        "frames": len(latencies),
    }
    return {
        "variant": variant,
        "color": color,
        "padding": padding,
        "scenes": [scene["name"] for scene in scenes],
        "frames": len(latencies),
        "detection": {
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
            "operating_threshold": 0.25,
            "match_iou": 0.5,
        },
        "tracking": {
            "idf1_greedy": round(idf1, 6),
            "stationary_coverage": round(stationary_hit / max(1, stationary_total), 6),
            "stationary_frames": stationary_total,
            "tracker": "default ByteTrack, identical settings",
            "note": "IDF1 is a greedy diagnostic mapping, not the MOTChallenge metric.",
        },
        "latency": latency,
        "event_f1": {
            "status": "not_measured",
            "reason": "SVMOT has no zone/event annotations; stationary episodes "
            "would require an invented event label.",
        },
        "mapping_size": len(mapping),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-root", required=True, help="parent of svmot-v1-2-dev and svmot-v1-private"
    )
    parser.add_argument("--model", default=str(ROOT / "models" / "yolox_nano.onnx"))
    parser.add_argument("--output", default=str(ROOT / "reports" / "v1_3_3-preprocessing.json"))
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = parser.parse_args(argv)

    import onnxruntime as ort

    work = Path(args.work_root)
    scenes = []
    for dataset in SCENES:
        for scene_dir in sorted((work / dataset / "data").iterdir()):
            if (scene_dir / "seqinfo.ini").is_file():
                scenes.append(load_scene(scene_dir))
    if not scenes:
        raise SystemExit("no SVMOT scenes found")
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    results = {
        "label": "DIAGNOSTIC - previously exposed scenes, not independent validation",
        "model": str(Path(args.model).relative_to(ROOT)),
        "scenes": [scene["name"] for scene in scenes],
        "frames_per_scene": [len(scene["images"]) for scene in scenes],
        "max_frames": args.max_frames,
        "variants": {},
    }
    for variant in args.variants:
        payload = run_variant(session, scenes, variant, Path(args.output).parent, args.max_frames)
        results["variants"][variant] = payload
        print(
            json.dumps(
                {
                    "variant": variant,
                    **payload["detection"],
                    "latency": payload["latency"]["mean_ms"],
                    "idf1": payload["tracking"]["idf1_greedy"],
                    "coverage": payload["tracking"]["stationary_coverage"],
                }
            )
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
