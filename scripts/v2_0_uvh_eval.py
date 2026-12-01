"""V2.0 UVH-26 bounded evaluation: freeze a val subset and measure production YOLOX.

Downloads only the selected UVH-26 validation images (no bulk), writes a frozen
manifest with SHA-256 hashes, then evaluates the production YOLOX-Nano. The 14 UVH
vehicle classes are mapped to one class-agnostic vehicle label for detection metrics;
occlusion is approximated from overlapping GT boxes (UVH-26 has no occlusion flags).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qorgau.config import load_config  # noqa: E402
from qorgau.contracts import FramePacket, TimestampOrigin  # noqa: E402
from qorgau.models import load_manifest  # noqa: E402
from qorgau.training.metrics import (  # noqa: E402
    Detection as MetricDetection,
)
from qorgau.training.metrics import (  # noqa: E402
    GroundTruth,
    evaluate_detections,
)
from qorgau.vision.detector import YOLOXOnnxDetector  # noqa: E402

BASE = (
    "https://huggingface.co/datasets/iisc-aim/UVH-26/resolve/main/UVH-26-Val/data/{folder}/{name}"
)


def select_images(coco: dict, limit: int) -> list[dict]:
    by_image: dict[int, list] = {}
    for annotation in coco["annotations"]:
        if annotation.get("iscrowd", 0):
            continue
        by_image.setdefault(annotation["image_id"], []).append(annotation)
    candidates = [image for image in coco["images"] if len(by_image.get(image["id"], [])) >= 2]
    candidates.sort(key=lambda image: hashlib.sha256(str(image["id"]).encode()).hexdigest())
    selected = []
    for image in candidates[:limit]:
        selected.append(
            {
                "id": image["id"],
                "file_name": image["file_name"],
                "width": image["width"],
                "height": image["height"],
                "annotations": by_image[image["id"]],
            }
        )
    return selected


def download(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 qorgau-research"})
    with urllib.request.urlopen(request, timeout=120) as response:
        target.write_bytes(response.read())


def occlusion_fraction(box, others) -> float:
    x1, y1, x2, y2 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    covered = np.zeros((max(1, int(y2 - y1)), max(1, int(x2 - x1))), dtype=bool)
    for other in others:
        ox1, oy1 = other[0], other[1]
        ox2, oy2 = ox1 + other[2], oy1 + other[3]
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        covered[int(iy1 - y1) : int(iy2 - y1), int(ix1 - x1) : int(ix2 - x1)] = True
    return float(covered.mean())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", default=str(ROOT / "artifacts" / "v2_0" / "uvh_val_mv.json"))
    parser.add_argument("--images-dir", default=str(ROOT / "artifacts" / "v2_0" / "uvh_val_images"))
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--manifest", default=str(ROOT / "reports" / "v2_0-uvh-eval-manifest.json"))
    parser.add_argument("--output", default=str(ROOT / "reports" / "v2_0-uvh-results.json"))
    args = parser.parse_args(argv)

    coco = json.loads(Path(args.coco).read_text(encoding="utf-8"))
    images = select_images(coco, args.limit)
    image_dir = Path(args.images_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": "UVH-26 validation (UVH-26-MV-Val), bounded subset",
        "license": "CC BY 4.0 (dataset); underlying Bengaluru Safe City camera imagery",
        "source": "https://huggingface.co/datasets/iisc-aim/UVH-26",
        "selection": f"deterministic SHA-256 order of image id, >=2 GT boxes, first {args.limit}",
        "camera_metadata": "not present in annotation JSON; image-level split only",
        "images": [],
    }
    for image in images:
        target = image_dir / image["file_name"]
        if not target.is_file():
            last_error = None
            for folder in ("000", "001"):
                try:
                    download(BASE.format(folder=folder, name=image["file_name"]), target)
                    last_error = None
                    break
                except Exception as exc:  # images live in one of two folders
                    last_error = exc
            if last_error is not None:
                raise last_error
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        manifest["images"].append(
            {
                "id": image["id"],
                "file_name": image["file_name"],
                "sha256": digest,
                "width": image["width"],
                "height": image["height"],
                "annotations": len(image["annotations"]),
            }
        )
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    config = load_config(
        overrides={
            "model": {"confidence_threshold": 0.05, "low_confidence_threshold": 0.05},
        }
    )
    entry = load_manifest(config.model.resolved_manifest_path())[config.model.name]
    detector = YOLOXOnnxDetector(config.model, entry)
    detector.warmup(2)

    predictions, ground_truth = [], []
    latencies: list[float] = []
    small_total = small_hit = occluded_total = occluded_hit = 0
    tp = fp = fn = 0
    for index, image_meta in enumerate(images):
        image = cv2.imread(str(image_dir / image_meta["file_name"]), cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        packet = FramePacket(
            frame_id=index,
            source_id="uvh26",
            timestamp_s=index / 30.0,
            monotonic_s=time.perf_counter(),
            image=image,
            frame_index=index,
            timestamp_origin=TimestampOrigin.CONTAINER,
        )
        started = time.perf_counter()
        detections = detector.detect(packet)
        latencies.append((time.perf_counter() - started) * 1000.0)
        boxes = [list(det.bbox.as_tuple()) for det in detections]
        scores = [det.confidence for det in detections]
        predictions.append(
            [
                MetricDetection(tuple(box), float(score), 0)
                for box, score in zip(boxes, scores, strict=True)
            ]
        )
        gt_boxes = []
        for annotation in image_meta["annotations"]:
            x, y, w, h = annotation["bbox"]
            if w < 2 or h < 2:
                continue
            gt_boxes.append((x, y, w, h))
        ground_truth.append([GroundTruth((x, y, x + w, y + h), 0) for x, y, w, h in gt_boxes])
        # Operating point at production threshold 0.35, greedy IoU match.
        preds = [(box, score) for box, score in zip(boxes, scores, strict=True) if score >= 0.35]
        iou = np.zeros((len(preds), len(gt_boxes)))
        for i, (box, _score) in enumerate(preds):
            for j, (x, y, w, h) in enumerate(gt_boxes):
                gx1, gy1, gx2, gy2 = x, y, x + w, y + h
                ix1, iy1 = max(box[0], gx1), max(box[1], gy1)
                ix2, iy2 = min(box[2], gx2), min(box[3], gy2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = (box[2] - box[0]) * (box[3] - box[1]) + w * h - inter
                iou[i, j] = inter / union if union > 0 else 0.0
        used_p, used_g = set(), set()
        for _value, i, j in sorted(
            ((iou[i, j], i, j) for i in range(len(preds)) for j in range(len(gt_boxes))),
            reverse=True,
        ):
            if _value < 0.5 or i in used_p or j in used_g:
                continue
            used_p.add(i)
            used_g.add(j)
        tp += len(used_p)
        fp += len(preds) - len(used_p)
        fn += len(gt_boxes) - len(used_g)
        for j, box in enumerate(gt_boxes):
            if min(box[2], box[3]) < 32:
                small_total += 1
                small_hit += int(j in used_g)
            if (
                occlusion_fraction(box, [other for k, other in enumerate(gt_boxes) if k != j])
                >= 0.3
            ):
                occluded_total += 1
                occluded_hit += int(j in used_g)

    metrics = evaluate_detections(predictions, ground_truth, score_threshold=0.05).to_dict()
    latency = {
        "mean_ms": round(statistics.fmean(latencies), 2),
        "p95_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2),
        "frames": len(latencies),
    }
    result = {
        "dataset": "UVH-26 validation subset",
        "images": len(images),
        "annotations": sum(len(image["annotations"]) for image in images),
        "model": "production YOLOX-Nano (COCO, RGB centered)",
        "metrics": metrics,
        "operating_point": {
            "threshold": 0.35,
            "precision": round(tp / max(1, tp + fp), 6),
            "recall": round(tp / max(1, tp + fn), 6),
            "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 6),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        },
        "small_recall": round(small_hit / max(1, small_total), 6),
        "small_total": small_total,
        "occluded_recall_proxy": round(occluded_hit / max(1, occluded_total), 6),
        "occluded_total": occluded_total,
        "occlusion_definition": "GT box >=30% covered by another GT box (proxy; no UVH flags)",
        "latency": latency,
        "notes": [
            "Class-agnostic vehicle evaluation: all 14 UVH classes mapped to one label.",
            "No camera metadata in the annotation JSON; this is image-level, not camera-disjoint.",
            "DAMO-YOLO-T could not be run: PyTorch checkpoint only, no ONNX, upstream code required.",
        ],
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "images",
                    "annotations",
                    "metrics",
                    "operating_point",
                    "small_recall",
                    "occluded_recall_proxy",
                    "latency",
                )
            },
            indent=2,
        )[:1600]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
