"""V2.1.1 final-evaluation: download the reserved UVH images and compare ONNX models.

Run on the GPU instance after training/export (or on any machine with the artifacts):

    python scripts/v2_1_1_final_eval.py --work-dir datasets/uvh26 \
        --baseline models/yolox_nano.onnx \
        --finetuned YOLOX_outputs/qorgau_uvh26_4cls/best_onnx.onnx \
        --output artifacts/v2_1_1/final_metrics.json

The reserved final IDs come from `pilot_manifest.json`; they were never used in
training/validation. Images are downloaded once and hashed. Both models are evaluated
with the same 4-class definitions and the same metric implementation.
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
sys.path.insert(0, str(ROOT / "scripts"))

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
from qorgau.training.yolox_adapter import decoded_to_detections  # noqa: E402
from qorgau.vision.detector import YOLOXOnnxDetector  # noqa: E402
from v2_1_prepare_data import (  # noqa: E402
    build_coco,
    dhash,
    download_image,
    hamming,
    to_jpeg,
)

HF = "https://huggingface.co/datasets/iisc-aim/UVH-26/resolve/main"
BASELINE_MAP = {2: 0, 3: 1, 5: 2, 7: 3}


def prepare_final(work: Path, manifest_path: Path, val_json: Path) -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    val = json.loads(val_json.read_text(encoding="utf-8"))
    entries = manifest.get("final_eval", [])
    if not entries:
        raise SystemExit("pilot_manifest.json has no final_eval entries")
    image_dir = work / "final2017"
    image_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        target = image_dir / f"{entry['id']}.jpg"
        if target.is_file():
            continue
        raw = work / f"raw_final_{entry['id']}.png"
        download_image(entry["id"], entry["file_name"], "val", raw)
        to_jpeg(raw, target)
        raw.unlink(missing_ok=True)
        digest = dhash(cv2.imread(str(target)))
        training_hashes = (manifest.get("train", {}).get("dhash", [])
                           + manifest.get("val", {}).get("dhash", []))
        if any(hamming(digest, prior) <= 4 for prior in training_hashes):
            raise SystemExit(
                f"ABORT: final image {entry['id']} is a near-duplicate of train/val; "
                "final evaluation set is contaminated."
            )
    payload, stats = build_coco(val, {entry["id"] for entry in entries}, work, "final", "final")
    annotation = work / "annotations" / "annotations_final.json"
    annotation.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(json.dumps({"final_images": stats["images"], "annotations": stats["annotations"]}))
    return annotation


def baseline_predictions(path: Path, images: list[Path]):
    model = load_config(
        overrides={"model": {"confidence_threshold": 0.05, "low_confidence_threshold": 0.05}}
    )
    entry = load_manifest(model.model.resolved_manifest_path())[model.model.name]
    detector = YOLOXOnnxDetector(model.model, entry)
    detector.warmup(2)
    outputs = []
    latencies = []
    for index, image_path in enumerate(images):
        image = cv2.imread(str(image_path))
        packet = FramePacket(
            frame_id=index,
            source_id="uvh",
            timestamp_s=index / 30.0,
            monotonic_s=time.perf_counter(),
            image=image,
            frame_index=index,
            timestamp_origin=TimestampOrigin.CONTAINER,
        )
        started = time.perf_counter()
        detections = detector.detect(packet)
        latencies.append((time.perf_counter() - started) * 1000.0)
        rows = []
        for det in detections:
            mapped = BASELINE_MAP.get(det.class_id)
            if mapped is not None:
                rows.append(MetricDetection(tuple(det.bbox.as_tuple()), det.confidence, mapped))
        outputs.append(rows)
    return outputs, latencies


def finetuned_predictions(path: Path, images: list[Path]):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs, latencies = [], []
    for image_path in images:
        image = cv2.imread(str(image_path))
        height, width = image.shape[:2]
        scale = min(416 / width, 416 / height)
        resized = cv2.resize(image, (int(width * scale), int(height * scale)))
        canvas = np.full((416, 416, 3), 114, dtype=np.uint8)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
        started = time.perf_counter()
        raw = session.run(None, {input_name: tensor})[0]
        latencies.append((time.perf_counter() - started) * 1000.0)
        detections = decoded_to_detections(raw, threshold=0.05)
        rows = []
        for det in detections:
            box = det["box"]
            # restore top-left letterbox coordinates
            x1 = max(0.0, (box[0]) / scale)
            y1 = max(0.0, (box[1]) / scale)
            x2 = min(float(width), (box[2]) / scale)
            y2 = min(float(height), (box[3]) / scale)
            rows.append(MetricDetection((x1, y1, x2, y2), det["score"], det["runtime_class_id"]))
        outputs.append(rows)
    return outputs, latencies


def reference_coco(annotation: Path, predictions, image_ids) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(annotation))
    rows = []
    for image_id, preds in zip(image_ids, predictions, strict=True):
        for pred in preds:
            x1, y1, x2, y2 = pred.box
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if w <= 0 or h <= 0:
                continue
            rows.append(
                {
                    "image_id": int(image_id),
                    "category_id": int(pred.class_id),
                    "bbox": [x1, y1, w, h],
                    "score": float(pred.score),
                }
            )
    if not rows:
        return {"map50": 0.0, "map50_95": 0.0}
    dt = gt.loadRes(rows)
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {"map50": float(evaluator.stats[1]), "map50_95": float(evaluator.stats[0])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="datasets/uvh26")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--val-json", default=None)
    parser.add_argument("--baseline", default="models/yolox_nano.onnx")
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--output", default="artifacts/v2_1_1/final_metrics.json")
    args = parser.parse_args(argv)
    work = Path(args.work_dir)
    manifest = Path(args.manifest) if args.manifest else work / "pilot_manifest.json"
    val_json = Path(args.val_json) if args.val_json else work / "uvh_val.json"
    annotation = prepare_final(work, manifest, val_json)
    coco = json.loads(annotation.read_text(encoding="utf-8"))
    images = [work / "final2017" / f"{image['id']}.jpg" for image in coco["images"]]
    by_image: dict[int, list[GroundTruth]] = {}
    for annotation_row in coco["annotations"]:
        x, y, w, h = annotation_row["bbox"]
        by_image.setdefault(annotation_row["image_id"], []).append(
            GroundTruth((x, y, x + w, y + h), annotation_row["category_id"])
        )
    gt = [by_image.get(image["id"], []) for image in coco["images"]]
    baseline, baseline_latency = baseline_predictions(Path(args.baseline), images)
    finetuned, finetuned_latency = finetuned_predictions(Path(args.finetuned), images)
    image_ids = [image["id"] for image in coco["images"]]
    payload = {
        "final_images": len(images),
        "annotations": len(coco["annotations"]),
        "baseline": evaluate_detections(baseline, gt, score_threshold=0.05).to_dict(),
        "baseline_reference_coco": reference_coco(annotation, baseline, image_ids),
        "baseline_latency_mean_ms": round(statistics.fmean(baseline_latency), 2),
        "finetuned": evaluate_detections(finetuned, gt, score_threshold=0.05).to_dict(),
        "finetuned_reference_coco": reference_coco(annotation, finetuned, image_ids),
        "finetuned_latency_mean_ms": round(statistics.fmean(finetuned_latency), 2),
        "note": "Same 4-class GT and metric implementation; CPU ONNX, not N100-calibrated.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: payload[key] for key in ("final_images", "annotations", "baseline", "finetuned")},
            indent=2,
        )[:1500]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
