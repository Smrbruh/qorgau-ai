"""Convert a QORGAU dataset manifest (YOLOX labels) to COCO JSON for YOLOX training.

The official YOLOX COCO loader maps categories by their JSON id, so the four vehicle
categories use ids 0..3. Images keep absolute paths; no data is copied. The exporter
validates labels, rejects duplicate image paths/hashes and records scene ids so the
training run can prove evaluation isolation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CLASS_NAMES = ("car", "motorcycle", "bus", "truck")


def load_labels(label_path: Path, width: int, height: int) -> list[dict]:
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"bad label row in {label_path}: {line!r}")
        class_id = int(values[0])
        cx, cy, bw, bh = (float(value) for value in values[1:])
        if not 0 <= class_id < 4:
            raise ValueError(f"class id out of range in {label_path}: {class_id}")
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and bw > 0 and bh > 0):
            raise ValueError(f"label outside image in {label_path}: {line!r}")
        x = (cx - bw / 2) * width
        y = (cy - bh / 2) * height
        w = bw * width
        h = bh * height
        if x < -0.5 or y < -0.5 or x + w > width + 0.5 or y + h > height + 0.5:
            raise ValueError(f"box outside image in {label_path}: {line!r}")
        boxes.append(
            {
                "class_id": class_id,
                "bbox": [
                    round(max(0.0, x), 2),
                    round(max(0.0, y), 2),
                    round(min(w, width - x), 2),
                    round(min(h, height - y), 2),
                ],
            }
        )
    return boxes


def convert(split: str, images: list[dict], out: Path, seen: dict[str, str]) -> dict:
    payload = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": index, "name": name, "supercategory": "vehicle"}
            for index, name in enumerate(CLASS_NAMES)
        ],
    }
    annotation_id = 1
    small = 0
    for image_id, item in enumerate(images, start=1):
        path = Path(item["image"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"duplicate image bytes: {path} == {seen[digest]}")
        seen[digest] = str(path)
        width = int(item.get("width") or 0)
        height = int(item.get("height") or 0)
        if width <= 0 or height <= 0:
            raise ValueError(f"manifest image has no dimensions: {path}")
        payload["images"].append(
            {
                "id": image_id,
                "file_name": str(path.resolve()),
                "width": width,
                "height": height,
                "scene": item.get("scene", ""),
                "split": split,
            }
        )
        for box in load_labels(Path(item["label"]), width, height):
            x, y, w, h = box["bbox"]
            payload["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": box["class_id"],
                    "bbox": [x, y, w, h],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                }
            )
            annotation_id += 1
            if w * h < 32 * 32:
                small += 1
    target = out / f"annotations_{split}.json"
    target.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return {
        "split": split,
        "images": len(payload["images"]),
        "annotations": len(payload["annotations"]),
        "small_annotations": small,
        "path": str(target),
        "scenes": sorted({item["scene"] for item in payload["images"] if item["scene"]}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    splits = {name: [] for name in ("train", "val", "test")}
    for item in manifest["images"]:
        splits[item["split"]].append(item)
    report = {
        "source_manifest": str(Path(args.manifest).resolve()),
        "class_names": list(CLASS_NAMES),
        "splits": {},
    }
    seen: dict[str, str] = {}
    if not splits["train"]:
        raise SystemExit("training split is empty")
    for split, items in splits.items():
        if not items:
            continue
        report["splits"][split] = convert(split, items, out, seen)
    train_scenes = set(report["splits"]["train"]["scenes"])
    for split in ("val", "test"):
        if split in report["splits"]:
            overlap = train_scenes & set(report["splits"][split]["scenes"])
            if overlap:
                raise SystemExit(f"scene overlap between train and {split}: {sorted(overlap)[:5]}")
    (out / "coco_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                name: {key: value for key, value in split.items() if key != "path"}
                for name, split in report["splits"].items()
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
