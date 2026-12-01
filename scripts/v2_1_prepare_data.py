"""V2.1 GPU-side UVH-26 data preparation for the YOLOX pilot.

Runs on the GPU instance (not the Windows disk):
* downloads only the selected UVH train/val annotation JSONs and images;
* conservative 4-class mapping (ambiguous classes excluded);
* deterministic train/val/final-eval selection; diagnostic 40 excluded;
* dHash near-duplicate removal (Hamming <= 4);
* writes YOLOX COCO layout: annotations/, train2017/, val2017/;
* reserves an untouched final evaluation list (not downloaded here).

    python scripts/v2_1_prepare_data.py --work-dir datasets/uvh26 --plan-only
    python scripts/v2_1_prepare_data.py --work-dir datasets/uvh26
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HF = "https://huggingface.co/datasets/iisc-aim/UVH-26/resolve/main"
CATEGORY_MAP = {
    "Hatchback": 0,
    "Sedan": 0,
    "SUV": 0,
    "MUV": 0,
    "Van": 0,
    "Two-wheeler": 1,
    "Bus": 2,
    "Mini-bus": 2,
    "Truck": 3,
    "LCV": 3,
    # Excluded as ambiguous for a 4-class road-vehicle taxonomy:
    "Three-wheeler": None,
    "Tempo-traveller": None,
    "Other": None,
    "Bicycle": None,
}
CLASS_NAMES = ("car", "motorcycle", "bus", "truck")


def stable_order(ids: list[int]) -> list[int]:
    return sorted(ids, key=lambda value: hashlib.sha256(str(value).encode()).hexdigest())


def select_ids(coco: dict, count: int, exclude: set[int], min_boxes: int = 1) -> list[int]:
    per_image: dict[int, int] = {}
    for annotation in coco["annotations"]:
        if annotation.get("iscrowd", 0):
            continue
        per_image[annotation["image_id"]] = per_image.get(annotation["image_id"], 0) + 1
    candidates = [
        image["id"]
        for image in coco["images"]
        if image["id"] not in exclude and per_image.get(image["id"], 0) >= min_boxes
    ]
    return stable_order(candidates)[:count]


def dhash(image: np.ndarray, size: int = 8) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return int(a ^ b).bit_count()


def download(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 qorgau"})
    with urllib.request.urlopen(request, timeout=180) as response:
        target.write_bytes(response.read())


def download_image(image_id: int, file_name: str, split: str, target: Path) -> None:
    folders = ("000", "001", "002", "003", "004") if split == "train" else ("000", "001")
    last_error = None
    for folder in folders:
        url = f"{HF}/UVH-26-{split.capitalize()}/data/{folder}/{file_name}"
        try:
            download(url, target)
            return
        except Exception as exc:  # try next shard folder
            last_error = exc
    if last_error is not None:
        raise last_error


def to_jpeg(source: Path, target: Path, max_side: int = 1280) -> None:
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read {source}")
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        image = cv2.resize(
            image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
        )
    cv2.imwrite(str(target), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def build_coco(
    source: dict, ids: set[int], images_root: Path, split: str, suffix: str
) -> tuple[dict, dict]:
    names = {category["id"]: category["name"] for category in source["categories"]}
    allowed = set(ids)
    images = [
        {
            "id": image["id"],
            "file_name": f"{split}/{image['id']}.jpg",
            "width": image["width"],
            "height": image["height"],
            "license": 1,
        }
        for image in source["images"]
        if image["id"] in allowed
    ]
    annotations, excluded = [], 0
    for annotation in source["annotations"]:
        if annotation["image_id"] not in allowed or annotation.get("iscrowd", 0):
            continue
        mapped = CATEGORY_MAP.get(names.get(annotation["category_id"], ""))
        if mapped is None:
            excluded += 1
            continue
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": annotation["image_id"],
                "category_id": mapped,
                "bbox": annotation["bbox"],
                "area": annotation.get("area", annotation["bbox"][2] * annotation["bbox"][3]),
                "iscrowd": 0,
            }
        )
    payload = {
        "info": {"description": f"UVH-26 {split} subset, QORGAU 4-class"},
        "licenses": [
            {"id": 1, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}
        ],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": index, "name": name, "supercategory": "vehicle"}
            for index, name in enumerate(CLASS_NAMES)
        ],
    }
    return payload, {"images": len(images), "annotations": len(annotations), "excluded": excluded}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="datasets/uvh26")
    parser.add_argument("--train-json", default=None)
    parser.add_argument("--val-json", default=None)
    parser.add_argument("--train-images", type=int, default=1500)
    parser.add_argument("--val-images", type=int, default=300)
    parser.add_argument("--final-eval", type=int, default=200)
    parser.add_argument("--diagnostic-manifest", default="reports/v2_0-uvh-eval-manifest.json")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)

    work = Path(args.work_dir)
    annotations_dir = work / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    train_json = Path(args.train_json) if args.train_json else work / "uvh_train.json"
    val_json = Path(args.val_json) if args.val_json else work / "uvh_val.json"
    if not args.plan_only:
        if not train_json.is_file():
            download(f"{HF}/UVH-26-Train/UVH-26-MV-Train.json", train_json)
        if not val_json.is_file():
            download(f"{HF}/UVH-26-Val/UVH-26-MV-Val.json", val_json)
    if not train_json.is_file() or not val_json.is_file():
        raise SystemExit("annotation JSONs missing; run without --plan-only first")
    train_source = json.loads(train_json.read_text(encoding="utf-8"))
    val_source = json.loads(val_json.read_text(encoding="utf-8"))

    diagnostic_ids: set[int] = set()
    diagnostic_path = Path(args.diagnostic_manifest)
    if diagnostic_path.is_file():
        diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
        diagnostic_ids = {image["id"] for image in diagnostic["images"]}

    final_eval_ids = set(select_ids(val_source, args.final_eval, diagnostic_ids))
    val_ids = select_ids(val_source, args.val_images, diagnostic_ids | final_eval_ids)
    train_ids = select_ids(train_source, args.train_images, diagnostic_ids | final_eval_ids)

    manifest = {
        "dataset": "UVH-26",
        "license": "CC BY 4.0 (IISc grant); underlying Safe City imagery needs legal review",
        "camera_disjoint": False,
        "camera_metadata_present": False,
        "mapping": CATEGORY_MAP,
        "counts": {"train": len(train_ids), "val": len(val_ids), "final_eval": len(final_eval_ids)},
        "diagnostic_excluded": len(diagnostic_ids),
        "final_eval_ids": sorted(final_eval_ids),
        "final_eval": [
            {"id": image["id"], "file_name": image["file_name"]}
            for image in sorted(val_source["images"], key=lambda item: item["id"])
            if image["id"] in final_eval_ids
        ],
        "diagnostic_ids": sorted(diagnostic_ids),
        "near_duplicates_removed": [],
    }

    split_hashes: dict[str, list[int]] = {"train": [], "val": []}
    global_hashes: list[int] = []
    for split, ids, source in (("train", train_ids, train_source), ("val", val_ids, val_source)):
        payload, stats = build_coco(source, set(ids), work, split, split)
        (annotations_dir / f"annotations_{split}.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
        manifest[split] = stats
        if args.plan_only:
            continue
        target_dir = work / f"{split}2017"
        target_dir.mkdir(parents=True, exist_ok=True)
        by_id = {image["id"]: image for image in source["images"]}
        kept = 0
        kept_ids: set[int] = set()
        for image_id in ids:
            image_meta = by_id[image_id]
            raw = work / f"raw_{split}_{image_id}.png"
            target = target_dir / f"{image_id}.jpg"
            if not target.is_file():
                download_image(image_id, image_meta["file_name"], split, raw)
                image = cv2.imread(str(raw), cv2.IMREAD_COLOR)
                if image is None:
                    raw.unlink(missing_ok=True)
                    continue
                digest = dhash(image)
                if any(hamming(digest, prior) <= 4 for prior in global_hashes):
                    manifest["near_duplicates_removed"].append(
                        {"image_id": image_id, "split": split}
                    )
                    raw.unlink(missing_ok=True)
                    continue
                global_hashes.append(digest)
                split_hashes[split].append(digest)
                to_jpeg(raw, target)
                raw.unlink(missing_ok=True)
            kept += 1
            kept_ids.add(image_id)
        manifest[split]["images_kept"] = kept
        payload, stats = build_coco(source, kept_ids, work, split, split)
        manifest[split] = {**stats, "images_kept": kept,
                          "dhash": split_hashes[split]}
        (annotations_dir / f"annotations_{split}.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )

    (work / "pilot_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "counts",
                    "diagnostic_excluded",
                    "near_duplicates_removed",
                    "train",
                    "val",
                )
            },
            indent=2,
        )[:1200]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
