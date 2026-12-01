"""V1.3 dataset preparation: license gate, conversion, dedup and scene-disjoint splits.

COCO-style annotations -> YOLOX label files (4 vehicle classes) without copying
images (paths stay absolute, which keeps the 2 GB disk budget intact).

Commands:

    python scripts/v1_3_dataset.py prepare \
        --coco annotations/instances_train2017.json --images images/train2017 \
        --out datasets/vehicles --name openimages-vehicles \
        --license "CC BY 4.0 annotations" --commercial-use \
        --scene-regex "^([^/]+)/" --seed 20261201

    python scripts/v1_3_dataset.py verify --manifest datasets/vehicles/dataset_manifest.json \
        --eval-manifest datasets/eval/dataset_manifest.json

A manifest with ``commercial_use: false`` is rejected unless ``--research-only`` is
given. Evaluation scene overlap aborts verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

VEHICLE_MAP = {3: 0, 4: 1, 6: 2, 8: 3}  # COCO category id -> 4-class vehicle index
CLASS_NAMES = ("car", "motorcycle", "bus", "truck")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def scene_key(relative: str, pattern: str | None) -> str:
    if pattern:
        match = re.search(pattern, relative)
        if not match:
            raise SystemExit(f"scene regex did not match: {relative}")
        return match.group(1)
    return relative.split("/")[0]


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require_license(manifest: dict, research_only: bool) -> None:
    for field in ("name", "license", "commercial_use", "source_url"):
        if field not in manifest:
            raise SystemExit(f"dataset manifest is missing '{field}'")
    if not manifest["commercial_use"] and not research_only:
        raise SystemExit(
            f"dataset '{manifest['name']}' is non-commercial ({manifest['license']}); "
            "pass --research-only to use it for research, or choose a commercial-safe "
            "dataset (see docs/v1_3-dataset-inventory.md)"
        )


def prepare(args: argparse.Namespace) -> int:
    coco_path = Path(args.coco)
    images_dir = Path(args.images)
    if not coco_path.is_file():
        raise SystemExit(f"annotations not found: {coco_path}")
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    categories = {item["id"]: item for item in data.get("categories", [])}
    for category_id in VEHICLE_MAP:
        if category_id not in categories:
            raise SystemExit(f"COCO category id {category_id} missing from annotation file")

    annotations: dict[int, list[dict]] = {}
    for annotation in data.get("annotations", []):
        if annotation.get("iscrowd", 0):
            continue
        category_id = int(annotation.get("category_id", -1))
        if category_id not in VEHICLE_MAP:
            continue
        annotations.setdefault(int(annotation["image_id"]), []).append(annotation)

    out = Path(args.out)
    labels_dir = out / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "name": args.name,
        "license": args.license,
        "license_url": args.license_url,
        "source_url": args.source_url,
        "commercial_use": bool(args.commercial_use),
        "research_only": bool(args.research_only),
        "class_names": list(CLASS_NAMES),
        "created_utc": args.created_utc,
        "scene_regex": args.scene_regex,
        "seed": args.seed,
        "images": [],
        "splits": {"train": [], "val": [], "test": []},
        "duplicates": [],
        "stats": {},
    }

    seen_hashes: dict[str, str] = {}
    scenes: dict[str, dict] = {}
    kept = 0
    for image in sorted(data.get("images", []), key=lambda item: item["file_name"]):
        image_id = int(image["id"])
        items = annotations.get(image_id, [])
        if not items and not args.keep_empty:
            continue
        width, height = int(image["width"]), int(image["height"])
        if width <= 0 or height <= 0:
            continue
        source_path = (images_dir / image["file_name"]).resolve()
        relative = image["file_name"].replace("\\", "/")
        key = scene_key(relative, args.scene_regex)
        if not source_path.is_file():
            if args.require_images:
                raise SystemExit(f"image missing: {source_path}")
            continue
        digest = sha256_file(source_path)
        if digest in seen_hashes:
            manifest["duplicates"].append(
                {"file_name": relative, "duplicate_of": seen_hashes[digest]}
            )
            continue
        seen_hashes[digest] = relative

        label_lines: list[str] = []
        small = 0
        for annotation in items:
            x, y, w, h = (float(v) for v in annotation["bbox"])
            if w < args.min_box or h < args.min_box:
                continue
            x1 = max(0.0, min(x, width - 1.0))
            y1 = max(0.0, min(y, height - 1.0))
            x2 = max(x1 + 1.0, min(x + w, float(width)))
            y2 = max(y1 + 1.0, min(y + h, float(height)))
            w, h = x2 - x1, y2 - y1
            class_index = VEHICLE_MAP[int(annotation["category_id"])]
            cx, cy = (x1 + w / 2.0) / width, (y1 + h / 2.0) / height
            label_lines.append(f"{class_index} {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}")
            if math.sqrt(w * h) < 32.0:
                small += 1
        if not label_lines:
            continue
        label_path = labels_dir / f"{key}_{image_id:012d}.txt"
        label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
        manifest["images"].append(
            {
                "image": str(source_path),
                "label": str(label_path),
                "scene": key,
                "sha256": digest,
                "width": width,
                "height": height,
                "boxes": len(label_lines),
                "small_boxes": small,
            }
        )
        scenes.setdefault(key, []).append(relative)
        kept += 1
        if args.limit and kept >= args.limit:
            break

    if not manifest["images"]:
        raise SystemExit("no usable images found; check --images and annotation ids")
    assigned = sorted(scenes)
    random.Random(args.seed).shuffle(assigned)
    total = len(assigned)
    n_train = max(1, round(total * args.train_ratio))
    n_val = max(1, round(total * args.val_ratio)) if total >= 3 else 0
    split_of = {}
    for index, key in enumerate(assigned):
        split_of[key] = "train" if index < n_train else "val" if index < n_train + n_val else "test"
    for image in manifest["images"]:
        image["split"] = split_of[image["scene"]]
        manifest["splits"][image["split"]].append(image["image"])

    for split in ("train", "val", "test"):
        (out / f"{split}.txt").write_text(
            "\n".join(manifest["splits"][split]) + ("\n" if manifest["splits"][split] else ""),
            encoding="utf-8",
        )
    require_license(manifest, args.research_only)
    manifest["stats"] = {
        "images": len(manifest["images"]),
        "boxes": sum(image["boxes"] for image in manifest["images"]),
        "small_boxes": sum(image["small_boxes"] for image in manifest["images"]),
        "scenes": total,
        "split_scenes": {
            split: len({image["scene"] for image in manifest["images"] if image["split"] == split})
            for split in ("train", "val", "test")
        },
        "duplicates_removed": len(manifest["duplicates"]),
    }
    (out / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["stats"], indent=2))
    return 0


def verify(args: argparse.Namespace) -> int:
    manifest = load_manifest(Path(args.manifest))
    require_license(manifest, research_only=False)
    problems: list[str] = []
    if args.eval_manifest:
        evaluation = load_manifest(Path(args.eval_manifest))
        train_scenes = {image["scene"] for image in manifest["images"]}
        eval_scenes = {image["scene"] for image in evaluation["images"]}
        overlap = train_scenes & eval_scenes
        if overlap:
            problems.append(f"scene overlap with evaluation: {sorted(overlap)[:5]}")
        train_hashes = {image["sha256"] for image in manifest["images"]}
        eval_hashes = {image["sha256"] for image in evaluation["images"]}
        if train_hashes & eval_hashes:
            problems.append("image hash overlap with evaluation")
    for split in ("train", "val", "test"):
        for image in manifest["images"]:
            if image["split"] == split and not Path(image["label"]).is_file():
                problems.append(f"missing label: {image['label']}")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(
        f"manifest OK: {manifest['stats']['images']} images, "
        f"commercial_use={manifest['commercial_use']}"
    )
    return 0


def audit(args: argparse.Namespace) -> int:
    manifest = load_manifest(Path(args.manifest))
    try:
        require_license(manifest, research_only=False)
        status = "commercial-ok"
    except SystemExit as exc:
        status = f"restricted: {exc}"
    print(
        json.dumps(
            {
                "name": manifest["name"],
                "license": manifest["license"],
                "status": status,
                "stats": manifest.get("stats", {}),
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--coco", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--license", required=True)
    p.add_argument("--license-url", default="")
    p.add_argument("--source-url", required=True)
    p.add_argument("--commercial-use", action="store_true")
    p.add_argument("--research-only", action="store_true")
    p.add_argument("--scene-regex", default=None)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--min-box", type=float, default=2.0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--keep-empty", action="store_true")
    p.add_argument("--require-images", action="store_true")
    p.add_argument("--created-utc", default="")
    p.set_defaults(func=prepare)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    v.add_argument("--eval-manifest", default=None)
    v.set_defaults(func=verify)
    a = sub.add_parser("audit")
    a.add_argument("--manifest", required=True)
    a.set_defaults(func=audit)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
