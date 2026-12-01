"""Open Images vehicle-subset acquisition planner (V1.3.1 audit).

Open Images is the only large corpus in our inventory whose images are CC BY 2.0 and
annotations CC BY 4.0, so it is the commercial-safe candidate. Two honest limits are
recorded in every plan:

1. Open Images does not ship a per-image license field in its annotation CSV, so
   image-level license verification is **not** possible from the official metadata;
   a human must review before commercial training.
2. It is a generic web-image corpus, not traffic-camera footage. There are no
   physical scenes, so splits are image-level, not scene-disjoint.

The planner selects small, annotated vehicle instances and writes a download plan.
It never downloads by default; ``--execute`` requires an explicit flag and a limit.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path

VEHICLE_CLASSES = {
    "/m/0k4j": "Car",
    "/m/0h2mp": "Truck",
    "/m/01bjv": "Bus",
    "/m/04_sv": "Motorcycle",
}
BASE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"


def load_class_names(path: Path) -> dict[str, str]:
    names = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) >= 2:
                names[row[0]] = row[1]
    return names


def plan(args: argparse.Namespace) -> dict:
    classes = load_class_names(Path(args.class_descriptions))
    for code, expected in VEHICLE_CLASSES.items():
        if classes.get(code, "").lower() != expected.lower():
            raise SystemExit(f"class description mismatch for {code}: {classes.get(code)}")

    images: dict[str, dict] = {}
    with Path(args.annotations).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            code = row["LabelName"]
            if code not in VEHICLE_CLASSES:
                continue
            if float(row.get("Confidence", "1")) < args.min_confidence:
                continue
            image_id = row["ImageID"]
            entry = images.setdefault(
                image_id,
                {"image_id": image_id, "split": args.split, "boxes": [], "classes": set()},
            )
            if len(entry["boxes"]) >= args.max_boxes_per_image:
                continue
            xmin, xmax = float(row["XMin"]), float(row["XMax"])
            ymin, ymax = float(row["YMin"]), float(row["YMax"])
            width, height = xmax - xmin, ymax - ymin
            area = width * height
            entry["boxes"].append(
                {
                    "class": VEHICLE_CLASSES[code],
                    "cx": round((xmin + xmax) / 2, 6),
                    "cy": round((ymin + ymax) / 2, 6),
                    "w": round(width, 6),
                    "h": round(height, 6),
                    "small": bool(
                        width * args.image_width < args.small_px
                        or height * args.image_height < args.small_px
                    ),
                }
            )
            entry["classes"].add(VEHICLE_CLASSES[code])
            entry["area_fraction"] = entry.get("area_fraction", 0.0) + area

    selected = []
    for entry in images.values():
        if len(entry["boxes"]) < args.min_vehicles:
            continue
        if args.require_multiple_classes and len(entry["classes"]) < 2:
            continue
        entry["classes"] = sorted(entry["classes"])
        selected.append(entry)
    selected.sort(key=lambda item: (-len(item["boxes"]), item["image_id"]))
    selected = selected[: args.limit]
    for entry in selected:
        entry["url"] = BASE_URL.format(split=entry["split"], image_id=entry["image_id"])
        entry["license_status"] = "unverified_per_image"
    small = sum(1 for entry in selected for box in entry["boxes"] if box["small"])
    total_boxes = sum(len(entry["boxes"]) for entry in selected)
    result = {
        "dataset": "Open Images V7 (vehicle subset plan)",
        "annotations_license": "CC BY 4.0",
        "images_license": "CC BY 2.0 (corpus-level claim by Google)",
        "image_level_license_verified": False,
        "scene_disjoint": False,
        "traffic_camera_relevance": (
            "generic web images; NOT surveillance footage and not scene-disjoint"
        ),
        "split": args.split,
        "images": len(selected),
        "boxes": total_boxes,
        "small_boxes": small,
        "selected": selected,
        "execute": bool(args.execute),
        "notes": [
            "No per-image license metadata is available; human review is required "
            "before commercial training.",
            "Generic image corpus; do not describe it as traffic-camera footage.",
            "Image-level selection only; physical-scene-disjoint splits require a "
            "sequence dataset with per-scene ids (see docs/v1_3-dataset-inventory.md).",
        ],
    }
    if args.execute:
        if not args.i_have_license_review:
            raise SystemExit("--execute requires --i-have-license-review")
        destination = Path(args.output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        for entry in selected:
            target = destination / f"{entry['image_id']}.jpg"
            if target.exists():
                continue
            with urllib.request.urlopen(entry["url"], timeout=30) as response:
                target.write_bytes(response.read())
        result["downloaded"] = len(selected)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations", required=True, help="Open Images train-annotations-bbox.csv"
    )
    parser.add_argument(
        "--class-descriptions", required=True, help="Open Images class-descriptions-boxable.csv"
    )
    parser.add_argument("--split", default="train", choices=("train", "validation", "test"))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--min-vehicles", type=int, default=1)
    parser.add_argument("--max-boxes-per-image", type=int, default=30)
    parser.add_argument("--min-confidence", type=float, default=0.6)
    parser.add_argument("--small-px", type=float, default=32.0)
    parser.add_argument("--image-width", type=float, default=1024.0)
    parser.add_argument("--image-height", type=float, default=768.0)
    parser.add_argument("--require-multiple-classes", action="store_true")
    parser.add_argument("--output", default="datasets/openimages_plan.json")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--i-have-license-review", action="store_true")
    parser.add_argument("--output-dir", default="datasets/openimages")
    args = parser.parse_args(argv)
    result = plan(args)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "images",
                    "boxes",
                    "small_boxes",
                    "image_level_license_verified",
                    "scene_disjoint",
                    "execute",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
