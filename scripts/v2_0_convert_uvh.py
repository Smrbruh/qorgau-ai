"""Convert UVH-26 COCO annotations to the 4-class QORGAU taxonomy for YOLOX.

Mapping (documented, lossy):
    car        <- Hatchback, Sedan, SUV, MUV, Van
    motorcycle <- Two-wheeler, Three-wheeler
    bus        <- Bus, Mini-bus, Tempo-traveller
    truck      <- Truck, LCV, Other
    excluded   <- Bicycle (not a motor vehicle for this task)

UVH-26 annotations carry no camera id, so splits are image-level; `camera_disjoint`
is explicitly false. Images are not copied; the output references paths under
``--data-root``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CLASS_NAMES = ("car", "motorcycle", "bus", "truck")
UVH_CATEGORY_MAP = {
    "Hatchback": 0,
    "Sedan": 0,
    "SUV": 0,
    "MUV": 0,
    "Van": 0,
    "Two-wheeler": 1,
    "Three-wheeler": 1,
    "Bus": 2,
    "Mini-bus": 2,
    "Tempo-traveller": 2,
    "Truck": 3,
    "LCV": 3,
    "Other": 3,
    "Bicycle": None,
}


def convert(coco: dict, data_root: str) -> tuple[dict, dict]:
    names = {category["id"]: category["name"] for category in coco["categories"]}
    output = {
        "info": {"description": "UVH-26 remapped to QORGAU 4-class taxonomy"},
        "licenses": [
            {"id": 1, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}
        ],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": index, "name": name, "supercategory": "vehicle"}
            for index, name in enumerate(CLASS_NAMES)
        ],
    }
    counts = {name: 0 for name in CLASS_NAMES}
    excluded = 0
    for image in coco["images"]:
        output["images"].append(
            {
                "id": image["id"],
                "file_name": f"{data_root.rstrip('/')}/{image['file_name']}",
                "width": image["width"],
                "height": image["height"],
                "license": image.get("license", 1),
            }
        )
    for annotation in coco["annotations"]:
        name = names.get(annotation["category_id"], "")
        mapped = UVH_CATEGORY_MAP.get(name)
        if mapped is None:
            excluded += 1
            continue
        if annotation.get("iscrowd", 0):
            continue
        output["annotations"].append(
            {
                "id": len(output["annotations"]) + 1,
                "image_id": annotation["image_id"],
                "category_id": mapped,
                "bbox": annotation["bbox"],
                "area": annotation.get("area", annotation["bbox"][2] * annotation["bbox"][3]),
                "iscrowd": 0,
            }
        )
        counts[CLASS_NAMES[mapped]] += 1
    stats = {
        "images": len(output["images"]),
        "annotations": len(output["annotations"]),
        "class_counts": counts,
        "excluded_bicycle_or_unknown": excluded,
    }
    return output, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-root", default="UVH-26")
    parser.add_argument("--split", default="val")
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": "UVH-26",
        "license": "CC BY 4.0",
        "camera_disjoint": False,
        "camera_metadata_present": False,
        "split": args.split,
        "class_mapping": UVH_CATEGORY_MAP,
        "splits": {},
    }
    for path in args.coco:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        converted, stats = convert(payload, args.data_root)
        target = output_dir / f"annotations_{args.split}.json"
        target.write_text(json.dumps(converted) + "\n", encoding="utf-8")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        report["splits"][args.split] = {
            "source": str(path),
            **stats,
            "output": str(target),
            "sha256": digest,
        }
    (output_dir / "uvh26_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["splits"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
