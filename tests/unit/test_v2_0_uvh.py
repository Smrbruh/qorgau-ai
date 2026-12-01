"""V2.0 UVH-26 conversion: class mapping, bicycle exclusion and split metadata."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v2_0_convert_uvh.py"
NAMES = [
    "Hatchback",
    "Sedan",
    "SUV",
    "MUV",
    "Bus",
    "Truck",
    "Three-wheeler",
    "Two-wheeler",
    "LCV",
    "Mini-bus",
    "Tempo-traveller",
    "Bicycle",
    "Van",
    "Other",
]


def build(tmp_path: Path) -> Path:
    coco = {
        "images": [
            {"id": 1, "file_name": "a.png", "width": 1920, "height": 1080, "license": 1},
        ],
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(NAMES)],
        "annotations": [
            {
                "id": index + 1,
                "image_id": 1,
                "category_id": index + 1,
                "bbox": [10, 10, 30, 30],
                "area": 900,
                "iscrowd": 0,
            }
            for index in range(len(NAMES))
        ],
    }
    path = tmp_path / "uvh.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    return path


def test_conversion_maps_14_classes_to_4_and_excludes_bicycle(tmp_path):
    coco = build(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--coco",
            str(coco),
            "--output-dir",
            str(tmp_path / "out"),
            "--data-root",
            "UVH-26-Val/data",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    converted = json.loads((tmp_path / "out" / "annotations_val.json").read_text())
    manifest = json.loads((tmp_path / "out" / "uvh26_manifest.json").read_text())
    assert [category["name"] for category in converted["categories"]] == [
        "car",
        "motorcycle",
        "bus",
        "truck",
    ]
    # 15 mapped annotations; bicycle excluded.
    assert len(converted["annotations"]) == 13
    assert manifest["camera_disjoint"] is False
    assert manifest["camera_metadata_present"] is False
    stats = manifest["splits"]["val"]
    assert stats["class_counts"] == {"car": 5, "motorcycle": 2, "bus": 3, "truck": 3}
    assert stats["excluded_bicycle_or_unknown"] == 1


def test_conversion_copies_license_and_image_path(tmp_path):
    coco = build(tmp_path)
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--coco",
            str(coco),
            "--output-dir",
            str(tmp_path / "out"),
            "--data-root",
            "UVH-26-Val/data",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    converted = json.loads((tmp_path / "out" / "annotations_val.json").read_text())
    assert converted["licenses"][0]["name"] == "CC BY 4.0"
    assert converted["images"][0]["file_name"].startswith("UVH-26-Val/data/")
