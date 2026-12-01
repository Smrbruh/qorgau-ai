"""V2.1 data preparation: deterministic splits, conservative mapping and dedup helpers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from v2_1_prepare_data import dhash, hamming, select_ids  # noqa: E402

CATEGORIES = [
    ("Hatchback", 0),
    ("Sedan", 0),
    ("SUV", 0),
    ("MUV", 0),
    ("Van", 0),
    ("Two-wheeler", 1),
    ("Bus", 2),
    ("Mini-bus", 2),
    ("Truck", 3),
    ("LCV", 3),
    ("Three-wheeler", None),
    ("Tempo-traveller", None),
    ("Other", None),
    ("Bicycle", None),
]


def make_coco(count: int, start: int = 1) -> dict:
    images = [
        {
            "id": start + index,
            "file_name": f"{start + index}.png",
            "width": 1920,
            "height": 1080,
            "license": 1,
        }
        for index in range(count)
    ]
    annotations = []
    for index, image in enumerate(images):
        name, mapped = CATEGORIES[index % len(CATEGORIES)]
        annotations.append(
            {
                "id": index + 1,
                "image_id": image["id"],
                "category_id": index % len(CATEGORIES) + 1,
                "bbox": [10, 10, 40, 40],
                "area": 1600,
                "iscrowd": 0,
            }
        )
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": name} for i, (name, _mapped) in enumerate(CATEGORIES)],
    }


def test_select_ids_is_deterministic_and_excludes_diagnostic():
    coco = make_coco(20)
    first = select_ids(coco, 10, {1, 2})
    second = select_ids(coco, 10, {1, 2})
    assert first == second
    assert len(first) == 10
    assert not ({1, 2} & set(first))


def test_dhash_detects_near_duplicates():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:80, 20:80] = 255
    same = image.copy()
    shifted = np.roll(image, 1, axis=1)
    other = np.zeros_like(image)
    other[:, :50] = 200
    assert hamming(dhash(image), dhash(same)) == 0
    assert hamming(dhash(image), dhash(shifted)) <= 4
    assert hamming(dhash(image), dhash(other)) > 4


def test_plan_only_writes_disjoint_conservative_splits(tmp_path):
    train = make_coco(14, start=1)
    val = make_coco(14, start=100)
    train_path = tmp_path / "train.json"
    val_path = tmp_path / "val.json"
    train_path.write_text(json.dumps(train), encoding="utf-8")
    val_path.write_text(json.dumps(val), encoding="utf-8")
    diagnostic = tmp_path / "diagnostic.json"
    diagnostic.write_text(json.dumps({"images": [{"id": 1}]}), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "v2_1_prepare_data.py"),
            "--work-dir",
            str(tmp_path / "work"),
            "--train-json",
            str(train_path),
            "--val-json",
            str(val_path),
            "--plan-only",
            "--diagnostic-manifest",
            str(diagnostic),
            "--train-images",
            "6",
            "--val-images",
            "4",
            "--final-eval",
            "3",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads((tmp_path / "work" / "pilot_manifest.json").read_text())
    assert manifest["counts"] == {"train": 6, "val": 4, "final_eval": 3}
    assert manifest["diagnostic_excluded"] == 1
    assert not (set(manifest["final_eval_ids"]) & set(manifest["diagnostic_ids"]))
    train_ann = json.loads(
        (tmp_path / "work" / "annotations" / "annotations_train.json").read_text()
    )
    assert [category["name"] for category in train_ann["categories"]] == [
        "car",
        "motorcycle",
        "bus",
        "truck",
    ]
    mapped = {0, 1, 2, 3}
    assert {annotation["category_id"] for annotation in train_ann["annotations"]} <= mapped


def test_build_coco_ignores_crowd_and_excluded_classes(tmp_path):
    from v2_1_prepare_data import build_coco

    coco = make_coco(4)
    coco["annotations"][0]["iscrowd"] = 1
    coco["annotations"][1]["category_id"] = 14  # Bicycle
    payload, stats = build_coco(coco, {1, 2, 3, 4}, tmp_path, "train", "train")
    assert stats["images"] == 4
    assert stats["annotations"] == 2
    assert stats["excluded"] >= 1
