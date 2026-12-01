"""V1.3.2 COCO export: label validation, dedup and scene isolation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v1_3_2_prepare_yolox.py"


def make_fixture(tmp_path: Path, duplicate: bool = False, overlap: bool = False) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    manifest = {"images": []}
    rows = [
        ("scene_a", "a1", [[0, 0.4, 0.4, 0.2, 0.2]], "train"),
        ("scene_b", "b1", [[2, 0.5, 0.5, 0.3, 0.3]], "val"),
    ]
    for scene, name, boxes, split in rows:
        image = np.full((200, 320, 3), 60 if scene == "scene_a" else 120, dtype=np.uint8)
        path = root / f"{name}.jpg"
        cv2.imwrite(str(path), image)
        if duplicate and name == "b1":
            path.write_bytes((root / "a1.jpg").read_bytes())
        label = root / f"{name}.txt"
        label.write_text(
            "\n".join(f"{cls} {cx} {cy} {bw} {bh}" for cls, cx, cy, bw, bh in boxes) + "\n",
            encoding="utf-8",
        )
        manifest["images"].append(
            {
                "image": str(path),
                "label": str(label),
                "width": 320,
                "height": 200,
                "split": split,
                "scene": "scene_a" if overlap else scene,
            }
        )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def run(manifest: Path, output: Path):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--manifest", str(manifest), "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_exports_valid_coco_with_vehicle_categories(tmp_path):
    manifest = make_fixture(tmp_path)
    result = run(manifest, tmp_path / "out")
    assert result.returncode == 0, result.stderr
    train = json.loads((tmp_path / "out" / "annotations_train.json").read_text(encoding="utf-8"))
    val = json.loads((tmp_path / "out" / "annotations_val.json").read_text(encoding="utf-8"))
    assert [category["name"] for category in train["categories"]] == [
        "car",
        "motorcycle",
        "bus",
        "truck",
    ]
    assert len(train["images"]) == 1 and len(val["images"]) == 1
    annotation = train["annotations"][0]
    assert annotation["category_id"] == 0
    x, y, w, h = annotation["bbox"]
    assert x == pytest.approx(96.0) and w == pytest.approx(64.0)
    report = json.loads((tmp_path / "out" / "coco_report.json").read_text(encoding="utf-8"))
    assert report["splits"]["val"]["annotations"] == 1


def test_rejects_duplicate_image_bytes(tmp_path):
    manifest = make_fixture(tmp_path, duplicate=True)
    result = run(manifest, tmp_path / "out")
    assert result.returncode != 0
    assert "duplicate" in result.stderr


def test_rejects_scene_leakage_between_train_and_val(tmp_path):
    manifest = make_fixture(tmp_path, overlap=True)
    result = run(manifest, tmp_path / "out")
    assert result.returncode != 0
    assert "scene overlap" in result.stderr


def test_rejects_out_of_range_labels(tmp_path):
    manifest_path = make_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    label = Path(manifest["images"][0]["label"])
    label.write_text("0 0.5 0.5 1.5 0.2\n", encoding="utf-8")
    result = run(manifest_path, tmp_path / "out")
    assert result.returncode != 0
    assert (
        "outside image" in result.stderr or "bad label" in result.stderr or "1.5" in result.stderr
    )
