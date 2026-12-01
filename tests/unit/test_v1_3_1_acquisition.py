"""V1.3.1 acquisition planner and pretrained-weight audit tests."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v1_3_openimages.py"
YOLOX_PTH = Path(__file__).resolve().parents[2] / "artifacts" / "v1_3_1" / "yolox_nano.pth"


def build_fixture(tmp_path: Path) -> tuple[Path, Path]:
    classes = tmp_path / "classes.csv"
    classes.write_text(
        "/m/0k4j,Car\n/m/0h2mp,Truck\n/m/01bjv,Bus\n/m/04_sv,Motorcycle\n",
        encoding="utf-8",
    )
    annotations = tmp_path / "annotations.csv"
    rows = [
        # image A: two cars, one small
        ("a", "/m/0k4j", 0.9, 0.1, 0.1, 0.2, 0.2),
        ("a", "/m/0k4j", 0.8, 0.5, 0.5, 0.52, 0.52),
        # image B: one truck below confidence -> excluded
        ("b", "/m/0h2mp", 0.3, 0.1, 0.1, 0.3, 0.3),
        # image C: car + truck, multiple classes
        ("c", "/m/0k4j", 0.9, 0.1, 0.1, 0.2, 0.2),
        ("c", "/m/0h2mp", 0.9, 0.4, 0.4, 0.6, 0.6),
        # image D: one bus
        ("d", "/m/01bjv", 0.9, 0.1, 0.1, 0.3, 0.3),
    ]
    with annotations.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax"]
        )
        for image_id, label, confidence, xmin, xmax, ymin, ymax in rows:
            writer.writerow([image_id, "xclick", label, confidence, xmin, xmax, ymin, ymax])
    return classes, annotations


def run_planner(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False
    )


def test_planner_filters_confidences_limits_and_records_license_status(tmp_path):
    classes, annotations = build_fixture(tmp_path)
    output = tmp_path / "plan.json"
    result = run_planner(
        "--annotations",
        str(annotations),
        "--class-descriptions",
        str(classes),
        "--limit",
        "2",
        "--min-confidence",
        "0.6",
        "--output",
        str(output),
    )
    assert result.returncode == 0, result.stderr
    plan = json.loads(output.read_text(encoding="utf-8"))
    assert plan["images"] == 2
    assert plan["image_level_license_verified"] is False
    assert plan["scene_disjoint"] is False
    assert "NOT surveillance" in plan["traffic_camera_relevance"]
    ids = [item["image_id"] for item in plan["selected"]]
    assert "b" not in ids  # low-confidence-only image excluded
    assert plan["small_boxes"] >= 1
    assert all(item["license_status"] == "unverified_per_image" for item in plan["selected"])


def test_planner_multiple_class_filter(tmp_path):
    classes, annotations = build_fixture(tmp_path)
    output = tmp_path / "plan.json"
    result = run_planner(
        "--annotations",
        str(annotations),
        "--class-descriptions",
        str(classes),
        "--require-multiple-classes",
        "--output",
        str(output),
    )
    assert result.returncode == 0, result.stderr
    plan = json.loads(output.read_text(encoding="utf-8"))
    assert [item["image_id"] for item in plan["selected"]] == ["c"]


def test_planner_execute_requires_explicit_license_review(tmp_path):
    classes, annotations = build_fixture(tmp_path)
    result = run_planner(
        "--annotations",
        str(annotations),
        "--class-descriptions",
        str(classes),
        "--limit",
        "1",
        "--execute",
        "--output",
        str(tmp_path / "plan.json"),
    )
    assert result.returncode != 0
    assert "license-review" in result.stderr


def test_planner_rejects_wrong_class_descriptions(tmp_path):
    classes, annotations = build_fixture(tmp_path)
    classes.write_text("/m/0k4j,Person\n", encoding="utf-8")
    result = run_planner(
        "--annotations",
        str(annotations),
        "--class-descriptions",
        str(classes),
        "--output",
        str(tmp_path / "plan.json"),
    )
    assert result.returncode != 0
    assert "mismatch" in result.stderr


@pytest.mark.training
def test_pretrained_mobilenet_backbone_actually_loads_different_weights():
    torch = pytest.importorskip("torch")
    from qorgau.training.model import NanoConfig, build_model

    pretrained = build_model(NanoConfig(pretrained_backbone=True))
    fresh = build_model(NanoConfig(pretrained_backbone=False))
    a = pretrained.features[0][0].weight.detach()
    b = fresh.features[0][0].weight.detach()
    assert a.shape == b.shape
    assert not torch.allclose(a, b), "pretrained backbone weights were not loaded"


@pytest.mark.training
@pytest.mark.skipif(not YOLOX_PTH.is_file(), reason="official YOLOX-Nano checkpoint not present")
def test_official_yolox_checkpoint_structure():
    torch = pytest.importorskip("torch")

    checkpoint = torch.load(YOLOX_PTH, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    params = sum(value.numel() for value in state.values() if hasattr(value, "numel"))
    assert len(state) > 600
    assert 900_000 < params < 1_000_000
    assert any("head.cls_convs" in key for key in state)
    assert any("head.reg_convs" in key for key in state)
    # The stock head is 80-class COCO; it must be re-headed for 4 vehicle classes.
    cls_out = [value for key, value in state.items() if "head.cls_preds" in key and "weight" in key]
    assert cls_out and cls_out[0].shape[0] == 80
