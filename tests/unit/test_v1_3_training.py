"""V1.3 training foundation: augmentations, letterbox and dataset preparation."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from qorgau.training.augment import AugmentConfig, augment_sample, letterbox_image, scale_boxes

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v1_3_dataset.py"
OFF = AugmentConfig(
    horizontal_flip=0.0,
    scale_jitter=0.0,
    translate=0.0,
    small_object_prob=0.0,
    occlusion_prob=0.0,
    perspective_prob=0.0,
    low_light_prob=0.0,
)


def sample() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[40:80, 30:70] = (30, 120, 200)
    boxes = np.array([[30.0, 40.0, 70.0, 80.0], [100.0, 20.0, 130.0, 60.0]])
    labels = np.array([0, 2], dtype=np.int64)
    return image, boxes, labels


class TestAugment:
    def test_flip_mirrors_boxes_and_keeps_labels(self):
        image, boxes, labels = sample()
        config = replace(OFF, horizontal_flip=1.0)
        out_image, out_boxes, out_labels = augment_sample(
            image, boxes, labels, np.random.default_rng(1), config
        )
        assert out_image.shape == image.shape
        assert np.allclose(out_boxes[:, 0], image.shape[1] - boxes[:, 2])
        assert np.allclose(out_boxes[:, 2], image.shape[1] - boxes[:, 0])
        assert list(out_labels) == list(labels)

    def test_occlusion_changes_pixels_not_boxes(self):
        image, boxes, labels = sample()
        config = replace(OFF, occlusion_prob=1.0, occlusion_boxes=(2, 2))
        out_image, out_boxes, out_labels = augment_sample(
            image, boxes, labels, np.random.default_rng(2), config
        )
        assert not np.array_equal(out_image, image)
        assert np.allclose(out_boxes, boxes)
        assert list(out_labels) == list(labels)

    def test_small_object_downscale_keeps_boxes_inside(self):
        image, boxes, labels = sample()
        config = replace(
            OFF,
            small_object_prob=1.0,
            small_object_scale=(0.5, 0.5),
            min_box_px=1.0,
        )
        out_image, out_boxes, out_labels = augment_sample(
            image, boxes, labels, np.random.default_rng(3), config
        )
        assert out_image.shape == image.shape
        assert out_boxes[:, 0].min() >= 0 and out_boxes[:, 2].max() <= image.shape[1]
        assert out_boxes[:, 1].min() >= 0 and out_boxes[:, 3].max() <= image.shape[0]
        widths = out_boxes[:, 2] - out_boxes[:, 0]
        assert np.allclose(widths, (boxes[:, 2] - boxes[:, 0]) * 0.5, atol=1e-6)
        assert list(out_labels) == list(labels)

    def test_perspective_keeps_boxes_finite_and_in_frame(self):
        image, boxes, labels = sample()
        config = replace(OFF, perspective_prob=1.0)
        _out_image, out_boxes, out_labels = augment_sample(
            image, boxes, labels, np.random.default_rng(4), config
        )
        assert np.isfinite(out_boxes).all()
        assert out_boxes[:, 0].min() >= -1e-6
        assert out_boxes[:, 2].max() <= image.shape[1] + 1e-6
        assert len(out_labels) == len(out_boxes) <= len(labels)

    def test_low_light_darkens_image(self):
        image, boxes, labels = sample()
        config = replace(OFF, low_light_prob=1.0, low_light_gamma=(2.0, 2.0), noise_sigma=0.0)
        out_image, _boxes, _labels = augment_sample(
            image, boxes, labels, np.random.default_rng(5), config
        )
        assert out_image.mean() < image.mean()

    def test_tiny_boxes_are_filtered(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        boxes = np.array([[1.0, 1.0, 1.5, 1.5], [10.0, 10.0, 40.0, 40.0]])
        labels = np.array([0, 0], dtype=np.int64)
        _image, out_boxes, out_labels = augment_sample(
            image, boxes, labels, np.random.default_rng(6), replace(OFF, min_box_px=2.0)
        )
        assert len(out_boxes) == 1 and len(out_labels) == 1

    def test_letterbox_preserves_aspect_and_reports_offsets(self):
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        canvas, scale, dx, dy = letterbox_image(image, (416, 416))
        assert canvas.shape == (416, 416, 3)
        assert scale == pytest.approx(416 / 160)
        assert dx == 0
        assert dy == pytest.approx((416 - 120 * scale) / 2, abs=1)

    def test_scale_boxes_round_trip(self):
        boxes = np.array([[10.0, 20.0, 30.0, 40.0]])
        scaled = scale_boxes(boxes, 2.0, 2.0, 5.0, 5.0)
        assert np.allclose(scaled, [[25.0, 45.0, 65.0, 85.0]])


def build_coco(tmp_path: Path) -> tuple[Path, Path]:
    images = tmp_path / "images"
    for scene in ("scene_a", "scene_b"):
        (images / scene).mkdir(parents=True)
    payload = {
        "images": [
            {"id": 1, "file_name": "scene_a/f1.jpg", "width": 160, "height": 120},
            {"id": 2, "file_name": "scene_a/f2.jpg", "width": 160, "height": 120},
            {"id": 3, "file_name": "scene_a/f1_dup.jpg", "width": 160, "height": 120},
            {"id": 4, "file_name": "scene_b/f3.jpg", "width": 160, "height": 120},
            {"id": 5, "file_name": "scene_b/f4.jpg", "width": 160, "height": 120},
            {"id": 6, "file_name": "scene_b/f5.jpg", "width": 160, "height": 120},
        ],
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 3, "name": "car"},
            {"id": 4, "name": "motorcycle"},
            {"id": 6, "name": "bus"},
            {"id": 8, "name": "truck"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 3, "bbox": [10, 20, 40, 30], "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 6, "bbox": [0, 0, 80, 50], "iscrowd": 0},
            {"id": 3, "image_id": 3, "category_id": 3, "bbox": [10, 20, 40, 30], "iscrowd": 0},
            {"id": 4, "image_id": 4, "category_id": 3, "bbox": [5, 5, 20, 20], "iscrowd": 1},
            {"id": 5, "image_id": 4, "category_id": 1, "bbox": [1, 1, 10, 10], "iscrowd": 0},
            {"id": 6, "image_id": 5, "category_id": 8, "bbox": [50, 50, 30, 30], "iscrowd": 0},
            {"id": 7, "image_id": 6, "category_id": 3, "bbox": [70, 40, 10, 10], "iscrowd": 0},
            {"id": 8, "image_id": 6, "category_id": 4, "bbox": [0, 0, 1, 1], "iscrowd": 0},
            {"id": 9, "image_id": 1, "category_id": 3, "bbox": [150, 110, 30, 30], "iscrowd": 0},
        ],
    }
    coco = tmp_path / "ann.json"
    coco.write_text(json.dumps(payload), encoding="utf-8")
    (images / "scene_a" / "f1.jpg").write_bytes(b"scene-a-frame-1")
    for scene in ("scene_a", "scene_b"):
        for name in (images / scene).glob("*.jpg"):
            name.write_bytes(b"x" * 8)
    # Duplicate bytes for image 3.
    (images / "scene_a" / "f1_dup.jpg").write_bytes(b"x" * 8)
    for name in ("scene_a/f2.jpg", "scene_b/f3.jpg", "scene_b/f4.jpg", "scene_b/f5.jpg"):
        (images / name).write_bytes(name.encode())
    return coco, images


def run_script(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False
    )


class TestDatasetPreparation:
    def test_license_gate_rejects_non_commercial(self, tmp_path):
        coco, images = build_coco(tmp_path)
        result = run_script(
            "prepare",
            "--coco",
            str(coco),
            "--images",
            str(images),
            "--out",
            str(tmp_path / "out"),
            "--name",
            "restricted",
            "--license",
            "CC BY-NC",
            "--source-url",
            "https://example.invalid",
            "--scene-regex",
            "^([^/]+)/",
            "--require-images",
        )
        assert result.returncode != 0
        assert "--research-only" in result.stderr

    def test_prepare_splits_are_scene_disjoint_and_deduplicated(self, tmp_path):
        coco, images = build_coco(tmp_path)
        out = tmp_path / "out"
        result = run_script(
            "prepare",
            "--coco",
            str(coco),
            "--images",
            str(images),
            "--out",
            str(out),
            "--name",
            "fixture",
            "--license",
            "CC BY 4.0",
            "--source-url",
            "https://example.invalid",
            "--commercial-use",
            "--scene-regex",
            "^([^/]+)/",
            "--require-images",
            "--min-box",
            "4",
        )
        assert result.returncode == 0, result.stderr
        manifest = json.loads((out / "dataset_manifest.json").read_text(encoding="utf-8"))
        assert manifest["commercial_use"] is True
        assert manifest["stats"]["duplicates_removed"] == 1
        assert sum(manifest["stats"]["split_scenes"].values()) == 2
        # Entire physical scene in one split: never split across train/val/test.
        scene_splits: dict[str, set[str]] = {}
        for image in manifest["images"]:
            scene_splits.setdefault(image["scene"], set()).add(image["split"])
        assert all(len(splits) == 1 for splits in scene_splits.values())
        for image in manifest["images"]:
            rows = Path(image["label"]).read_text(encoding="utf-8").strip().splitlines()
            assert rows
            for row in rows:
                values = row.split()
                assert len(values) == 5
                assert 0 <= int(values[0]) <= 3
                assert all(0.0 <= float(value) <= 1.0 for value in values[1:])

    def test_verify_detects_eval_scene_overlap(self, tmp_path):
        coco, images = build_coco(tmp_path)
        out = tmp_path / "out"
        run_script(
            "prepare",
            "--coco",
            str(coco),
            "--images",
            str(images),
            "--out",
            str(out),
            "--name",
            "fixture",
            "--license",
            "CC BY 4.0",
            "--source-url",
            "https://example.invalid",
            "--commercial-use",
            "--scene-regex",
            "^([^/]+)/",
            "--require-images",
            "--min-box",
            "4",
        )
        manifest = json.loads((out / "dataset_manifest.json").read_text(encoding="utf-8"))
        evaluation = dict(manifest)
        evaluation["images"] = [dict(manifest["images"][0])]
        evaluation["name"] = "eval"
        eval_path = tmp_path / "eval.json"
        eval_path.write_text(json.dumps(evaluation), encoding="utf-8")
        result = run_script(
            "verify",
            "--manifest",
            str(out / "dataset_manifest.json"),
            "--eval-manifest",
            str(eval_path),
        )
        assert result.returncode == 1
        assert "overlap" in result.stderr
