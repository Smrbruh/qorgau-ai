"""V1.3.2 YOLOX adapter tests: class mapping, NMS and preprocessing parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from qorgau.training.yolox_adapter import (
    RUNTIME_COCO_IDS,
    decoded_to_detections,
    map_class,
    preprocess_yolox,
)

YOLOX_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "yolox"


def test_class_mapping_matches_runtime_coco_ids():
    assert [map_class(index) for index in range(4)] == [2, 3, 5, 7]
    assert RUNTIME_COCO_IDS == (2, 3, 5, 7)
    with pytest.raises(ValueError):
        map_class(4)


def test_decoded_adapter_filters_nms_and_maps_classes():
    rows = np.zeros((5, 9), dtype=np.float32)
    # Decoded YOLOX output is centre/width/height, not xyxy.
    rows[0] = [30, 30, 40, 40, 0.9, 0.1, 0.9, 0.05, 0.02]  # motorcycle (index 1)
    rows[1] = [32, 32, 40, 40, 0.9, 0.1, 0.8, 0.05, 0.02]  # duplicate, suppressed
    rows[2] = [120, 120, 40, 40, 0.8, 0.85, 0.1, 0.02, 0.01]  # car (index 0)
    rows[3] = [220, 220, 40, 40, 0.7, 0.1, 0.1, 0.1, 0.9]  # truck (index 3)
    detections = decoded_to_detections(rows, threshold=0.25, iou=0.45)
    ids = sorted(item["runtime_class_id"] for item in detections)
    assert 3 in ids and 2 in ids
    assert all(item["class_index"] in (0, 1, 2, 3) for item in detections)
    assert len(detections) == 3  # overlapping duplicate suppressed
    car = next(item for item in detections if item["class_index"] == 0)
    assert car["box"] == pytest.approx([100.0, 100.0, 140.0, 140.0])


def test_adapter_returns_empty_for_low_scores():
    rows = np.zeros((3, 9), dtype=np.float32)
    assert decoded_to_detections(rows, threshold=0.25) == []


@pytest.mark.training
def test_preprocess_matches_official_yolox_preproc():
    pytest.importorskip("torch")
    if not (YOLOX_ROOT / "yolox").is_dir():
        pytest.skip("vendored YOLOX is not present")
    sys.path.insert(0, str(YOLOX_ROOT))
    from yolox.data.data_augment import preproc as official_preproc

    image = np.random.default_rng(4).integers(0, 255, (300, 500, 3), dtype=np.uint8)
    theirs, their_scale = official_preproc(image, (416, 416))
    ours, our_scale = preprocess_yolox(image, (416, 416))
    assert their_scale == pytest.approx(our_scale)
    assert np.array_equal(ours[0], theirs)
