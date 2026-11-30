"""YOLOX output decoding, confidence filtering and non-maximum suppression."""

from __future__ import annotations

import numpy as np
import pytest

from qorgau.contracts import BoundingBox
from qorgau.vision.detector import (
    COCO80_CLASSES,
    DetectorError,
    LetterboxTransform,
    decode_yolox_output,
    multiclass_nms,
    nms,
)

INPUT_SIZE = (416, 416)
ANCHORS = 3549  # 52^2 + 26^2 + 13^2 for strides 8/16/32


def blank_output() -> np.ndarray:
    return np.zeros((1, ANCHORS, 5 + len(COCO80_CLASSES)), dtype=np.float32)


def test_decodes_a_zero_prediction_to_a_stride_sized_box_at_the_origin():
    output = blank_output()
    boxes, scores = decode_yolox_output(output, INPUT_SIZE)
    # First anchor is grid cell (0, 0) at stride 8: centre (0, 0), size 8x8.
    assert boxes[0].tolist() == pytest.approx([-4.0, -4.0, 4.0, 4.0])
    assert scores.shape == (ANCHORS, 80)


def test_decoding_uses_grid_offset_and_stride():
    output = blank_output()
    # Anchor 52*52+26*26 = 3380 is the first anchor of the stride-32 grid.
    index = 52 * 52 + 26 * 26
    output[0, index, 0] = 1.0  # tx
    output[0, index, 1] = 2.0  # ty
    output[0, index, 2] = 0.0  # tw -> exp(0) * 32
    output[0, index, 3] = 0.0  # th
    boxes, _ = decode_yolox_output(output, INPUT_SIZE)
    cx = (1.0 + 0) * 32
    cy = (2.0 + 0) * 32
    assert boxes[index].tolist() == pytest.approx([cx - 16, cy - 16, cx + 16, cy + 16])


def test_scores_are_objectness_times_class_probability():
    output = blank_output()
    output[0, 5, 4] = 0.9  # objectness
    output[0, 5, 5 + 2] = 0.5  # car class
    _, scores = decode_yolox_output(output, INPUT_SIZE)
    assert scores[5, 2] == pytest.approx(0.45)
    assert scores[5, 0] == pytest.approx(0.0)


def test_wrong_anchor_count_is_rejected():
    with pytest.raises(DetectorError, match="anchors"):
        decode_yolox_output(np.zeros((1, 100, 85), np.float32), INPUT_SIZE)


def test_wrong_channel_count_is_rejected():
    with pytest.raises(DetectorError, match="unexpected YOLOX output shape"):
        decode_yolox_output(np.zeros((1, ANCHORS, 84), np.float32), INPUT_SIZE)


class TestNms:
    def test_suppresses_duplicate_boxes(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float64)
        scores = np.array([0.9, 0.8, 0.7])
        assert nms(boxes, scores, 0.5) == [0, 2]

    def test_keeps_boxes_below_the_overlap_threshold(self):
        boxes = np.array([[0, 0, 10, 10], [8, 0, 18, 10]], dtype=np.float64)
        scores = np.array([0.9, 0.8])
        assert nms(boxes, scores, 0.5) == [0, 1]

    def test_threshold_of_one_keeps_everything(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float64)
        assert len(nms(boxes, np.array([0.9, 0.8]), 1.0)) == 2

    def test_empty_input(self):
        assert nms(np.zeros((0, 4)), np.zeros(0), 0.5) == []

    def test_multiclass_nms_keeps_both_classes_at_the_same_location(self):
        boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float64)
        classes = np.array([2, 7])
        scores = np.array([0.9, 0.8])
        kept = multiclass_nms(boxes, classes, scores, 0.5)
        assert len(kept) == 2
        assert {item[1] for item in kept} == {2, 7}

    def test_multiclass_nms_suppresses_within_a_class(self):
        boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float64)
        classes = np.array([2, 2])
        kept = multiclass_nms(boxes, classes, np.array([0.9, 0.85]), 0.5)
        assert kept == [(0, 2, 0.9)]


class TestRestoration:
    def test_transform_maps_model_space_back_to_source(self):
        transform = LetterboxTransform(
            scale_x=0.5,
            scale_y=0.5,
            pad_x=0.0,
            pad_y=0.0,
            input_size=(416, 416),
            original_size=(1280, 720),
        )
        restored = transform.to_source(np.array([[100.0, 50.0, 200.0, 150.0]]))
        assert restored[0].tolist() == pytest.approx([200.0, 100.0, 400.0, 300.0])

    def test_restoration_produces_valid_contract_boxes(self):
        transform = LetterboxTransform(
            scale_x=0.65,
            scale_y=0.65,
            pad_x=0.0,
            pad_y=0.0,
            input_size=(416, 416),
            original_size=(640, 480),
        )
        boxes = transform.to_source(np.array([[0.0, 0.0, 416.0, 416.0]]))
        box = BoundingBox.from_xyxy(*boxes[0])
        assert box.is_valid()
        assert box.x2 <= 640 and box.y2 <= 480
