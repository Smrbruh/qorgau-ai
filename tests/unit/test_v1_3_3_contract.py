"""V1.3.3 contract and preprocessing tests."""

from __future__ import annotations

import numpy as np
import pytest

from qorgau.training.preprocessing import preprocess_variant
from qorgau.vision.detector import decode_yolox_output


def test_variants_swap_channels_and_padding():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # blue in BGR
    a, transform_a = preprocess_variant(image, "rgb", "center")
    b, _ = preprocess_variant(image, "bgr", "center")
    c, transform_c = preprocess_variant(image, "rgb", "topleft")
    assert a[0, 2].mean() > a[0, 0].mean()  # RGB: blue channel dominates
    assert b[0, 0].mean() > b[0, 2].mean()  # BGR: blue channel dominates
    assert a[0, 2].mean() > b[0, 2].mean()
    assert transform_a.pad_y > 0
    assert transform_c.pad_x == 0 and transform_c.pad_y == 0
    assert c.shape == (1, 3, 416, 416)


def test_letterbox_coordinate_restoration():
    image = np.zeros((200, 320, 3), dtype=np.uint8)
    _tensor, transform = preprocess_variant(image, "bgr", "center")
    # Model-space point at the image content origin (pad offsets).
    model_boxes = np.array(
        [
            [
                transform.pad_x,
                transform.pad_y,
                transform.pad_x + 100 * transform.scale_x,
                transform.pad_y + 50 * transform.scale_y,
            ]
        ]
    )
    restored = transform.to_source(model_boxes)
    assert restored[0] == pytest.approx([0.0, 0.0, 100.0, 50.0], abs=1e-6)
    _tensor, top = preprocess_variant(image, "bgr", "topleft")
    model_boxes = np.array([[0, 0, 100 * top.scale_x, 50 * top.scale_y]])
    assert top.to_source(model_boxes)[0] == pytest.approx([0.0, 0.0, 100.0, 50.0], abs=1e-6)


def test_raw_decode_is_center_wh_then_xyxy():
    # 64x64 input, strides 16/32 -> 16 + 4 = 20 anchors.
    raw = np.zeros((1, 20, 85), dtype=np.float32)
    raw[0, 0, 0:4] = [0.5, 0.5, np.log(2.0), np.log(1.0)]  # anchor 0 is stride 16 (0,0)
    boxes, _scores = decode_yolox_output(raw, (64, 64), num_classes=80, strides=(16, 32))
    # Centre = (0.5+0.5)*16 = 16, (0.5+0.5)*16 = 16; size = 2*16 x 1*16.
    assert boxes[0] == pytest.approx([-8.0, 0.0, 24.0, 16.0])


def test_decoded_export_is_cxcywh_not_xyxy():
    from qorgau.training.yolox_adapter import decoded_to_detections

    rows = np.zeros((1, 9), dtype=np.float32)
    rows[0] = [100.0, 100.0, 40.0, 20.0, 0.9, 0.9, 0.01, 0.01, 0.01]
    detection = decoded_to_detections(rows, threshold=0.1)[0]
    assert detection["box"] == pytest.approx([80.0, 90.0, 120.0, 110.0])
