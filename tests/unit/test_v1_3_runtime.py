"""V1.3 runtime optimizations: decode prefilter parity, canvas reuse, thread config."""

from __future__ import annotations

import numpy as np
import pytest

from qorgau.config import load_config
from qorgau.vision.detector import decode_yolox_output, preprocess


def synthetic_output(input_size=(64, 64), strides=(16, 32), num_classes=4, seed=7):
    width, height = input_size
    count = sum((width // s) * (height // s) for s in strides)
    rng = np.random.default_rng(seed)
    output = np.zeros((1, count, 5 + num_classes), dtype=np.float32)
    output[0, :, 0:2] = rng.uniform(0, 1, size=(count, 2))
    output[0, :, 2:4] = rng.uniform(-2.0, 2.0, size=(count, 2))
    output[0, :, 4] = rng.uniform(0.0, 1.0, size=count)
    output[0, :, 5:] = rng.uniform(0.0, 1.0, size=(count, num_classes))
    return output


class TestDecodePrefilter:
    def test_prefilter_matches_full_decode_above_floor(self):
        output = synthetic_output()
        boxes_full, scores_full = decode_yolox_output(
            output, (64, 64), num_classes=4, strides=(16, 32)
        )
        boxes_fast, scores_fast = decode_yolox_output(
            output, (64, 64), num_classes=4, strides=(16, 32), score_floor=0.3
        )
        best = scores_full.max(axis=1)
        keep = best > 0.3
        assert keep.any()
        assert boxes_fast.shape == (int(keep.sum()), 4)
        assert np.allclose(boxes_fast, boxes_full[keep], atol=1e-5)
        assert np.allclose(scores_fast, scores_full[keep], atol=1e-5)

    def test_empty_prefilter_returns_empty_arrays(self):
        output = np.zeros((1, 20, 9), dtype=np.float32)
        boxes, scores = decode_yolox_output(
            output, (64, 64), num_classes=4, strides=(16, 32), score_floor=0.5
        )
        assert boxes.shape == (0, 4)
        assert scores.shape == (0, 4)

    def test_prefilter_does_not_change_decoded_boxes(self):
        output = synthetic_output(seed=11)
        full_boxes, full_scores = decode_yolox_output(
            output, (64, 64), num_classes=4, strides=(16, 32)
        )
        fast_boxes, _ = decode_yolox_output(
            output, (64, 64), num_classes=4, strides=(16, 32), score_floor=0.0
        )
        assert np.allclose(full_boxes, fast_boxes)


class TestPreprocessCanvas:
    def test_reused_canvas_matches_fresh_allocation(self):
        image = np.random.default_rng(3).integers(0, 255, (90, 120, 3), dtype=np.uint8)
        canvas = np.full((64, 64, 3), 114, dtype=np.uint8)
        tensor_a, transform_a = preprocess(image, (64, 64), canvas=canvas)
        tensor_b, transform_b = preprocess(image, (64, 64))
        assert np.array_equal(tensor_a, tensor_b)
        assert transform_a.scale_x == transform_b.scale_x == transform_a.scale_y
        assert (transform_a.pad_x, transform_a.pad_y) == (transform_b.pad_x, transform_b.pad_y)

    def test_wrong_shape_canvas_is_ignored_safely(self):
        image = np.zeros((90, 120, 3), dtype=np.uint8)
        tensor, transform = preprocess(
            image, (64, 64), canvas=np.zeros((10, 10, 3), dtype=np.uint8)
        )
        assert tensor.shape == (1, 3, 64, 64)
        assert transform.scale_x > 0


class TestThreadConfig:
    def test_opencv_threads_default_and_override(self):
        assert load_config().pipeline.opencv_threads == 0
        config = load_config(overrides={"pipeline": {"opencv_threads": 1}})
        assert config.pipeline.opencv_threads == 1

    def test_threads_must_be_an_integer(self):
        from qorgau.config import ConfigError

        with pytest.raises(ConfigError):
            load_config(overrides={"pipeline": {"opencv_threads": "many"}})


@pytest.mark.training
def test_vision_nano_forward_shape_without_pretrained_weights():
    torch = pytest.importorskip("torch")
    from qorgau.training.model import NanoConfig, build_model

    model = build_model(NanoConfig(pretrained_backbone=False)).eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 3, 416, 416))
    assert tuple(output.shape) == (1, 9, 26, 26)
    assert torch.isfinite(output).all()
