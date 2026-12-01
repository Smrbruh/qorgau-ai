"""V1.3.5 experimental config tests (production defaults unchanged)."""

from __future__ import annotations

import numpy as np
import pytest

from qorgau.config import PROJECT_ROOT, ConfigError, load_config
from qorgau.vision.detector import preprocess

EXPERIMENTAL = PROJECT_ROOT / "configs" / "experimental_v1_3_4.yaml"


def test_production_default_is_rgb():
    config = load_config()
    assert config.model.input_color == "rgb"
    assert config.model.confidence_threshold == pytest.approx(0.35)


def test_experimental_config_is_explicit_and_correct():
    config = load_config(EXPERIMENTAL)
    assert config.model.input_color == "bgr"
    assert config.model.confidence_threshold == pytest.approx(0.30)
    assert config.tracker.max_lost_seconds == pytest.approx(2.5)
    assert config.tracker.min_hits == 3


def test_invalid_input_color_rejected():
    with pytest.raises(ConfigError):
        load_config(overrides={"model": {"input_color": "gray"}})


def test_bgr_preprocessing_preserves_channel_order():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # blue in BGR
    rgb, _ = preprocess(image, (32, 32), color="rgb")
    bgr, _ = preprocess(image, (32, 32), color="bgr")
    assert rgb[0, 2].mean() > rgb[0, 0].mean()  # RGB: blue moved to channel 2
    assert bgr[0, 0].mean() > bgr[0, 2].mean()  # BGR: blue stays in channel 0
