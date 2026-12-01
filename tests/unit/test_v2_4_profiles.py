"""V2.4 learned-model profiles: contract, decoding, mapping and rollback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qorgau.config import ConfigError, load_config, selected_config_path
from qorgau.vision.detector import DetectorError, LetterboxTransform
from qorgau.vision.learned import (
    LEARNED_CLASS_NAMES,
    LEARNED_RUNTIME_IDS,
    decode_learned_output,
)

PROFILES = ("performance", "balanced", "precision")
PROFILE_SPECS = {
    "performance": ("qorgau_v2_2_416", (416, 416), 0.65),
    "balanced": ("qorgau_v2_2_640", (640, 640), 0.65),
    "precision": ("qorgau_v2_3_768", (768, 768), 0.50),
}


def profile(name: str):
    return load_config(Path("configs/profiles") / f"{name}.yaml")


def test_profiles_declare_decoded_bgr_contract():
    for name, (model_name, size, nms) in PROFILE_SPECS.items():
        config = profile(name)
        assert config.model.name == model_name
        assert config.model.input_size == size
        assert config.model.architecture == "qorgau4_decoded"
        assert config.model.input_color == "bgr"
        assert config.model.nms_threshold == pytest.approx(nms)
        assert config.model.class_filter == (2, 3, 5, 7)


def test_default_config_remains_legacy():
    config = load_config()
    assert config.model.name == "yolox_nano"
    assert config.model.architecture == "coco80_raw"
    assert config.model.input_color == "rgb"
    assert config.model.confidence_threshold == pytest.approx(0.35)


def test_profile_selection_and_unknown_fail_closed(monkeypatch):
    monkeypatch.delenv("QORGAU_CONFIG_PATH", raising=False)
    monkeypatch.setenv("QORGAU_PROFILE", "balanced")
    assert selected_config_path().name == "balanced.yaml"
    monkeypatch.setenv("QORGAU_PROFILE", "legacy")
    assert selected_config_path() is None
    monkeypatch.setenv("QORGAU_PROFILE", "not-a-profile")
    with pytest.raises(ConfigError):
        selected_config_path()
    monkeypatch.setenv("QORGAU_CONFIG_PATH", "configs/experimental_v1_3_4.yaml")
    assert selected_config_path() == Path("configs/experimental_v1_3_4.yaml")


def test_class_mapping_is_explicit():
    assert LEARNED_CLASS_NAMES == ("car", "motorcycle", "bus", "truck")
    assert LEARNED_RUNTIME_IDS == (2, 3, 5, 7)


def test_decode_multiplies_objectness_and_maps_class():
    output = np.zeros((1, 1, 9), dtype=np.float32)
    output[0, 0] = [100, 100, 20, 20, 0.9, 0.5, 0.0, 0.0, 0.0]
    decoded = decode_learned_output(output, threshold=0.4, iou=0.45)
    assert len(decoded) == 1
    assert decoded[0]["score"] == pytest.approx(0.45)
    assert decoded[0]["class_index"] == 0
    assert decoded[0]["runtime_class_id"] == 2
    assert decoded[0]["box"] == pytest.approx([90, 90, 110, 110])
    # objectness * class = 0.45; a 0.5 threshold must exclude it.
    assert decode_learned_output(output, threshold=0.5) == []


def test_decode_nms_and_per_class_duplicates():
    rows = np.zeros((1, 3, 9), dtype=np.float32)
    rows[0, 0] = [100, 100, 20, 20, 0.9, 0.9, 0, 0, 0]
    rows[0, 1] = [101, 101, 20, 20, 0.8, 0.9, 0, 0, 0]
    rows[0, 2] = [300, 300, 20, 20, 0.9, 0, 0.9, 0, 0]
    decoded = decode_learned_output(rows, threshold=0.1, iou=0.45)
    assert len(decoded) == 2
    assert {row["runtime_class_id"] for row in decoded} == {2, 3}


def test_decode_drops_non_finite_rows_and_rejects_bad_shape():
    output = np.full((1, 2, 9), np.nan, dtype=np.float32)
    output[0, 1] = [100, 100, 20, 20, 0.9, 0.9, 0, 0, 0]
    decoded = decode_learned_output(output, threshold=0.2)
    assert len(decoded) == 1
    assert np.isfinite(decoded[0]["score"])
    with pytest.raises(DetectorError):
        decode_learned_output(np.zeros((1, 2, 8), dtype=np.float32))
    with pytest.raises(DetectorError):
        decode_learned_output(np.zeros((2, 2, 9), dtype=np.float32))


def test_letterbox_inverse_clips_to_frame():
    # 640x480 source scaled by 0.65 -> 416x312, padded to 416x416.
    transform = LetterboxTransform(
        scale_x=416 / 640,
        scale_y=312 / 480,
        pad_x=0.0,
        pad_y=0.0,
        input_size=(416, 416),
        original_size=(640, 480),
    )
    boxes = transform.to_source(np.array([[0, 0, 500, 500]], dtype=np.float64))
    assert boxes[0, 0] == pytest.approx(0.0)
    assert boxes[0, 1] == pytest.approx(0.0)
    assert boxes[0, 2] == pytest.approx(640.0)
    assert boxes[0, 3] == pytest.approx(480.0)


@pytest.mark.real_model
@pytest.mark.parametrize("name", PROFILES)
def test_models_load_with_expected_shapes(name):
    from qorgau.vision.detector import create_detector

    config = profile(name)
    if not config.model.resolved_path().is_file():
        pytest.skip(f"{name} weights not provisioned")
    detector = create_detector(config.model)
    assert detector.diagnostics.input_shape[1:] == (3, *config.model.input_size[::-1])
    anchors = sum(
        (config.model.input_size[1] // stride) * (config.model.input_size[0] // stride)
        for stride in (8, 16, 32)
    )
    assert detector.diagnostics.output_shape == (1, anchors, 9)
    assert detector.diagnostics.providers == ("CPUExecutionProvider",)
