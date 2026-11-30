"""Configuration validation: every rejected value must produce an actionable error."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from qorgau.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    load_config,
    resolve_project_path,
)


def write_config(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_default_config_is_valid_and_self_consistent():
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.model.name == "yolox_nano"
    assert config.model.input_size == (416, 416)
    assert config.model.device == "cpu"
    assert 2 in config.model.class_filter and 7 in config.model.class_filter
    assert config.tracker.low_thresh <= config.tracker.track_thresh
    assert config.pipeline.sample_interval >= 1
    assert config.logging.level == "INFO"


def test_default_config_is_json_serialisable():
    payload = load_config(DEFAULT_CONFIG_PATH).to_dict()
    assert json.loads(json.dumps(payload))["model"]["class_filter"] == [2, 3, 5, 7]


def test_overrides_are_merged_on_top_of_yaml():
    config = load_config(
        DEFAULT_CONFIG_PATH,
        overrides={"model": {"confidence_threshold": 0.61, "num_threads": 2}},
    )
    assert config.model.confidence_threshold == pytest.approx(0.61)
    assert config.model.num_threads == 2
    assert config.model.nms_threshold == pytest.approx(0.45)


def test_missing_config_file_raises():
    with pytest.raises(ConfigError, match="not found"):
        load_config("does/not/exist.yaml")


def test_unknown_section_and_key_are_rejected(tmp_path):
    with pytest.raises(ConfigError, match="unknown configuration section 'deployment'"):
        load_config(None, overrides={"deployment": {"replicas": 3}})
    path = write_config(tmp_path, {"model": {"confidance_threshold": 0.4}})
    with pytest.raises(ConfigError, match="confidance_threshold"):
        load_config(path)


def test_invalid_confidence_and_nms(tmp_path):
    with pytest.raises(ConfigError, match="confidence_threshold"):
        load_config(write_config(tmp_path, {"model": {"confidence_threshold": 1.5}}))
    with pytest.raises(ConfigError, match="nms_threshold"):
        load_config(write_config(tmp_path, {"model": {"nms_threshold": -0.1}}))


def test_invalid_input_size_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="multiple of 32"):
        load_config(write_config(tmp_path, {"model": {"input_size": [400, 416]}}))
    with pytest.raises(ConfigError, match="expected an int"):
        load_config(write_config(tmp_path, {"model": {"input_size": "416"}}))


def test_invalid_device_is_rejected_with_guidance(tmp_path):
    with pytest.raises(ConfigError, match="cpu"):
        load_config(write_config(tmp_path, {"model": {"device": "cuda:0"}}))


def test_empty_class_filter_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="class_filter"):
        load_config(write_config(tmp_path, {"model": {"class_filter": []}}))


def test_tracker_threshold_ordering_is_enforced(tmp_path):
    with pytest.raises(ConfigError, match="low_thresh"):
        load_config(write_config(tmp_path, {"tracker": {"track_thresh": 0.3, "low_thresh": 0.4}}))
    with pytest.raises(ConfigError, match="max_lost_frames"):
        load_config(write_config(tmp_path, {"tracker": {"max_lost_frames": 0}}))


def test_invalid_pipeline_values(tmp_path):
    with pytest.raises(ConfigError, match="sample_interval"):
        load_config(write_config(tmp_path, {"pipeline": {"sample_interval": 0}}))
    with pytest.raises(ConfigError, match="max_queue"):
        load_config(write_config(tmp_path, {"pipeline": {"max_queue": 0}}))
    with pytest.raises(ConfigError, match="preview"):
        load_config(write_config(tmp_path, {"pipeline": {"preview": "yes"}}))


def test_invalid_log_level(tmp_path):
    with pytest.raises(ConfigError, match="logging.level"):
        load_config(write_config(tmp_path, {"logging": {"level": "LOUD"}}))


def test_wrong_type_for_numeric_value(tmp_path):
    with pytest.raises(ConfigError, match="expected a number"):
        load_config(write_config(tmp_path, {"model": {"confidence_threshold": "high"}}))


def test_effective_threads_resolution():
    config = load_config(DEFAULT_CONFIG_PATH, overrides={"model": {"num_threads": 3}})
    assert config.model.effective_threads() == 3
    auto = load_config(DEFAULT_CONFIG_PATH, overrides={"model": {"num_threads": 0}})
    assert 1 <= auto.model.effective_threads() <= 4


def test_relative_paths_resolve_against_repository_root():
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.model.resolved_path().name == "yolox_nano.onnx"
    assert config.model.resolved_path().parent.name == "models"
    assert resolve_project_path("models/x.onnx").is_absolute()
