"""Runtime model and configuration checks for a local deployment."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

from ..config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    ConfigError,
    load_config,
    selected_config_path,
)
from ..intelligence.policies import PolicyError, load_policy
from ..models import ModelError, entry_by_name, verify_model_file

POLICY_PATH = PROJECT_ROOT / "configs" / "demo_policy.yaml"


def configuration_files() -> dict[str, Path]:
    config = load_config(selected_config_path()).model
    return {
        "default.yaml": selected_config_path() or DEFAULT_CONFIG_PATH,
        "demo_policy.yaml": POLICY_PATH,
        "model-manifest": config.resolved_manifest_path(),
    }


def configuration_baseline() -> dict[str, str]:
    return {
        key: hashlib.sha256(path.read_bytes()).hexdigest()
        for key, path in configuration_files().items()
    }


def check_configuration(baseline: Path | None) -> str:
    try:
        load_config(selected_config_path())
        load_policy(POLICY_PATH)
        if baseline is None:
            return "unanchored"
        with baseline.open("rb") as stream:
            expected = json.loads(stream.read(4096))
        actual = configuration_baseline()
        if (
            not isinstance(expected, dict)
            or set(expected) != set(actual)
            or not all(
                isinstance(expected[key], str) and hmac.compare_digest(expected[key], digest)
                for key, digest in actual.items()
            )
        ):
            return "mismatch"
    except (ConfigError, PolicyError, OSError, ValueError, TypeError):
        return "unavailable"
    return "verified"


def check_model() -> str:
    try:
        model = load_config(selected_config_path()).model
        path = model.resolved_path()
        if not path.is_file():
            return "unavailable"
        verify_model_file(path, entry_by_name(model.name, model.resolved_manifest_path()))
    except (ConfigError, ModelError, OSError, ValueError):
        return "mismatch"
    return "verified"
