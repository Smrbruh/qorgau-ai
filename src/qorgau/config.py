"""Configuration loading and validation.

Design rules:

* One YAML file describes a run; CLI flags override individual fields.
* Every field is validated with a useful, actionable error message.
* No machine-specific absolute paths are baked into defaults. Relative paths in
  YAML are resolved against the repository root so a run behaves the same from
  any working directory; CLI-supplied paths stay relative to the caller's CWD.
* Unknown keys are rejected instead of being silently ignored.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "PROJECT_ROOT",
    "ConfigError",
    "ModelConfig",
    "TrackerConfig",
    "PipelineConfig",
    "LoggingConfig",
    "AppConfig",
    "load_config",
    "resolve_project_path",
    "DEFAULT_CONFIG_PATH",
]

#: Repository root (the directory that contains ``src/`` and ``configs/``).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

VALID_DEVICES = ("cpu", "auto")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class ConfigError(ValueError):
    """Raised when configuration values are missing, unknown or out of range."""


def resolve_project_path(path: str | os.PathLike[str]) -> Path:
    """Resolve ``path`` against the repository root when it is relative."""
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


@dataclass(frozen=True)
class ModelConfig:
    """Detector and inference backend options."""

    name: str = "yolox_nano"
    path: str = "models/yolox_nano.onnx"
    manifest_path: str = "models/manifest.json"
    device: str = "cpu"
    input_size: tuple[int, int] = (416, 416)  # (width, height)
    confidence_threshold: float = 0.35
    nms_threshold: float = 0.45
    class_filter: tuple[int, ...] = (2, 3, 5, 7)  # car, motorcycle, bus, truck
    num_threads: int = 0  # 0 => auto (min(4, cpu_count))
    letterbox_value: int = 114
    min_box_size: float = 2.0

    def resolved_path(self) -> Path:
        return resolve_project_path(self.path)

    def resolved_manifest_path(self) -> Path:
        return resolve_project_path(self.manifest_path)

    def effective_threads(self) -> int:
        if self.num_threads > 0:
            return self.num_threads
        return max(1, min(4, os.cpu_count() or 1))


@dataclass(frozen=True)
class TrackerConfig:
    """ByteTrack association parameters (see docs/decisions/0002-tracker.md)."""

    track_thresh: float = 0.5
    low_thresh: float = 0.1
    match_thresh: float = 0.8  # max IoU *distance* for an accepted match
    new_track_thresh: float = 0.6
    max_lost_frames: int = 30
    min_hits: int = 2
    class_aware: bool = True


@dataclass(frozen=True)
class PipelineConfig:
    """Frame flow, sampling, output and preview options."""

    sample_interval: int = 1  # process every N-th frame
    max_queue: int = 8  # bounded buffer for live sources
    preview: bool = False
    output_video: str | None = None
    tracks_output: str | None = None
    metrics_output: str | None = None
    window_name: str = "QORGAU AI"
    draw_labels: bool = True
    draw_hud: bool = True
    reconnect_attempts: int = 5
    reconnect_backoff_s: float = 2.0
    max_consecutive_read_failures: int = 30


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"


@dataclass(frozen=True)
class AppConfig:
    """Complete, validated configuration for one run."""

    model: ModelConfig = field(default_factory=ModelConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------
def _err(path: str, message: str) -> ConfigError:
    return ConfigError(f"invalid configuration at '{path}': {message}")


def _as_float(data: Mapping[str, Any], key: str, path: str, default: float) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _err(f"{path}.{key}", f"expected a number, got {type(value).__name__} ({value!r})")
    return float(value)


def _as_int(data: Mapping[str, Any], key: str, path: str, default: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise _err(f"{path}.{key}", f"expected an integer, got {type(value).__name__} ({value!r})")
    return value


def _as_bool(data: Mapping[str, Any], key: str, path: str, default: bool) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise _err(f"{path}.{key}", f"expected true/false, got {value!r}")
    return value


def _as_str(data: Mapping[str, Any], key: str, path: str, default: str | None) -> str | None:
    value = data.get(key, default)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _err(f"{path}.{key}", f"expected a string, got {type(value).__name__} ({value!r})")
    return value


def _check_unit_interval(name: str, value: float, *, allow_zero: bool = False) -> None:
    low_ok = value >= 0.0 if allow_zero else value > 0.0
    if not low_ok or value > 1.0:
        raise _err(name, f"must be in {'[0, 1]' if allow_zero else '(0, 1]'}, got {value}")


def _reject_unknown(data: Mapping[str, Any], known: set[str], path: str) -> None:
    unknown = sorted(set(data) - known)
    if unknown:
        raise _err(
            path, f"unknown key(s) {', '.join(unknown)}; allowed: {', '.join(sorted(known))}"
        )


def _require_mapping(data: Any, path: str) -> Mapping[str, Any]:
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise _err(path, f"expected a mapping, got {type(data).__name__}")
    return data


def _parse_input_size(value: Any, path: str) -> tuple[int, int]:
    if isinstance(value, int):
        sizes = (value, value)
    elif isinstance(value, list | tuple) and len(value) == 2:
        sizes = tuple(value)
    else:
        raise _err(path, "expected an int (square) or [width, height]")
    for item in sizes:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise _err(path, f"expected positive integers, got {value!r}")
        if item % 32 != 0:
            raise _err(path, f"input size must be a multiple of 32 (YOLOX strides), got {item}")
    return (int(sizes[0]), int(sizes[1]))


def _parse_class_filter(value: Any, path: str) -> tuple[int, ...]:
    if value is None:
        return ()
    if not isinstance(value, list | tuple):
        raise _err(path, f"expected a list of integer class ids, got {type(value).__name__}")
    ids: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise _err(path, f"expected non-negative integer class ids, got {item!r}")
        ids.append(item)
    return tuple(dict.fromkeys(ids))


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------
def _build_model(raw: Any) -> ModelConfig:
    data = _require_mapping(raw, "model")
    known = {f.name for f in fields(ModelConfig)}
    _reject_unknown(data, known, "model")

    cfg = ModelConfig(
        name=_as_str(data, "name", "model", ModelConfig.name) or ModelConfig.name,
        path=_as_str(data, "path", "model", ModelConfig.path) or ModelConfig.path,
        manifest_path=_as_str(data, "manifest_path", "model", ModelConfig.manifest_path)
        or ModelConfig.manifest_path,
        device=(_as_str(data, "device", "model", ModelConfig.device) or "cpu").lower(),
        input_size=_parse_input_size(data.get("input_size", (416, 416)), "model.input_size"),
        confidence_threshold=_as_float(
            data, "confidence_threshold", "model", ModelConfig.confidence_threshold
        ),
        nms_threshold=_as_float(data, "nms_threshold", "model", ModelConfig.nms_threshold),
        class_filter=_parse_class_filter(
            data.get("class_filter", list(ModelConfig.class_filter)), "model.class_filter"
        ),
        num_threads=_as_int(data, "num_threads", "model", ModelConfig.num_threads),
        letterbox_value=_as_int(data, "letterbox_value", "model", ModelConfig.letterbox_value),
        min_box_size=_as_float(data, "min_box_size", "model", ModelConfig.min_box_size),
    )

    if cfg.device not in VALID_DEVICES:
        raise _err(
            "model.device",
            f"must be one of {VALID_DEVICES}; this build ships a CPU execution path only "
            "(GPU providers are a documented future option)",
        )
    _check_unit_interval("model.confidence_threshold", cfg.confidence_threshold, allow_zero=True)
    _check_unit_interval("model.nms_threshold", cfg.nms_threshold, allow_zero=True)
    if not (0 <= cfg.letterbox_value <= 255):
        raise _err("model.letterbox_value", f"must be in [0, 255], got {cfg.letterbox_value}")
    if cfg.num_threads < 0:
        raise _err("model.num_threads", f"must be >= 0 (0 = auto), got {cfg.num_threads}")
    if cfg.min_box_size < 0:
        raise _err("model.min_box_size", f"must be >= 0, got {cfg.min_box_size}")
    if not cfg.class_filter:
        raise _err("model.class_filter", "must not be empty; use [2, 3, 5, 7] for COCO vehicles")
    return cfg


def _build_tracker(raw: Any) -> TrackerConfig:
    data = _require_mapping(raw, "tracker")
    _reject_unknown(data, {f.name for f in fields(TrackerConfig)}, "tracker")

    cfg = TrackerConfig(
        track_thresh=_as_float(data, "track_thresh", "tracker", TrackerConfig.track_thresh),
        low_thresh=_as_float(data, "low_thresh", "tracker", TrackerConfig.low_thresh),
        match_thresh=_as_float(data, "match_thresh", "tracker", TrackerConfig.match_thresh),
        new_track_thresh=_as_float(
            data, "new_track_thresh", "tracker", TrackerConfig.new_track_thresh
        ),
        max_lost_frames=_as_int(data, "max_lost_frames", "tracker", TrackerConfig.max_lost_frames),
        min_hits=_as_int(data, "min_hits", "tracker", TrackerConfig.min_hits),
        class_aware=_as_bool(data, "class_aware", "tracker", TrackerConfig.class_aware),
    )

    _check_unit_interval("tracker.track_thresh", cfg.track_thresh, allow_zero=True)
    _check_unit_interval("tracker.low_thresh", cfg.low_thresh, allow_zero=True)
    _check_unit_interval("tracker.new_track_thresh", cfg.new_track_thresh, allow_zero=True)
    _check_unit_interval("tracker.match_thresh", cfg.match_thresh)
    if cfg.low_thresh > cfg.track_thresh:
        raise _err("tracker.low_thresh", "must be <= tracker.track_thresh")
    if cfg.max_lost_frames < 1:
        raise _err("tracker.max_lost_frames", f"must be >= 1, got {cfg.max_lost_frames}")
    if cfg.min_hits < 1:
        raise _err("tracker.min_hits", f"must be >= 1, got {cfg.min_hits}")
    return cfg


def _build_pipeline(raw: Any) -> PipelineConfig:
    data = _require_mapping(raw, "pipeline")
    _reject_unknown(data, {f.name for f in fields(PipelineConfig)}, "pipeline")

    cfg = PipelineConfig(
        sample_interval=_as_int(
            data, "sample_interval", "pipeline", PipelineConfig.sample_interval
        ),
        max_queue=_as_int(data, "max_queue", "pipeline", PipelineConfig.max_queue),
        preview=_as_bool(data, "preview", "pipeline", PipelineConfig.preview),
        output_video=_as_str(data, "output_video", "pipeline", PipelineConfig.output_video),
        tracks_output=_as_str(data, "tracks_output", "pipeline", PipelineConfig.tracks_output),
        metrics_output=_as_str(data, "metrics_output", "pipeline", PipelineConfig.metrics_output),
        window_name=_as_str(data, "window_name", "pipeline", PipelineConfig.window_name)
        or PipelineConfig.window_name,
        draw_labels=_as_bool(data, "draw_labels", "pipeline", PipelineConfig.draw_labels),
        draw_hud=_as_bool(data, "draw_hud", "pipeline", PipelineConfig.draw_hud),
        reconnect_attempts=_as_int(
            data, "reconnect_attempts", "pipeline", PipelineConfig.reconnect_attempts
        ),
        reconnect_backoff_s=_as_float(
            data, "reconnect_backoff_s", "pipeline", PipelineConfig.reconnect_backoff_s
        ),
        max_consecutive_read_failures=_as_int(
            data,
            "max_consecutive_read_failures",
            "pipeline",
            PipelineConfig.max_consecutive_read_failures,
        ),
    )

    if cfg.sample_interval < 1:
        raise _err("pipeline.sample_interval", f"must be >= 1, got {cfg.sample_interval}")
    if cfg.max_queue < 1:
        raise _err("pipeline.max_queue", f"must be >= 1, got {cfg.max_queue}")
    if cfg.reconnect_attempts < 0:
        raise _err("pipeline.reconnect_attempts", f"must be >= 0, got {cfg.reconnect_attempts}")
    if cfg.reconnect_backoff_s < 0:
        raise _err("pipeline.reconnect_backoff_s", f"must be >= 0, got {cfg.reconnect_backoff_s}")
    if cfg.max_consecutive_read_failures < 1:
        raise _err(
            "pipeline.max_consecutive_read_failures",
            f"must be >= 1, got {cfg.max_consecutive_read_failures}",
        )
    return cfg


def _build_logging(raw: Any) -> LoggingConfig:
    data = _require_mapping(raw, "logging")
    _reject_unknown(data, {f.name for f in fields(LoggingConfig)}, "logging")
    level = (_as_str(data, "level", "logging", LoggingConfig.level) or "INFO").upper()
    if level not in LOG_LEVELS:
        raise _err("logging.level", f"must be one of {LOG_LEVELS}, got {level!r}")
    return LoggingConfig(level=level)


def load_config(
    path: str | os.PathLike[str] | None = None, overrides: Mapping[str, Any] | None = None
) -> AppConfig:
    """Load and validate a YAML configuration file.

    ``overrides`` is an optional nested mapping merged on top of the YAML values
    (used for CLI flags such as ``--device`` and ``--confidence``).
    """
    raw: dict[str, Any] = {}
    if path is not None:
        config_path = Path(path)
        if not config_path.is_file():
            raise ConfigError(f"configuration file not found: {config_path}")
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:  # pragma: no cover - message formatting only
            raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, Mapping):
            raise ConfigError(f"configuration root in {config_path} must be a mapping")
        raw = dict(loaded)

    for section, values in (overrides or {}).items():
        if values is None:
            continue
        if section not in {"model", "tracker", "pipeline", "logging"}:
            raise ConfigError(f"unknown configuration section '{section}'")
        if not isinstance(values, Mapping):
            raise ConfigError(f"override for '{section}' must be a mapping")
        merged = dict(raw.get(section) or {})
        merged.update(values)
        raw[section] = merged

    _reject_unknown(raw, {"model", "tracker", "pipeline", "logging"}, "<root>")
    return AppConfig(
        model=_build_model(raw.get("model")),
        tracker=_build_tracker(raw.get("tracker")),
        pipeline=_build_pipeline(raw.get("pipeline")),
        logging=_build_logging(raw.get("logging")),
    )


def config_summary(cfg: AppConfig) -> dict[str, Any]:
    """Redacted, JSON-serialisable configuration snapshot for reports."""
    if not is_dataclass(cfg):  # pragma: no cover - defensive
        raise TypeError("config_summary expects an AppConfig")
    return cfg.to_dict()
