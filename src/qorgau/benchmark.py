"""Reproducible benchmark harness for the local vision core.

A benchmark run is a headless pipeline execution over a fixed number of frames
with an explicit warm-up that is excluded from every statistic. The output JSON
records the hardware, model identity (including SHA-256), runtime providers,
thread configuration, source properties, sample counts and the full latency
distribution so a third party can tell exactly what was measured.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import AppConfig
from .vision.metrics import hardware_info
from .vision.pipeline import VisionPipeline

__all__ = ["run_benchmark", "SCHEMA_VERSION"]

SCHEMA_VERSION = 1


def run_benchmark(
    config: AppConfig,
    source_spec: str | int,
    *,
    frames: int = 300,
    warmup: int = 30,
    label: str = "",
    allow_network: bool = False,
) -> dict[str, Any]:
    """Execute a measured benchmark and return a JSON-serialisable report."""
    if frames < 1:
        raise ValueError("frames must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    pipeline = VisionPipeline.from_config(config, source_spec, allow_network=allow_network)
    try:
        result = pipeline.run(max_frames=frames, warmup_frames=warmup)
        detector_entry = getattr(getattr(pipeline, "_detector", None), "entry", None)
    finally:
        pipeline.close()

    metrics = result.metrics.to_dict()
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "label": label,
        "hardware": hardware_info(),
        "runtime": {
            "backend": "onnxruntime",
            "device": config.model.device,
            "providers": sorted(
                set(
                    getattr(
                        getattr(getattr(pipeline, "_detector", None), "diagnostics", None),
                        "providers",
                        (),
                    )
                )
            ),
            "threads": config.model.effective_threads(),
            "input_size": list(config.model.input_size),
        },
        "model": {
            "name": config.model.name,
            "version": getattr(detector_entry, "version", None),
            "sha256": getattr(detector_entry, "sha256", None),
            "license": getattr(detector_entry, "license", None),
            "file": config.model.path,
        },
        "tracker": asdict(config.tracker),
        "config": {
            "model": {
                "confidence_threshold": config.model.confidence_threshold,
                "nms_threshold": config.model.nms_threshold,
                "class_filter": list(config.model.class_filter),
                "num_threads": config.model.num_threads,
            },
            "pipeline": {
                "sample_interval": config.pipeline.sample_interval,
                "preview": config.pipeline.preview,
                "output_video": None,
                "tracks_output": None,
            },
        },
        "source": result.source_metadata.to_dict(),
        "benchmark": {
            "requested_frames": frames,
            "warmup_frames": warmup,
            "measured_frames": result.frames_processed,
            "observations": result.observations_written,
            "stop_reason": result.stop_reason,
        },
        "metrics": metrics,
        "notes": (
            "Warm-up frames are excluded from all counters and latencies. "
            "processed_fps is measured frames / wall-clock seconds of the measured window. "
            "P99 is null when fewer than 100 samples were collected."
        ),
    }
    return payload


def write_benchmark(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
