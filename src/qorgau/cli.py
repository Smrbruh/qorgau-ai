"""Command line interface for QORGAU AI.

Commands
--------
``doctor``     audit the local environment, config and model integrity
``models``     list manifest entries, verify checksums, explicitly download weights
``run``        process a video source and export observations / annotated video
``benchmark``  measured headless run with a machine-readable JSON report
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import __version__
from .benchmark import run_benchmark, write_benchmark
from .config import DEFAULT_CONFIG_PATH, AppConfig, ConfigError, load_config
from .models import (
    ModelError,
    ModelIntegrityError,
    compute_sha256,
    download_model,
    load_manifest,
    verify_model_file,
)
from .security import describe_source
from .vision.detector import DetectorError
from .vision.metrics import hardware_info, read_total_ram_mb
from .vision.pipeline import PipelineError, VisionPipeline, write_metrics_json
from .vision.sources import VideoSourceError

__all__ = ["main", "build_parser"]

LOGGER = logging.getLogger("qorgau")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INTERRUPTED = 130


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------
def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"YAML configuration file (default: {DEFAULT_CONFIG_PATH.name})",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default=None,
        help="override logging.level from the configuration",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qorgau",
        description="QORGAU AI - local spatio-temporal traffic analytics (P1 vision core)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"qorgau {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="audit environment, config and model integrity")
    _add_common(doctor)
    doctor.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    models = sub.add_parser("models", help="list manifest entries and verify local weights")
    _add_common(models)
    models.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    models.add_argument(
        "--download",
        metavar="NAME",
        default=None,
        help="explicitly download and verify one model from the manifest",
    )
    models.add_argument(
        "--force",
        action="store_true",
        help="with --download: re-download even if a verified file already exists",
    )

    run = sub.add_parser("run", help="process a video source")
    _add_common(run)
    run.add_argument("--source", required=True, help="video file path, camera index or stream URL")
    run.add_argument("--device", choices=("cpu", "auto"), default=None, help="inference device")
    run.add_argument("--confidence", type=float, default=None, help="detection threshold (0-1]")
    run.add_argument("--nms", type=float, default=None, help="NMS IoU threshold (0-1]")
    run.add_argument(
        "--input-size", default=None, metavar="WxH", help="detector input size, e.g. 416x416"
    )
    run.add_argument("--sample-interval", type=int, default=None, help="process every N-th frame")
    run.add_argument("--num-threads", type=int, default=None, help="ORT intra-op threads")
    run.add_argument("--max-frames", type=int, default=None, help="stop after N processed frames")
    run.add_argument("--output", default=None, help="annotated MP4 output path")
    run.add_argument("--tracks-output", default=None, help="JSONL track observation output path")
    run.add_argument("--metrics-output", default=None, help="metrics JSON output path")
    run.add_argument(
        "--headless",
        action="store_true",
        help="force headless mode (disables preview, overrides configuration)",
    )
    run.add_argument(
        "--preview",
        action="store_true",
        help="force live preview (requires a GUI build of OpenCV)",
    )
    run.add_argument(
        "--allow-network-stream",
        action="store_true",
        help="explicitly authorize opening an RTSP/RTMP/HTTP stream you are permitted to access",
    )
    run.add_argument(
        "--no-warmup",
        action="store_true",
        help="skip the model warm-up pass (measured time then includes it)",
    )

    bench = sub.add_parser("benchmark", help="run a measured headless benchmark")
    _add_common(bench)
    bench.add_argument("--source", required=True, help="video file path (files only)")
    bench.add_argument("--frames", type=int, default=300, help="measured frames")
    bench.add_argument("--warmup", type=int, default=30, help="warm-up frames, excluded")
    bench.add_argument("--label", default="", help="free-form label stored in the report")
    bench.add_argument("--output", default=None, help="benchmark JSON path")
    bench.add_argument("--sample-interval", type=int, default=None, help="process every N-th frame")
    bench.add_argument("--num-threads", type=int, default=None, help="ORT intra-op threads")
    bench.add_argument(
        "--allow-network-stream",
        action="store_true",
        help="explicitly authorize a network stream for benchmarking",
    )
    return parser


def _parse_input_size(value: str) -> list[int]:
    normalized = value.lower().replace("*", "x")
    parts = normalized.split("x")
    if len(parts) != 2:
        raise ValueError(f"expected WxH, e.g. 416x416, got {value!r}")
    try:
        return [int(parts[0]), int(parts[1])]
    except ValueError as exc:
        raise ValueError(f"expected integer dimensions, got {value!r}") from exc


def _resolve_cli_path(value: str | None) -> str | None:
    if value is None:
        return None
    return str(Path(value).expanduser().resolve())


def _load_config(args: argparse.Namespace) -> AppConfig:
    overrides: dict[str, Any] = {}
    model: dict[str, Any] = {}
    pipeline: dict[str, Any] = {}
    logging_override: dict[str, Any] = {}

    if getattr(args, "device", None):
        model["device"] = args.device
    if getattr(args, "confidence", None) is not None:
        model["confidence_threshold"] = args.confidence
    if getattr(args, "nms", None) is not None:
        model["nms_threshold"] = args.nms
    if getattr(args, "input_size", None):
        model["input_size"] = _parse_input_size(args.input_size)
    if getattr(args, "sample_interval", None) is not None:
        pipeline["sample_interval"] = args.sample_interval
    if getattr(args, "num_threads", None) is not None:
        model["num_threads"] = args.num_threads
    if getattr(args, "output", None):
        pipeline["output_video"] = _resolve_cli_path(args.output)
    if getattr(args, "tracks_output", None):
        pipeline["tracks_output"] = _resolve_cli_path(args.tracks_output)
    if getattr(args, "metrics_output", None):
        pipeline["metrics_output"] = _resolve_cli_path(args.metrics_output)
    if getattr(args, "headless", False):
        pipeline["preview"] = False
    if getattr(args, "preview", False):
        pipeline["preview"] = True
    if getattr(args, "log_level", None):
        logging_override["level"] = args.log_level

    if model:
        overrides["model"] = model
    if pipeline:
        overrides["pipeline"] = pipeline
    if logging_override:
        overrides["logging"] = logging_override

    path = args.config if args.config is not None else DEFAULT_CONFIG_PATH
    return load_config(path, overrides)


def _configure_logging(config: AppConfig) -> None:
    logging.basicConfig(
        level=getattr(logging, config.logging.level, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    logging.getLogger("onnxruntime").setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------
def _doctor_report(config: AppConfig) -> dict[str, Any]:
    report: dict[str, Any] = {
        "qorgau_version": __version__,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "hardware": hardware_info(),
        "total_ram_mb": None if (ram := read_total_ram_mb()) is None else round(ram, 1),
        "config": {"valid": True, "summary": config.to_dict()},
        "model": {},
        "checks": {},
    }
    checks: dict[str, str] = {}

    try:
        import cv2

        checks["opencv"] = f"OK ({cv2.__version__})"
        checks["opencv_gui"] = (
            "OK" if hasattr(cv2, "imshow") else "UNAVAILABLE (headless build; preview disabled)"
        )
    except Exception as exc:  # pragma: no cover - import failure
        checks["opencv"] = f"FAIL ({exc})"

    try:
        import onnxruntime

        checks["onnxruntime"] = f"OK ({onnxruntime.__version__})"
        checks["providers"] = ", ".join(onnxruntime.get_available_providers())
    except Exception as exc:  # pragma: no cover
        checks["onnxruntime"] = f"FAIL ({exc})"

    manifest_path = config.model.resolved_manifest_path()
    try:
        entries = load_manifest(manifest_path)
        checks["manifest"] = f"OK ({manifest_path.name}, {len(entries)} entries)"
    except ModelError as exc:
        entries = {}
        checks["manifest"] = f"FAIL ({exc})"

    weights = config.model.resolved_path()
    entry = entries.get(config.model.name)
    if entry is None:
        checks["weights"] = f"MISSING (model '{config.model.name}' not in manifest)"
    elif not weights.is_file():
        checks["weights"] = (
            f"ABSENT ({weights}) - run: python scripts/download_models.py --model "
            f"{config.model.name}"
        )
    else:
        observed = compute_sha256(weights)
        if observed == entry.sha256:
            checks["weights"] = f"OK ({weights.name}, sha256 verified)"
        else:
            checks["weights"] = f"CORRUPT (sha256 mismatch: {observed[:12]}...)"

    report["model"] = {
        "name": config.model.name,
        "path": str(weights),
        "exists": weights.is_file(),
        "manifest": str(manifest_path),
        "input_size": list(config.model.input_size),
        "device": config.model.device,
        "threads": config.model.effective_threads(),
    }
    report["checks"] = checks
    return report


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = _load_config(args)
    _configure_logging(config)
    report = _doctor_report(config)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        hw = report["hardware"]
        print(f"QORGAU AI {report['qorgau_version']} - environment audit")
        print(f"  OS            : {hw['os']} {hw['os_release']} ({hw['machine']})")
        print(f"  CPU           : {hw['cpu_model']} ({hw['logical_cores']} logical cores)")
        print(f"  RAM           : {report['total_ram_mb']} MiB total")
        print(f"  Python        : {report['python']} ({report['executable']})")
        for key, value in report["checks"].items():
            print(f"  {key:<13} : {value}")
        print(f"  config        : {json.dumps(report['config']['summary'], sort_keys=True)}")
    blocked = any(str(v).startswith(("FAIL", "CORRUPT")) for v in report["checks"].values())
    return EXIT_ERROR if blocked else EXIT_OK


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
def _cmd_models(args: argparse.Namespace) -> int:
    config = _load_config(args)
    _configure_logging(config)
    manifest_path = config.model.resolved_manifest_path()

    if args.download:
        entries = load_manifest(manifest_path)
        if args.download not in entries:
            print(
                f"error: model '{args.download}' is not in {manifest_path}; "
                f"available: {', '.join(sorted(entries))}",
                file=sys.stderr,
            )
            return EXIT_ERROR
        entry = entries[args.download]
        target = config.model.resolved_path().parent / entry.filename
        if target.is_file() and not args.force:
            try:
                verify_model_file(target, entry)
            except ModelIntegrityError as exc:
                print(f"warning: existing weights failed verification:\n{exc}", file=sys.stderr)
            else:
                print(f"{entry.name} already present and verified: {target}")
                print("Nothing to do (use --force to re-download).")
                return EXIT_OK
        last_print = 0.0

        def progress(received: int, total: int) -> None:
            nonlocal last_print
            now = time.monotonic()
            if now - last_print < 0.2 and received != total:
                return
            last_print = now
            if total:
                pct = 100.0 * received / total
                print(
                    f"\r  downloading {entry.filename}: {pct:5.1f}% " f"({received}/{total} bytes)",
                    end="",
                    flush=True,
                )
            else:
                print(f"\r  downloading {entry.filename}: {received} bytes", end="", flush=True)

        print(f"Downloading {entry.name} {entry.version} from {entry.url}")
        print(f"  license: {entry.license} ({entry.license_url})")
        target = download_model(
            entry,
            destination_dir=config.model.resolved_path().parent,
            force=args.force,
            progress=progress,
        )
        print(f"\n  stored : {target}")
        print("  sha256 : verified against models/manifest.json")
        return EXIT_OK

    entries = load_manifest(manifest_path)
    rows = []
    for entry in entries.values():
        path = config.model.resolved_path().parent / entry.filename
        status = "absent"
        observed = None
        if path.is_file():
            observed = compute_sha256(path)
            status = "verified" if observed == entry.sha256 else "checksum-mismatch"
        rows.append(
            {
                "name": entry.name,
                "version": entry.version,
                "file": str(path),
                "status": status,
                "sha256": entry.sha256,
                "observed_sha256": observed,
                "license": entry.license,
                "bytes": entry.size_bytes,
                "backend": entry.backend,
                "input_size": list(entry.input_size),
                "url": entry.url,
            }
        )
    if args.json:
        print(json.dumps({"manifest": str(manifest_path), "models": rows}, indent=2))
    else:
        print(f"manifest: {manifest_path}")
        for row in rows:
            print(f"  {row['name']} {row['version']} [{row['status']}]")
            print(f"    file   : {row['file']}")
            print(
                f"    license: {row['license']}  backend: {row['backend']}  "
                f"input: {row['input_size'][0]}x{row['input_size'][1]}"
            )
            print(f"    sha256 : {row['sha256']}")
            if row["status"] == "absent":
                print(f"    acquire: python scripts/download_models.py --model {row['name']}")
    return EXIT_OK


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def _format_summary(result) -> str:
    m = result.metrics.to_dict()
    lat = m["latencies"]
    lines = [
        f"stop reason      : {result.stop_reason}",
        f"frames processed : {m['frames_processed']} "
        f"(read {m['frames_read']}, skipped {m['frames_skipped']}, dropped {m['frames_dropped']})",
        f"processed FPS    : {m['processed_fps']} (input {m['input_fps']} fps)",
        f"tracks observed  : {result.observations_written} observations, "
        f"{m['total_tracks_created']} tracks created",
        f"end-to-end mean  : {lat['frame_total_ms']['mean_ms']} ms  "
        f"p95 {lat['frame_total_ms']['p95_ms']} ms",
        f"inference mean   : {lat['inference_ms']['mean_ms']} ms  "
        f"preprocess {lat['preprocess_ms']['mean_ms']} ms  "
        f"postprocess {lat['postprocess_ms']['mean_ms']} ms  "
        f"tracking {lat['tracking_ms']['mean_ms']} ms",
        f"peak RSS         : {m['ram_rss_mb']} MiB",
    ]
    if result.output_video:
        lines.append(f"annotated video  : {result.output_video}")
    if result.tracks_output:
        lines.append(f"tracks JSONL     : {result.tracks_output}")
    return "\n".join(lines)


def _cmd_run(args: argparse.Namespace) -> int:
    config = _load_config(args)
    _configure_logging(config)
    LOGGER.info("source: %s", describe_source(args.source))

    pipeline = VisionPipeline.from_config(
        config, args.source, allow_network=args.allow_network_stream
    )
    try:
        result = pipeline.run(max_frames=args.max_frames)
    finally:
        pipeline.close()

    print(_format_summary(result))
    if config.pipeline.metrics_output:
        path = write_metrics_json(result.metrics, config.pipeline.metrics_output)
        print(f"metrics JSON    : {path}")
    return EXIT_OK


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------
def _cmd_benchmark(args: argparse.Namespace) -> int:
    config = _load_config(args)
    _configure_logging(config)
    # Benchmarks are always headless and never write video/JSONL: those would
    # distort the measurement they are supposed to report.
    config = replace(
        config,
        pipeline=replace(config.pipeline, preview=False, output_video=None, tracks_output=None),
    )

    payload = run_benchmark(
        config,
        args.source,
        frames=args.frames,
        warmup=args.warmup,
        label=args.label,
        allow_network=args.allow_network_stream,
    )
    target = args.output
    if target is None:
        target = str(Path("artifacts") / "benchmark.json")
    path = write_benchmark(payload, target)
    metrics = payload["metrics"]
    print(
        f"benchmark '{payload['label'] or 'unlabelled'}': "
        f"{metrics['frames_processed']} measured frames, "
        f"{metrics['processed_fps']} processed FPS, "
        f"mean {metrics['latencies']['frame_total_ms']['mean_ms']} ms, "
        f"p95 {metrics['latencies']['frame_total_ms']['p95_ms']} ms, "
        f"peak RSS {metrics['ram_rss_mb']} MiB"
    )
    print(f"report: {path}")
    return EXIT_OK


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            return _cmd_doctor(args)
        if args.command == "models":
            return _cmd_models(args)
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "benchmark":
            return _cmd_benchmark(args)
        parser.error(f"unknown command {args.command}")
        return EXIT_ERROR
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except (ModelError, DetectorError, VideoSourceError, PipelineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
