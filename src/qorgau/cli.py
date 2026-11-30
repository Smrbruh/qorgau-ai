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
from .intelligence.engine import ViolationEngine
from .intelligence.evaluation import (
    HELDOUT_SEED_BASE,
    ablation_suite,
    build_suite,
    run_suite,
    stress_test,
)
from .intelligence.policies import DEMO_POLICY, PolicyError, load_policy
from .intelligence.serialization import EventJsonlWriter, replay
from .intelligence.zones import ZoneConfigError, load_zones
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
    run.add_argument(
        "--low-confidence",
        type=float,
        default=None,
        help="lower bound for detections kept for tracker association (default 0.1)",
    )
    run.add_argument("--nms", type=float, default=None, help="NMS IoU threshold (0-1]")
    run.add_argument(
        "--roi",
        default=None,
        metavar="x,y,w,h",
        help="normalised inference ROI in [0,1] (crop inference); default: full frame",
    )
    run.add_argument(
        "--enhance-low-light",
        action="store_true",
        help="experimental: apply bounded CLAHE/gamma before detection on low-light frames",
    )
    run.add_argument(
        "--no-quality",
        action="store_true",
        help="disable frame-quality assessment (slightly faster, no quality flags)",
    )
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
        "--zones",
        default=None,
        help="zone configuration YAML; enables P2 potential-event generation",
    )
    run.add_argument("--policy", default=None, help="intelligence policy YAML override")
    run.add_argument("--events-output", default=None, help="potential event JSONL output path")
    run.add_argument("--evidence-dir", default=None, help="evidence reference directory")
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
        "--zones",
        default=None,
        help="zone configuration YAML to include AST-VDE in the benchmark",
    )
    bench.add_argument("--policy", default=None, help="intelligence policy YAML override")
    bench.add_argument(
        "--allow-network-stream",
        action="store_true",
        help="explicitly authorize a network stream for benchmarking",
    )
    zones_parser = sub.add_parser("validate-zones", help="validate a zone/calibration file")
    _add_common(zones_parser)
    zones_parser.add_argument("--zones", required=True, help="zone configuration YAML")
    zones_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    analyze = sub.add_parser("analyze-tracks", help="replay a P1 track JSONL through AST-VDE")
    _add_common(analyze)
    analyze.add_argument("--input", required=True, help="P1 tracks JSONL")
    analyze.add_argument(
        "--timeline",
        default=None,
        help="frame timeline sidecar (default: <input stem>.timeline.jsonl when present)",
    )
    analyze.add_argument("--zones", required=True, help="zone configuration YAML")
    analyze.add_argument("--output", required=True, help="potential events JSONL")
    analyze.add_argument("--policy", default=None, help="policy YAML override")
    analyze.add_argument("--source-id", default=None, help="source id when the file has several")
    analyze.add_argument("--session-id", default=None, help="session id override for old JSONL")
    analyze.add_argument("--summary", default=None, help="optional summary JSON path")

    intel = sub.add_parser(
        "benchmark-intelligence", help="synthetic evaluation, baselines, ablation and stress test"
    )
    _add_common(intel)
    intel.add_argument("--policy", default=None, help="policy YAML (default: demo policy)")
    intel.add_argument("--scenarios", type=int, default=0, help="limit scenario kinds (0 = all)")
    intel.add_argument(
        "--output", default="artifacts/evaluation", help="output directory for JSON reports"
    )
    intel.add_argument("--skip-ablation", action="store_true")
    intel.add_argument("--skip-stress", action="store_true")

    serve = sub.add_parser("serve", help="run the local control center (P3 API + UI)")
    _add_common(serve)
    serve.add_argument("--host", default="127.0.0.1", help="bind address (loopback by default)")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--db", default=None, help="SQLite path (default: artifacts/control_center)")
    serve.add_argument("--runs", type=Path, help="managed evidence root")
    serve.add_argument("--trusted-host", action="append", default=[], help="explicit host name")
    serve.add_argument("--secure-cookies", action="store_true", help="require HTTPS browser origin")
    serve.add_argument("--config-baseline", type=Path, help="require this trusted SHA-256 baseline")
    serve.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow binding a non-loopback interface (requires an authorized deployment)",
    )
    from .api.security_cli import add_commands

    add_commands(sub.add_parser("security", help="local integrity verification and backup"))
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


def _parse_roi(value: str) -> list[float]:
    parts = [chunk.strip() for chunk in value.replace(";", ",").split(",")]
    if len(parts) != 4:
        raise ValueError(f"expected x,y,w,h, got {value!r}")
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"expected numeric ROI values, got {value!r}") from exc
    if any(not 0.0 <= number <= 1.0 for number in numbers):
        raise ValueError(f"ROI values must be normalised to [0, 1], got {value!r}")
    return numbers


def _resolve_cli_path(value: str | None) -> str | None:
    if value is None:
        return None
    return str(Path(value).expanduser().resolve())


def _load_config(args: argparse.Namespace) -> AppConfig:
    overrides: dict[str, Any] = {}
    model: dict[str, Any] = {}
    pipeline: dict[str, Any] = {}
    quality: dict[str, Any] = {}
    intelligence: dict[str, Any] = {}
    logging_override: dict[str, Any] = {}

    if getattr(args, "device", None):
        model["device"] = args.device
    if getattr(args, "confidence", None) is not None:
        model["confidence_threshold"] = args.confidence
    if getattr(args, "low_confidence", None) is not None:
        model["low_confidence_threshold"] = args.low_confidence
    if getattr(args, "nms", None) is not None:
        model["nms_threshold"] = args.nms
    if getattr(args, "input_size", None):
        model["input_size"] = _parse_input_size(args.input_size)
    if getattr(args, "roi", None):
        model["inference_roi"] = _parse_roi(args.roi)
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
    if getattr(args, "zones", None):
        pipeline["zones_path"] = _resolve_cli_path(args.zones)
        intelligence["zones_path"] = _resolve_cli_path(args.zones)
    if getattr(args, "events_output", None):
        pipeline["events_output"] = _resolve_cli_path(args.events_output)
        intelligence["events_output"] = _resolve_cli_path(args.events_output)
    if getattr(args, "evidence_dir", None):
        pipeline["evidence_dir"] = _resolve_cli_path(args.evidence_dir)
        intelligence["evidence_dir"] = _resolve_cli_path(args.evidence_dir)
    if getattr(args, "policy", None):
        intelligence["policy_path"] = _resolve_cli_path(args.policy)
    if getattr(args, "enhance_low_light", False):
        quality["enhance_low_light"] = True
    if getattr(args, "no_quality", False):
        quality["assess"] = False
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
    if quality:
        overrides["quality"] = quality
    if intelligence:
        overrides["intelligence"] = intelligence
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
    if result.timeline_output:
        lines.append(f"frame timeline   : {result.timeline_output}")
    if result.zone_count:
        lines.append(
            f"intelligence     : {result.zone_count} zone(s), "
            f"{result.events_emitted} potential event(s) opened, "
            f"{result.events_closed} closed/interrupted (human review required)"
        )
    measured_quality = {flag: count for flag, count in result.quality_counts.items() if count}
    if measured_quality:
        lines.append(f"frame quality    : {measured_quality}")
    if result.timestamp_regressions:
        lines.append(f"timestamp fixes  : {result.timestamp_regressions} non-monotonic frame(s)")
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
def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api.app import create_app
    from .api.perimeter import LOOPBACK_HOSTS

    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote:
        print(
            "error: refusing to bind a non-loopback interface without --allow-remote "
            "(the control center has local authentication only)",
            file=sys.stderr,
        )
        return EXIT_ERROR
    if args.port < 1 or args.port > 65535:
        print("error: port must be between 1 and 65535", file=sys.stderr)
        return EXIT_ERROR
    if args.host not in LOOPBACK_HOSTS and not args.trusted_host:
        print("error: remote binding requires --trusted-host", file=sys.stderr)
        return EXIT_ERROR
    app = create_app(
        db_path=args.db,
        runs_dir=args.runs,
        trusted_hosts=(*LOOPBACK_HOSTS, *args.trusted_host),
        secure_cookies=args.secure_cookies,
        config_baseline=args.config_baseline,
    )
    generated = app.state.generated_password
    if generated:
        print(
            "initial admin created: username 'admin', generated password printed once below.\n"
            f"  {generated}\n"
            "Change it after first login (POST /api/v1/auth/password).",
            file=sys.stderr,
        )
    print(f"control center: http://{args.host}:{args.port}")
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        access_log=False,
        proxy_headers=False,
        timeout_keep_alive=5,
    )
    return EXIT_OK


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
# P2 commands
# ---------------------------------------------------------------------------
def _cmd_validate_zones(args: argparse.Namespace) -> int:
    try:
        config = load_zones(args.zones)
    except (ZoneConfigError, PolicyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    payload = {
        "zones_file": str(config.path),
        "schema_version": config.schema_version,
        "sources": {
            source_id: {
                "resolution": list(entry.resolution),
                "zones": [
                    {
                        "id": zone.zone_id,
                        "name": zone.name,
                        "type": zone.zone_type.value,
                        "version": zone.version,
                        "points": [list(point.as_tuple()) for point in zone.points],
                        "area_px": round(zone.area, 2),
                    }
                    for zone in entry.zones
                ],
                "calibration": None if entry.calibration is None else entry.calibration.to_dict(),
            }
            for source_id, entry in config.sources.items()
        },
        "valid": True,
        "note": (
            "Zones are operator-configured policy areas, not verified road-marking "
            "restrictions. Calibration residuals are fitting residuals, not proof of "
            "real-world calibration accuracy."
        ),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"zone configuration OK: {config.path}")
        for source_id, entry in config.sources.items():
            print(f"  source {source_id} ({entry.resolution[0]}x{entry.resolution[1]})")
            for zone in entry.zones:
                print(
                    f"    zone {zone.zone_id} [{zone.zone_type.value}] "
                    f"v{zone.version} area={zone.area:.0f}px"
                )
            if entry.calibration is None:
                print("    calibration: none (UNCALIBRATED: pixel proxies only)")
            else:
                calibration = entry.calibration
                print(
                    f"    calibration {calibration.calibration_id}: "
                    f"rmse={calibration.reprojection_rmse_m:.3f}m "
                    f"held_out={calibration.held_out_rmse_m} "
                    f"reliability={calibration.reliability:.2f}"
                )
    return EXIT_OK


def _cmd_analyze_tracks(args: argparse.Namespace) -> int:
    config = _load_config(args)
    _configure_logging(config)
    try:
        zone_config = load_zones(args.zones)
    except ZoneConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if args.source_id:
        entry = zone_config.for_source(args.source_id)
        if entry is None:
            print(f"error: source '{args.source_id}' is not in {args.zones}", file=sys.stderr)
            return EXIT_ERROR
    elif len(zone_config.sources) == 1:
        entry = next(iter(zone_config.sources.values()))
    else:
        print(
            "error: the zone file has several sources; pass --source-id "
            f"({', '.join(sorted(zone_config.sources))})",
            file=sys.stderr,
        )
        return EXIT_ERROR

    policy_path = args.policy or config.intelligence.policy_path
    try:
        policy = load_policy(policy_path) if policy_path else DEMO_POLICY
    except PolicyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    timeline = args.timeline
    if timeline is None:
        candidate = Path(args.input).with_suffix(".timeline.jsonl")
        timeline = str(candidate) if candidate.is_file() else None
    calibrations = {entry.source_id: entry.calibration} if entry.calibration else {}
    engine = ViolationEngine(
        list(entry.zones),
        policy,
        calibrations=calibrations,
        enable_context=config.intelligence.enable_context,
        enable_quality_gates=config.intelligence.enable_quality_gates,
        enable_occlusion_handling=config.intelligence.enable_occlusion_handling,
        enable_spatial_hysteresis=config.intelligence.enable_spatial_hysteresis,
        enable_robust_motion=config.intelligence.enable_robust_motion,
    )
    events = replay(
        engine,
        args.input,
        timeline_path=timeline,
        session_id=args.session_id,
        source_id=entry.source_id,
        resolution=entry.resolution,
    )
    target = Path(args.output)
    with EventJsonlWriter(target) as writer:
        for event in events:
            writer.write_event(event, "replay_final")
    summary = {
        "input": str(args.input),
        "timeline": None if timeline is None else str(timeline),
        "zones": str(args.zones),
        "policy_id": policy.policy_id,
        "events": len(events),
        "by_lifecycle": _count(events, "lifecycle_status"),
        "by_review": _count(events, "review_status"),
        "by_context": _count(events, "contextual_state"),
        "calibration_mode": events[0].calibration_mode if events else None,
        "engine_stats": engine.stats,
        "timeline_used": timeline is not None,
        "note": (
            "Potential events for human review only. Without a timeline sidecar, missing "
            "frames are treated as unprocessed, never as observed-empty."
        ),
    }
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"replayed {args.input}: {summary['events']} potential event(s) -> {target} "
        f"(policy {policy.policy_id}, timeline {'yes' if timeline else 'no'})"
    )
    return EXIT_OK


def _count(events, attribute: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        value = getattr(event, attribute)
        key = value.value if hasattr(value, "value") else str(value)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _cmd_benchmark_intelligence(args: argparse.Namespace) -> int:
    config = _load_config(args)
    _configure_logging(config)
    policy_path = args.policy or config.intelligence.policy_path
    try:
        policy = load_policy(policy_path) if policy_path else DEMO_POLICY
    except PolicyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    count = args.scenarios if args.scenarios > 0 else None
    dev_suite = build_suite(seed_base=0, count=count)
    held_suite = build_suite(seed_base=HELDOUT_SEED_BASE, count=count)

    baselines: dict[str, object] = {
        "label": "SYNTHETIC",
        "policy_id": policy.policy_id,
        "development_scenarios": len(dev_suite),
        "held_out_scenarios": len(held_suite),
        "held_out_seed_base": HELDOUT_SEED_BASE,
        "methods": {},
    }
    for method in ("B0", "B1", "B2", "B3", "B4"):
        report, _predictions, timings = run_suite(held_suite, policy, method=method)
        frames = sum(len(f) for scenario in held_suite for f in [list(_frames_for(scenario))])
        total_seconds = sum(timings.values())
        baselines["methods"][method] = {
            "aggregate": report["aggregate"],
            "engine_seconds": round(total_seconds, 4),
            "engine_ms_per_frame": round(1000.0 * total_seconds / frames, 3) if frames else None,
        }
    (output_dir / "baselines.json").write_text(
        json.dumps(baselines, indent=2) + "\n", encoding="utf-8"
    )

    if not args.skip_ablation:
        ablation = ablation_suite(held_suite, policy)
        (output_dir / "ablation.json").write_text(
            json.dumps(ablation, indent=2) + "\n", encoding="utf-8"
        )
    if not args.skip_stress:
        performance = {
            "label": "SYNTHETIC",
            "engine_only": stress_test([10, 50, 100], frames=300),
            "note": "Engine-only load test; detector throughput is measured separately.",
        }
        (output_dir / "performance.json").write_text(
            json.dumps(performance, indent=2) + "\n", encoding="utf-8"
        )

    print(f"synthetic evaluation written to {output_dir}")
    for method, payload in baselines["methods"].items():
        aggregate = payload["aggregate"]
        print(
            f"  {method}: P={aggregate['precision']:.3f} R={aggregate['recall']:.3f} "
            f"F1={aggregate['f1']:.3f} FP={aggregate['fp']} FN={aggregate['fn']} "
            f"onset={aggregate['mean_onset_error_s']}s "
            f"engine={payload['engine_ms_per_frame']}ms/frame"
        )
    print("  NOTE: synthetic scenario results, not real-world accuracy.")
    return EXIT_OK


def _frames_for(scenario):
    from .intelligence.evaluation.harness import scenario_frames

    return scenario_frames(scenario)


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
        if args.command == "validate-zones":
            return _cmd_validate_zones(args)
        if args.command == "analyze-tracks":
            return _cmd_analyze_tracks(args)
        if args.command == "benchmark-intelligence":
            return _cmd_benchmark_intelligence(args)
        if args.command == "serve":
            return _cmd_serve(args)
        if args.command == "security":
            from .api.security_cli import run

            return run(args)
        parser.error(f"unknown command {args.command}")
        return EXIT_ERROR
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except (
        ModelError,
        DetectorError,
        VideoSourceError,
        PipelineError,
        ZoneConfigError,
        PolicyError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
