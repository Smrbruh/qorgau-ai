"""Run with `python -m qorgau.research`. Research tools never run in serving paths."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from qorgau.models import ModelError
from qorgau.research.acquire import acquire
from qorgau.research.data import freeze, load_partition, pixels
from qorgau.research.deploy import (
    benchmark,
    evaluate,
    evaluate_baseline,
    export,
    export_engineering,
    seal,
)
from qorgau.research.evaluation import event_report
from qorgau.research.experiment import Experiment, train
from qorgau.research.io import canonical, local_file, publish, read_json, sha256
from qorgau.research.profile import estimate_cost, profile_preflight
from qorgau.research.tracking import tracking_report
from qorgau.research.uvh import TIERS, build_inventory, uvh_plan
from qorgau.vision.detector import DetectorError


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)

    def options(name: str, *paths: str, output: bool = True) -> argparse.ArgumentParser:
        command = commands.add_parser(name)
        for path in paths:
            command.add_argument(f"--{path}", required=True, type=Path)
        if output:
            command.add_argument("--output", type=Path, required=True)
        return command

    download = options("acquire", "spec", "root", output=False)
    download.add_argument("--approved", action="store_true")
    download.add_argument(
        "--file", action="append", help="Select an exact asset path from the lock"
    )
    options("uvh-index")
    plan = options("uvh-plan", "index", "annotation-lock", "annotations", "rights")
    plan.add_argument("--index-sha256", required=True)
    plan.add_argument("--tier", choices=tuple(TIERS), required=True)
    plan.add_argument("--seed", type=int, default=20261205)
    freezing = options("freeze", "spec", "root")
    freezing.add_argument("--engineering", action="store_true")
    verify = options("verify", "lock", "root", output=False)
    verify.add_argument("--sha256", required=True)
    options("validate-config", "config", output=False)
    training = options("train", "config", "lock", "root")
    training.add_argument("--pretrained", type=Path)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--epochs-this-call", type=int)
    training.add_argument("--max-seconds", type=int)
    training.add_argument("--authorization", type=Path)
    preflight = options("gpu-preflight", "config", "lock", "root", "checkpoint", "rights")
    preflight.add_argument("--config-sha256", required=True)
    preflight.add_argument("--transfer-list", type=Path)
    preflight.add_argument("--upstream", type=Path, default=Path("third_party/yolox"))
    cost = options("estimate-cost", "input")
    cost.add_argument("--images", type=int, required=True)
    cost.add_argument("--epochs", type=int, required=True)
    cost.add_argument("--hourly-rate", type=float, required=True)
    cost.add_argument("--billing-seconds", type=int, required=True)
    cost.add_argument("--overhead-seconds", type=float, required=True)
    cost.add_argument("--fixed-cost", type=float, required=True)
    exporting = options("export", "checkpoint", "lock", "root")
    exporting.add_argument("--samples", type=int, default=12)
    engineering_export = options("export-engineering", "checkpoint", "lock")
    for command in (training, exporting, engineering_export):
        command.add_argument("--upstream", type=Path, default=Path("third_party/yolox"))
    sealing = options("seal", "export", "lock")
    sealing.add_argument("--rationale", required=True)
    detection = options("evaluate", "export", "lock", "root")
    detection.add_argument("--partition", choices=("validation", "test"), default="validation")
    detection.add_argument("--selection", type=Path)
    baseline = options("evaluate-baseline", "spec", "lock", "root")
    baseline.add_argument("--lock-sha256", required=True)
    baseline.add_argument("--models-root", type=Path, default=Path.cwd())
    bench = options("benchmark", "export", "lock", "root")
    bench.add_argument("--limit", type=int, default=240)
    bench.add_argument("--warmup", type=int, default=20)
    tracking = options("tracking", "input")
    events = options("events", "input")
    for command in (detection, baseline, tracking, events):
        command.add_argument("--draws", type=int, default=1000)
        command.add_argument("--seed", type=int, default=20261205)
    return cli


def dispatch(args: argparse.Namespace) -> dict:
    match args.command:
        case "acquire":
            spec = read_json(args.spec)
            if args.file:
                names = set(args.file)
                spec["assets"] = [asset for asset in spec["assets"] if asset["file"] in names]
                if names != {asset["file"] for asset in spec["assets"]}:
                    raise ValueError("Each selected file must be present in the acquisition lock")
            paths = acquire(spec, args.root, args.approved)
            return {"verified_assets": [str(path) for path in paths]}
        case "uvh-index":
            return build_inventory(args.output)
        case "uvh-plan":
            return uvh_plan(
                args.index,
                args.index_sha256,
                args.annotation_lock,
                args.annotations,
                read_json(args.rights),
                args.output,
                args.tier,
                args.seed,
            )
        case "freeze":
            freeze(args.root, read_json(args.spec), args.output, engineering=args.engineering)
            return {"lock_sha256": sha256(args.output / "lock.json")}
        case "verify":
            summary = {}
            for role in ("train", "validation"):
                payload = load_partition(args.lock, args.sha256, role)
                for row in payload["images"]:
                    pixels(local_file(args.root, row["file_name"]), row["sha256"])
                summary[role] = len(payload["images"])
            return {"verified_development_images": summary, "lock_sha256": args.sha256}
        case "validate-config":
            config = Experiment.load(args.config)
            return {"architecture": config.architecture, "version": config.version}
        case "train":
            result = train(
                Experiment.load(args.config),
                args.root,
                args.lock,
                args.upstream,
                args.output,
                resume=args.resume,
                pretrained=args.pretrained,
                epochs_this_call=args.epochs_this_call,
                max_seconds=args.max_seconds,
                authorization=args.authorization,
            )
            return {
                "epochs": len(result["history"]),
                "synthetic": result["synthetic"],
                "best_epoch": result["best_epoch"],
                "stop_reason": result["stop_reason"],
            }
        case "export-engineering":
            return export_engineering(args.checkpoint, args.lock, args.upstream, args.output)
        case "export":
            result = export(
                args.checkpoint, args.lock, args.root, args.upstream, args.output, args.samples
            )
            return {
                "onnx_sha256": result["onnx_sha256"],
                "parity_passed": result["parity"]["passed"],
            }
        case "seal":
            return seal(args.export, args.lock, args.rationale, args.output)
        case "evaluate":
            result = evaluate(
                args.export,
                args.lock,
                args.root,
                args.partition,
                args.output,
                selection=args.selection,
                draws=args.draws,
                seed=args.seed,
            )
            return {"synthetic": result["synthetic"], **result["detection"]}
        case "evaluate-baseline":
            result = evaluate_baseline(
                read_json(args.spec),
                args.models_root,
                args.lock,
                args.lock_sha256,
                args.root,
                args.draws,
                args.seed,
            )
        case "gpu-preflight":
            result = profile_preflight(
                args.config,
                args.config_sha256,
                args.lock,
                args.root,
                args.checkpoint,
                args.rights,
                args.upstream,
                transfer_list=args.transfer_list,
            )
        case "estimate-cost":
            result = estimate_cost(
                read_json(args.input),
                args.images,
                args.epochs,
                args.hourly_rate,
                args.billing_seconds,
                args.overhead_seconds,
                args.fixed_cost,
            )
        case "benchmark":
            result = benchmark(args.export, args.lock, args.root, args.warmup, args.limit)
        case "tracking" | "events":
            payload = read_json(args.input)
            if type(payload.get("synthetic")) is not bool or not payload.get("provenance"):
                raise ValueError(
                    "Specify synthetic status and provenance for separately annotated metrics"
                )
            if args.command == "tracking":
                result = tracking_report(payload["sequences"], args.draws, args.seed)
            else:
                result = event_report(payload["scenes"], args.draws, args.seed)
            result.update(synthetic=payload["synthetic"], input_sha256=sha256(args.input))
        case _:
            raise ValueError(f"Unknown research command {args.command}")
    publish(args.output, canonical(result))
    return result


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    try:
        print(json.dumps(dispatch(cli.parse_args(argv)), indent=2, allow_nan=False))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        ModelError,
        DetectorError,
        subprocess.CalledProcessError,
    ) as error:
        cli.exit(
            2,
            f"Research command failed using the supplied inputs: {error}\nSee docs/v3-gpu-runbook.md.\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
