"""Run with `python -m qorgau.research`. Research tools never run in serving paths."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from qorgau.research.acquire import acquire
from qorgau.research.data import freeze, load_partition, pixels
from qorgau.research.deploy import benchmark, evaluate, export, seal
from qorgau.research.evaluation import event_report
from qorgau.research.experiment import Experiment, train
from qorgau.research.io import canonical, local_file, publish, read_json, sha256
from qorgau.research.tracking import tracking_report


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
    options("freeze", "spec", "root")
    verify = options("verify", "lock", "root", output=False)
    verify.add_argument("--sha256", required=True)
    options("validate-config", "config", output=False)
    training = options("train", "config", "lock", "root")
    training.add_argument("--pretrained", type=Path)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--epochs-this-call", type=int)
    exporting = options("export", "checkpoint", "lock", "root")
    exporting.add_argument("--samples", type=int, default=12)
    for command in (training, exporting):
        command.add_argument("--upstream", type=Path, default=Path("third_party/yolox"))
    sealing = options("seal", "export", "lock")
    sealing.add_argument("--rationale", required=True)
    detection = options("evaluate", "export", "lock", "root")
    detection.add_argument("--partition", choices=("validation", "test"), default="validation")
    detection.add_argument("--selection", type=Path)
    bench = options("benchmark", "export", "lock", "root")
    bench.add_argument("--limit", type=int, default=240)
    bench.add_argument("--warmup", type=int, default=20)
    tracking = options("tracking", "input")
    events = options("events", "input")
    for command in (detection, tracking, events):
        command.add_argument("--draws", type=int, default=1000)
        command.add_argument("--seed", type=int, default=20261205)
    return cli


def dispatch(args: argparse.Namespace) -> dict:
    match args.command:
        case "acquire":
            paths = acquire(read_json(args.spec), args.root, args.approved)
            return {"verified_assets": [str(path) for path in paths]}
        case "freeze":
            freeze(args.root, read_json(args.spec), args.output)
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
            )
            return {
                "epochs": len(result["history"]),
                "synthetic": result["synthetic"],
                "best_epoch": result["best_epoch"],
            }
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
        subprocess.CalledProcessError,
    ) as error:
        cli.exit(
            2,
            f"Research command failed using the supplied inputs: {error}\nSee docs/v3-gpu-runbook.md.\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
