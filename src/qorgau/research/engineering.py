"""Prepare and authorize exact training-only transfer payloads."""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import socket
import subprocess
import tarfile
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import freeze, load_partition
from .experiment import Experiment, training_rows
from .io import canonical, fingerprint, local_file, publish, read_json, require_digest, sha256

COCO_NANO = "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b"
PROVIDER = "MASSEDCOMPUTE through NVIDIA Brev"
HARDWARE = "NVIDIA L40S 48 GB"
QUOTED_RATE = 1.18


def stage(root: Path, rights: Path, checkpoint: Path, output: Path, recipe: Path) -> dict:
    """Verify the locally acquired D1 bytes and inventory both payloads without copying media."""
    acquisition = read_json(rights)
    tier = read_json(local_file(root, "plans/D1/tier.json"))
    pin = acquisition["approved_image_lock_sha256"]
    reference = acquisition["image_acquisition_approval_reference"]
    if acquisition["research_use"] != "authorized" or pin != tier["acquisition_sha256"]:
        raise ValueError("D1 acquisition approval must match the existing acquisition lock")
    require_digest(checkpoint, COCO_NANO)
    freeze(
        root,
        {
            "version": 1,
            "synthetic": False,
            "seed": 20261205,
            "sources": [
                {
                    "dataset": "uvh26",
                    "images": "UVH-26-Train/data",
                    "role": "train",
                    "annotations": "plans/D1/annotations.json",
                    "annotations_sha256": tier["annotation_subset_sha256"],
                    "acquisition_lock": "plans/D1/images.acquisition.json",
                    "acquisition_lock_sha256": pin,
                    "rights": {
                        "scope": "local-acquisition",
                        "reference": reference,
                        "reviewed_by": acquisition["reviewed_by"],
                        "approved_image_lock_sha256": pin,
                        "authorization_scope": acquisition.get("authorization_scope"),
                    },
                }
            ],
        },
        output / "frozen",
        engineering=True,
    )
    lock = output / "frozen/lock.json"
    lock_digest = sha256(lock)
    dataset = load_partition(lock, lock_digest, "train", engineering=True)
    base = Experiment(
        **(
            read_json(recipe)
            | {
                "dataset_lock_sha256": lock_digest,
                "checkpoint_sha256": COCO_NANO,
                "checkpoint_rights_reference": None,
                "training_tier": None,
                "mode": "engineering",
                "checkpoint_every": 2,
            }
        )
    )
    if (base.architecture, base.size, base.epochs, base.device, base.amp) != (
        "yolox-nano",
        416,
        12,
        "cuda",
        True,
    ) or base.max_train_images is not None:
        raise ValueError(
            "Use the E1 Nano recipe (416, 12 epochs, CUDA FP16, all eligible D1 images)"
        )
    if len(dataset["images"]) < 256:
        raise ValueError("Profile needs at least 256 eligible D1 images")
    plans = {
        "profile": {
            f"batch{batch}": replace(
                base,
                epochs=1,
                batch_size=batch,
                accumulation=32 // batch,
                max_train_images=256,
                checkpoint_every=1,
            )
            for batch in (8, 16, 32)
        },
        "e1": {"E1": base},
    }
    receipts = {}
    for phase, configs in plans.items():
        target = output / phase
        for label, config in configs.items():
            publish(target / f"{label}.json", canonical(asdict(config)))
        rows = training_rows(dataset, next(iter(configs.values())))
        files = [
            _member("lock.json", lock),
            _member("train.json", lock.with_name("train.json")),
            _member("yolox_nano.pth", checkpoint),
            *[_member(f"{name}.json", target / f"{name}.json") for name in configs],
            *[
                {
                    "name": f"data/{row['file_name']}",
                    "bytes": local_file(root, row["file_name"]).stat().st_size,
                    "sha256": row["sha256"],
                }
                for row in sorted(rows, key=lambda item: item["file_name"])
            ],
        ]
        manifest = {
            "version": 1,
            "phase": phase,
            "mode": "engineering",
            "acquisition_lock_sha256": pin,
            "files": files,
            "images": len(rows),
            "selection_sha256": fingerprint([row["sha256"] for row in rows]),
        }
        path = target / "manifest.json"
        publish(path, canonical(manifest))
        image_bytes = sum(row["bytes"] for row in files if row["name"].startswith("data/"))
        receipts[phase] = {
            "images": len(rows),
            "image_bytes": image_bytes,
            "checkpoint_bytes": checkpoint.stat().st_size,
            "payload_bytes": sum(row["bytes"] for row in files) + path.stat().st_size,
            "tar_bytes": archive_size(files + [_member("manifest.json", path)]),
            "manifest_sha256": sha256(path),
        }
    result = {
        "status": "inventory_only",
        "training_or_transfer_executed": False,
        "provider": PROVIDER,
        "hardware": HARDWARE,
        "quoted_compute_usd_per_hour": QUOTED_RATE,
        "acquisition_lock_sha256": pin,
        "eligible_images": len(dataset["images"]),
        "bundles": receipts,
    }
    publish(output / "staging.json", canonical(result))
    return result


def _member(name: str, file: Path) -> dict:
    return {"name": name, "bytes": file.stat().st_size, "sha256": sha256(file)}


def archive_size(files: list[dict]) -> int:
    block, record = tarfile.BLOCKSIZE, tarfile.RECORDSIZE
    used = sum(block + (row["bytes"] + block - 1) // block * block for row in files) + 2 * block
    return math.ceil(used / record) * record


def authorized(
    manifest_path: Path, authorization: Path, *, remote: bool = False
) -> tuple[dict, dict]:
    grant = read_json(authorization)
    manifest = read_json(manifest_path)
    required = (
        "reference",
        "reviewed_by",
        "data_training_reference",
        "checkpoint_rights_reference",
        "operator_transfer_reference",
        "provider_quote_reference",
        "ssh_destination",
        "remote_hostname",
    )
    if (
        grant.get("version") != 1
        or grant.get("status") != "authorized"
        or grant.get("manifest_sha256") != sha256(manifest_path)
        or grant.get("provider") != PROVIDER
        or grant.get("hardware") != HARDWARE
        or grant.get("compute_usd_per_hour") != QUOTED_RATE
        or type(grant.get("max_seconds")) is not int
        or not 60 <= grant["max_seconds"] <= 86400
        or type(grant.get("approved_all_in_usd")) not in (int, float)
        or not math.isfinite(grant["approved_all_in_usd"])
        or grant["approved_all_in_usd"] < grant["max_seconds"] / 3600 * QUOTED_RATE
        or not re.fullmatch("[a-f0-9]{40}", grant.get("code_commit") or "")
        or any(
            not isinstance(grant.get(key), str)
            or not grant[key].strip()
            or grant[key].startswith("SET_")
            for key in required
        )
    ):
        raise ValueError(
            "Record exact engineering training, checkpoint, host, transfer and spend approval"
        )
    if manifest.get("mode") != "engineering" or manifest.get("phase") not in {"profile", "e1"}:
        raise ValueError("Expected a profile or E1 engineering manifest")
    if remote and (
        socket.gethostname() != grant["remote_hostname"]
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        != grant["code_commit"]
        or subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()
    ):
        raise ValueError(
            "Remote hostname and clean approved repository commit must match the grant"
        )
    return manifest, grant


def check_files(manifest: dict, root: Path) -> None:
    for row in manifest["files"]:
        file = local_file(root, row["name"])
        if file.stat().st_size != row["bytes"]:
            raise ValueError(f"Wrong payload size: {row['name']}")
        require_digest(file, row["sha256"])


def pack(
    phase: Path,
    root: Path,
    checkpoint: Path,
    authorization: Path,
    output: Path,
) -> dict:
    manifest_path = phase / "manifest.json"
    manifest, grant = authorized(manifest_path, authorization)
    records = manifest["files"] + [_member("manifest.json", manifest_path)]
    expected = archive_size(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or shutil.disk_usage(output.parent).free < expected:
        raise ValueError("Choose a new archive path on a volume with enough free bytes")
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.close()
        try:
            with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as archive:
                for row in records:
                    name = row["name"]
                    if name.startswith("data/"):
                        path = local_file(root, name.removeprefix("data/"))
                    elif name == "yolox_nano.pth":
                        path = checkpoint
                    elif name in {"lock.json", "train.json"}:
                        path = local_file(phase.parent, f"frozen/{name}")
                    else:
                        path = local_file(phase, name)
                    require_digest(path, row["sha256"])
                    info = tarfile.TarInfo(name)
                    info.size, info.mode = row["bytes"], 0o600
                    with path.open("rb") as handle:
                        archive.addfile(info, handle)
            if tmp.stat().st_size != expected:
                raise ValueError("Archive differs from the staged transfer byte count")
            os.link(tmp, output)
        finally:
            tmp.unlink(missing_ok=True)
    return {
        "archive_bytes": expected,
        "sha256": sha256(output),
        "approved_destination": grant["ssh_destination"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, arguments in {
        "stage": ("root", "rights", "checkpoint", "output", "recipe"),
        "pack": ("phase", "root", "checkpoint", "authorization", "output"),
        "verify-remote": ("manifest", "authorization"),
    }.items():
        command = commands.add_parser(name)
        for arg in arguments:
            command.add_argument(f"--{arg}", type=Path, required=True)
    args = vars(parser.parse_args())
    try:
        action = args.pop("command")
        if action == "stage":
            result = stage(**args)
        elif action == "pack":
            result = pack(**args)
        else:
            manifest, grant = authorized(args["manifest"], args["authorization"], remote=True)
            check_files(manifest, args["manifest"].parent)
            result = {"phase": manifest["phase"], "max_seconds": grant["max_seconds"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Engineering {action} failed: {exc}\n")
    print(canonical(result).decode().strip())


if __name__ == "__main__":
    main()
