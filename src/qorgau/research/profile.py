"""Read-only GPU launch preparation and measured-cost projection."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

from qorgau.research.data import load_partition
from qorgau.research.experiment import YOLOX_PIN, Experiment, _transfer, build_model
from qorgau.research.io import local_file, read_json, require_digest, sha256

NANO_PROFILE = {
    "architecture": "yolox-nano",
    "size": 416,
    "batch_size": 8,
    "accumulation": 2,
    "device": "cuda",
    "amp": True,
    "epochs": 1,
    "max_train_images": 256,
}


def profile_preflight(
    config_path: Path,
    config_digest: str,
    lock: Path,
    root: Path,
    checkpoint: Path,
    rights_path: Path,
    upstream: Path,
) -> dict:
    require_digest(config_path, config_digest)
    config = Experiment.load(config_path)
    if (
        any(getattr(config, key) != value for key, value in NANO_PROFILE.items())
        or config.augmentation
    ):
        raise ValueError("Use the fixed, unaugmented first Nano CUDA profiling recipe")
    rights = read_json(rights_path)
    if (
        not config.checkpoint_sha256
        or rights.get("research_use") != "authorized"
        or rights.get("dataset_lock_sha256") != config.dataset_lock_sha256
        or rights.get("checkpoint_sha256") != config.checkpoint_sha256
        or rights.get("config_sha256") != config_digest
        or rights.get("reference") != config.checkpoint_rights_reference
        or any(
            not isinstance(rights.get(key), str)
            or not rights[key].strip()
            or rights[key].startswith("SET_")
            for key in ("reference", "reviewed_by")
        )
    ):
        raise ValueError("A private research authorization must bind the data lock and checkpoint")
    partitions = {
        role: load_partition(lock, config.dataset_lock_sha256, role)
        for role in ("train", "validation")
    }
    if any(payload["info"]["synthetic"] for payload in partitions.values()):
        raise ValueError("Real GPU profiling requires a real authorized development freeze")
    require_digest(checkpoint, config.checkpoint_sha256)
    media = {}
    for role, payload in partitions.items():
        if not payload["annotations"]:
            raise ValueError(f"The frozen {role} partition has no labelled vehicles")
        total = 0
        for row in payload["images"]:
            image = local_file(root, row["file_name"])
            require_digest(image, row["sha256"])
            total += image.stat().st_size
        media[role] = {"images": len(payload["images"]), "bytes": total}
    transfer = _transfer(build_model(config.architecture, upstream), checkpoint, config)
    return {
        "status": "READY_FOR_GPU_PROFILE",
        "hardware_target": "NVIDIA L4 24 GB",
        "upstream": YOLOX_PIN,
        "config_sha256": config_digest,
        "dataset_lock_sha256": config.dataset_lock_sha256,
        "validation_manifest_sha256": sha256(lock.with_name("validation.json")),
        "checkpoint_sha256": config.checkpoint_sha256,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "matched_tensors": transfer["matched_tensors"],
        "media": media,
        "data_filesystem_free_bytes": shutil.disk_usage(root).free,
        "launch_executed": False,
    }


def estimate_cost(
    receipt: dict,
    images: int,
    epochs: int,
    hourly_rate: float,
    billing_seconds: int,
    overhead_seconds: float,
    fixed_cost: float,
) -> dict:
    cfg = receipt.get("config", {})
    history = receipt.get("history", [])
    if (
        receipt.get("synthetic") is not False
        or not history
        or any(cfg.get(key) != value for key, value in NANO_PROFILE.items())
        or cfg.get("augmentation")
    ):
        raise ValueError(
            "Cost estimates require a measured real run of the fixed Nano CUDA profile"
        )
    if min(images, epochs, billing_seconds) < 1 or any(
        not math.isfinite(value) or value < 0
        for value in (hourly_rate, overhead_seconds, fixed_cost)
    ):
        raise ValueError("Provide positive sizes and billing increment and finite quoted costs")
    epoch = history[0]
    throughput = epoch["training_images_per_s"]
    validation_s = epoch["validation_s"]
    if (
        not math.isfinite(throughput)
        or throughput <= 0
        or not math.isfinite(validation_s)
        or validation_s < 0
    ):
        raise ValueError("Profile receipt has invalid throughput or validation duration")
    projected_s = epochs * (images / throughput + validation_s) + overhead_seconds
    billed_s = math.ceil(projected_s / billing_seconds) * billing_seconds
    return {
        "measured_images_per_s": throughput,
        "measured_validation_s": validation_s,
        "planned_images_per_epoch": images,
        "planned_epochs": epochs,
        "projected_seconds": projected_s,
        "billed_seconds": billed_s,
        "quoted_hourly_rate": hourly_rate,
        "quoted_fixed_cost": fixed_cost,
        "estimated_total": billed_s / 3600 * hourly_rate + fixed_cost,
        "assumptions": "Same hardware, batch, resolution, AMP, loop, storage and validation scope",
    }
