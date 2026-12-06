"""Versioned configuration and a single-device YOLOX experiment runner."""

from __future__ import annotations

import hashlib
import io
import math
import os
import platform
import random
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np

from qorgau.research.augmentation import Augmentation, augment, combine, make_sample, mask_ignored
from qorgau.research.data import load_partition, pixels
from qorgau.research.evaluation import coco_ap
from qorgau.research.io import (
    canonical,
    fingerprint,
    local_file,
    publish,
    read_json,
    sha256,
)
from qorgau.research.uvh import TIERS, ranked_images
from qorgau.training.yolox_adapter import preprocess_yolox
from qorgau.vision.detector import nms

YOLOX_PIN = "419778480ab6ec0590e5d3831b3afb3b46ab2aa3"
MODELS = {
    "yolox-nano": (0.33, 0.25, True),
    "yolox-tiny": (0.33, 0.375, False),
    "yolox-s": (0.33, 0.50, False),
}


@dataclass(frozen=True)
class Experiment:
    version: int
    architecture: str
    dataset_lock_sha256: str
    seed: int
    size: int
    epochs: int
    batch_size: int
    accumulation: int
    learning_rate: float
    weight_decay: float
    patience: int
    ema_decay: float
    device: str
    amp: bool
    threads: int
    nms_iou: float
    operating_score: float
    checkpoint_sha256: str | None = None
    checkpoint_rights_reference: str | None = None
    max_train_images: int | None = None
    training_tier: str | None = None
    tier_seed: int = 20261205
    augmentation: dict | None = None
    mode: str = "scientific"
    checkpoint_every: int = 1

    def __post_init__(self) -> None:
        import re

        integers = (
            self.version,
            self.seed,
            self.size,
            self.epochs,
            self.batch_size,
            self.accumulation,
            self.patience,
            self.threads,
            self.tier_seed,
        )
        if any(type(value) is not int for value in integers) or self.version != 1:
            raise ValueError("Expected version 1 and integer seed, size and run limits")
        if self.architecture not in MODELS:
            raise ValueError(
                f"{self.architecture}: no validated backend. Choose {', '.join(MODELS)}."
            )
        digests = (self.dataset_lock_sha256, self.checkpoint_sha256)
        if any(value is not None and not re.fullmatch("[a-f0-9]{64}", value) for value in digests):
            raise ValueError("Experiment digests must be lowercase SHA-256 strings")
        if not self.dataset_lock_sha256:
            raise ValueError("Experiment must pin a dataset lock")
        if self.mode not in {"scientific", "engineering"} or (
            type(self.checkpoint_every) is not int or self.checkpoint_every < 1
        ):
            raise ValueError(
                "Use scientific or engineering mode and a positive checkpoint interval"
            )
        if self.mode == "scientific" and bool(self.checkpoint_sha256) != bool(
            self.checkpoint_rights_reference
        ):
            raise ValueError(
                "Pretrained checkpoint digest and rights reference must be supplied together"
            )
        if (
            not 0 <= self.seed < 2**32
            or not 0 <= self.tier_seed < 2**32
            or self.size < 64
            or self.size % 32
            or min(self.epochs, self.batch_size, self.accumulation, self.patience, self.threads) < 1
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
            or not math.isfinite(self.weight_decay)
            or self.weight_decay < 0
            or not 0 <= self.ema_decay < 1
            or not 0 < self.nms_iou <= 1
            or not 0.001 <= self.operating_score <= 1
        ):
            raise ValueError("Invalid experiment hyperparameters. Check docs/v3-gpu-runbook.md.")
        if (
            self.device not in {"cpu", "cuda"}
            or type(self.amp) is not bool
            or (self.amp and self.device != "cuda")
        ):
            raise ValueError("Use cpu or cuda. AMP requires cuda.")
        if self.max_train_images is not None and (
            type(self.max_train_images) is not int or self.max_train_images < 1
        ):
            raise ValueError("A profiling image limit must be a positive integer")
        if self.training_tier is not None and self.training_tier not in TIERS:
            raise ValueError("Choose D1, D2 or D3 for the training tier")
        if self.augmentation is not None:
            Augmentation(**self.augmentation)

    @classmethod
    def load(cls, path: Path) -> Experiment:
        return cls(**read_json(path))


def build_model(architecture: str, upstream: Path):
    import torch.nn as nn

    pinned = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(upstream), "status", "--porcelain", "--", "yolox"], text=True
    ).strip()
    if pinned != YOLOX_PIN or dirty:
        raise ValueError(f"{upstream}: initialize the clean pinned YOLOX submodule at {YOLOX_PIN}")
    upstream = upstream.resolve()
    sys.path.insert(0, str(upstream))
    import yolox
    from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

    if not Path(yolox.__file__).resolve().is_relative_to(upstream):
        raise ValueError("A different YOLOX installation is already loaded")
    depth, width, depthwise = MODELS[architecture]
    backbone = YOLOPAFPN(depth, width, depthwise=depthwise)
    head = YOLOXHead(4, width, depthwise=depthwise)
    model = YOLOX(backbone, head)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eps = 1e-3
            module.momentum = 0.03
    head.initialize_biases(1e-2)
    return model


def _transfer(model, path: Path, config: Experiment) -> dict:
    import torch

    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != config.checkpoint_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}. Restore the pinned checkpoint.")
    payload = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    source = payload.get("model", payload)
    state = model.state_dict()
    mismatched = sorted(
        key for key in state if key not in source or state[key].shape != source[key].shape
    )
    class_logits = {key for key in state if key.startswith("head.cls_preds.")}
    if (
        set(mismatched) != class_logits
        or set(state) != set(source)
        or any(
            source[key].shape[0] != 80 or source[key].shape[1:] != state[key].shape[1:]
            for key in class_logits
        )
    ):
        raise ValueError("Checkpoint must match this YOLOX architecture with an 80-class COCO head")
    model.load_state_dict(
        {key: value for key, value in source.items() if key not in class_logits}, strict=False
    )
    return {
        "checkpoint_sha256": config.checkpoint_sha256,
        "reinitialized": mismatched,
        "matched_tensors": len(state) - len(mismatched),
    }


def selected_rows(payload: dict, root: Path, size: int):
    for row in payload["images"]:
        image, _ = pixels(local_file(root, row["file_name"]), row["sha256"])
        tensor, scale = preprocess_yolox(image, (size, size))
        yield row, tensor, scale


def decoded_rows(output: np.ndarray, image: dict, scale: float, iou: float) -> list[dict]:
    rows = np.asarray(output)[0]
    if rows.ndim != 2 or rows.shape[1] != 9 or not np.isfinite(rows).all():
        raise ValueError("Expected finite decoded YOLOX [1, N, 9] output")
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    boxes /= scale
    boxes[:, ::2] = boxes[:, ::2].clip(0, image["width"])
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, image["height"])
    scores = rows[:, 4:5] * rows[:, 5:]
    return prediction_rows(boxes, scores, image["id"], iou)


def prediction_rows(boxes: np.ndarray, scores: np.ndarray, image_id: int, iou: float) -> list[dict]:
    """Common four-vehicle score floor, cap and NMS policy for V3 comparisons."""
    valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    result = []
    for cls in range(4):
        indices = np.flatnonzero(valid & (scores[:, cls] >= 0.001))
        # Bound candidate count before NMS, and use the same cap for every experiment.
        indices = indices[np.argsort(-scores[indices, cls], kind="stable")[:3000]]
        for selected in nms(boxes[indices], scores[indices, cls], iou)[:100]:
            index = indices[selected]
            x, y, right, bottom = map(float, boxes[index])
            result.append(
                {
                    "image_id": image_id,
                    "category_id": cls + 1,
                    "bbox": [x, y, right - x, bottom - y],
                    "score": float(scores[index, cls]),
                }
            )
    return result


@dataclass(frozen=True)
class TrainSamples:
    root: Path
    labels: dict
    ignored: dict
    pool: list[dict]
    positions: dict[int, int]
    augmentation: Augmentation

    def _read(self, row: dict):
        image, _ = pixels(local_file(self.root, row["file_name"]), row["sha256"])
        return make_sample(image, self.labels[row["id"]], self.ignored[row["id"]])

    def example(self, row: dict, config: Experiment, epoch: int):
        rng = np.random.default_rng([config.seed, epoch, row["id"]])
        settings = self.augmentation
        primary = augment(self._read(row), settings, rng)
        mosaic = bool(settings.mosaic and rng.random() < settings.mosaic)
        mixup = bool(settings.mixup and rng.random() < settings.mixup)
        if not (mosaic or mixup):
            return primary
        position = self.positions[row["id"]]
        indices = rng.choice(len(self.pool) - 1, size=3 if mosaic else 1, replace=False)
        extras = [self.pool[index + (index >= position)] for index in indices]
        return combine(
            [primary, *(augment(self._read(other), settings, rng) for other in extras)],
            config.size,
            mosaic=mosaic,
        )


def _batch(inputs: list[dict], dataset: TrainSamples, config: Experiment, epoch: int):
    import torch

    images, target_rows = [], []
    for row in inputs:
        sample = dataset.example(row, config, epoch)
        tensor, scale = preprocess_yolox(mask_ignored(sample), (config.size, config.size))
        images.append(tensor[0])
        formatted = []
        for (x, y, x2, y2), label in zip(sample.boxes, sample.classes, strict=True):
            if label < 0:
                continue
            w, h = x2 - x, y2 - y
            formatted.append(
                [
                    label,
                    (x + w / 2) * scale,
                    (y + h / 2) * scale,
                    w * scale,
                    h * scale,
                ]
            )
        target_rows.append(formatted)
    targets = torch.zeros((len(inputs), max(1, max(map(len, target_rows))), 5))
    for i, label in enumerate(target_rows):
        if label:
            targets[i, : len(label)] = torch.tensor(label, dtype=torch.float32)
    return torch.from_numpy(np.stack(images)).to(config.device), targets.to(config.device)


def _environment(torch, config: Experiment) -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "coco": version("pycocotools") if config.mode == "scientific" else None,
        "opencv": version("opencv-python-headless"),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name() if config.device == "cuda" else "cpu",
        "cudnn": torch.backends.cudnn.version() if config.device == "cuda" else None,
        "upstream": YOLOX_PIN,
        "research_code": {
            path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))
        },
    }


def _save(path: Path, state: dict, *, replace: bool = False) -> None:
    import torch

    buffer = io.BytesIO()
    torch.save(state, buffer)
    publish(path, buffer.getvalue(), replace=replace)


def _setup(config: Experiment) -> None:
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA unavailable. Verify the NVIDIA driver and CUDA PyTorch installation."
        )
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def _fit_epoch(
    model,
    optimizer,
    scaler,
    ema,
    batches: list[list[dict]],
    dataset: TrainSamples,
    config: Experiment,
    epoch: int,
    deadline: float | None = None,
) -> float:
    import torch

    model.train()
    total = 0.0
    for offset in range(0, len(batches), config.accumulation):
        if deadline is not None and monotonic() >= deadline:
            raise TrainingDeadline
        window = batches[offset : offset + config.accumulation]
        count = sum(map(len, window))
        optimizer.zero_grad(set_to_none=True)
        for batch in window:
            images, targets = _batch(batch, dataset, config, epoch)
            with torch.autocast(device_type=config.device, enabled=config.amp, dtype=torch.float16):
                loss = model(images, targets)["total_loss"]
            raw = float(loss.detach())
            if not math.isfinite(raw):
                raise ValueError(
                    "Training loss is nonfinite. Check inputs and retry using FP32 or a lower LR."
                )
            scaler.scale(loss * (len(batch) / count)).backward()
            total += raw * len(batch)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if ema is not None and scaler.get_scale() >= previous_scale:
            ema.update(model)
    return total / sum(map(len, batches))


class TrainingDeadline(Exception):
    """Stop at an accumulation boundary and resume from the last complete epoch."""


@contextmanager
def _training_mutex(run: Path, engineering: bool):
    if engineering:
        with closing(sqlite3.connect(run / "training.sqlite3", timeout=0)) as lock:
            try:
                lock.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise ValueError(f"{run}: cannot acquire training lock: {exc}") from exc
            yield
        return
    mutex = run / "training.lock"
    with mutex.open("x"):
        pass
    try:
        yield
    finally:
        mutex.unlink()


@contextmanager
def _gpu_samples(enabled: bool):
    """Sample real GPU busy percentage on the single-GPU engineering host."""
    samples = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            try:
                text = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--id=0",
                        "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                )
                value = int(text.strip())
                if 0 <= value <= 100 and not stop.is_set():
                    samples.append(value)
            except (OSError, ValueError, subprocess.SubprocessError):
                break
            stop.wait(1)

    worker = threading.Thread(target=sample, daemon=True) if enabled else None
    if worker:
        worker.start()
    try:
        yield samples
    finally:
        stop.set()
        if worker:
            worker.join()


def _save_training_state(checkpoint, state, model, optimizer, scheduler, scaler, ema) -> None:
    state.update(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        scaler=scaler.state_dict(),
        ema=ema.ema.state_dict() if ema else None,
        ema_updates=ema.updates if ema else 0,
    )
    _save(checkpoint, state, replace=True)


def _periodic(checkpoint: Path, config: Experiment, epoch: int) -> None:
    if epoch and (epoch % config.checkpoint_every == 0 or epoch == config.epochs):
        destination = checkpoint.with_name(f"epoch-{epoch:04d}.pt")
        if not destination.exists():
            os.link(checkpoint, destination)


def training_rows(payload: dict, config: Experiment) -> list[dict]:
    """Select the exact ordered training inputs shared by preflight and training."""
    inputs = payload["images"]
    if config.training_tier is not None:
        rank, _ = ranked_images(payload, config.tier_seed)
        members = {row["id"]: row for row in inputs}
        inputs = [members[iid] for iid in rank[: TIERS[config.training_tier]]]
    if config.max_train_images:
        order = np.random.default_rng(config.seed).permutation(len(inputs))[
            : config.max_train_images
        ]
        inputs = [inputs[index] for index in order]
    return inputs


def train(
    config: Experiment,
    root: Path,
    lock: Path,
    upstream: Path,
    run: Path,
    *,
    resume: bool = False,
    pretrained: Path | None = None,
    epochs_this_call: int | None = None,
    max_seconds: int | None = None,
    authorization: Path | None = None,
) -> dict:
    import torch

    engineering = config.mode == "engineering"
    if max_seconds is not None and (type(max_seconds) is not int or max_seconds < 1):
        raise ValueError("--max-seconds must be a positive integer")
    deadline = monotonic() + max_seconds if max_seconds else None
    train_data = load_partition(lock, config.dataset_lock_sha256, "train", engineering=engineering)
    grant_reference = None
    if engineering and not train_data["info"]["synthetic"]:
        from qorgau.research.engineering import authorized

        if authorization is None or not max_seconds or config.device != "cuda":
            raise ValueError(
                "Real engineering training requires a recorded host grant, CUDA and a time limit"
            )
        manifest, grant = authorized(lock.with_name("manifest.json"), authorization, remote=True)
        config_sha = fingerprint(asdict(config))
        files = {row["name"]: row["sha256"] for row in manifest["files"]}
        if (
            max_seconds > grant["max_seconds"]
            or files.get("lock.json") != config.dataset_lock_sha256
            or files.get("yolox_nano.pth") != config.checkpoint_sha256
            or config_sha
            not in {
                digest
                for name, digest in files.items()
                if name not in {"lock.json", "train.json"}
                and name.endswith(".json")
                and not name.startswith("data/")
            }
        ):
            raise ValueError(
                "Engineering config, checkpoint, lock and time limit must match the host grant"
            )
        grant_reference = grant["reference"]
    validation = (
        None if engineering else load_partition(lock, config.dataset_lock_sha256, "validation")
    )
    if validation is not None and not validation["annotations"]:
        raise ValueError("Validation must contain usable vehicle annotations")
    ignored: dict[int, list] = defaultdict(list)
    for annotation in train_data["ignored_regions"]:
        ignored[annotation["image_id"]].append(annotation)
    inputs = training_rows(train_data, config)
    labels: dict[int, list] = defaultdict(list)
    for annotation in train_data["annotations"]:
        labels[annotation["image_id"]].append(annotation)
    if not any(labels[row["id"]] for row in inputs):
        raise ValueError("The selected training images contain no labelled vehicles")
    augmentation = Augmentation(**(config.augmentation or {}))
    if (augmentation.mosaic and len(inputs) < 4) or (augmentation.mixup and len(inputs) < 2):
        raise ValueError("Composite augmentation requires sufficient training-only images")
    dataset = TrainSamples(
        root, labels, ignored, inputs, {row["id"]: i for i, row in enumerate(inputs)}, augmentation
    )
    if epochs_this_call is not None and epochs_this_call < 1:
        raise ValueError("--epochs-this-call must be positive")
    if (not resume and bool(pretrained) != bool(config.checkpoint_sha256)) or (
        resume and pretrained
    ):
        raise ValueError("Supply the pinned pretrained checkpoint only on the first invocation")
    _setup(config)
    if grant_reference:
        devices = subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines()
        gpu = torch.cuda.get_device_properties(0)
        if len(devices) != 1 or "L40S" not in gpu.name or gpu.total_memory < 44 * 2**30:
            raise ValueError("The engineering grant requires one NVIDIA L40S 48 GB GPU")
    model = build_model(config.architecture, upstream).to(config.device)
    from yolox.utils import ModelEMA

    ema = ModelEMA(model, config.ema_decay) if config.ema_decay else None
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    scaler = torch.amp.GradScaler(config.device, enabled=config.amp)
    environment = _environment(torch, config)
    identity = {
        "config": asdict(config),
        "environment": environment,
        "synthetic": train_data["info"]["synthetic"],
        "train_selection_sha256": fingerprint([row["sha256"] for row in inputs]),
    }
    checkpoint = run / "last.pt"
    state: dict = {
        "identity": identity,
        "history": [],
        "best": None,
        "best_epoch": 0,
        "best_ap": -1.0,
        "transfer": None,
    }
    if not resume:
        if pretrained:
            state["transfer"] = _transfer(model, pretrained, config)
        run.mkdir(parents=True, exist_ok=engineering)
    with _training_mutex(run, engineering):
        if resume:
            state = torch.load(checkpoint, map_location=config.device, weights_only=True)
            prior = state["identity"]
            if "mode" not in prior["config"]:
                prior["config"] = asdict(Experiment(**prior["config"]))
            if prior != identity:
                raise ValueError(
                    "Resume requires the same configuration, data lock, code and environment"
                )
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            if ema is not None:
                ema.ema.load_state_dict(state["ema"])
                ema.updates = state["ema_updates"]
        if engineering:
            if resume:
                _periodic(checkpoint, config, len(state["history"]))
            elif checkpoint.exists():
                raise ValueError(f"{run}: use --resume to recover the existing checkpoint")
            else:
                _save_training_state(checkpoint, state, model, optimizer, scheduler, scaler, ema)
        stop_reason = _run_epochs(
            config,
            model,
            optimizer,
            scheduler,
            scaler,
            ema,
            state,
            validation,
            dataset,
            checkpoint,
            epochs_this_call,
            deadline,
        )
        summary = {
            **identity,
            "history": state["history"],
            "best_epoch": None if engineering else state["best_epoch"],
            "best_ap50_95": None if engineering else state["best_ap"],
            "transfer": state["transfer"],
            "masked_training_images": sum(bool(ignored[row["id"]]) for row in inputs),
            "used_training_images": len(inputs),
            "checkpoint_sha256": sha256(checkpoint),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "free_run_filesystem_bytes": shutil.disk_usage(run).free,
            "selected_media_bytes": sum(
                local_file(root, row["file_name"]).stat().st_size for row in inputs
            ),
            "validation_manifest_sha256": sha256(lock.with_name("validation.json"))
            if validation is not None
            else None,
            "mode": config.mode,
            "stop_reason": stop_reason,
            "authorization_reference": grant_reference,
        }
        publish(run / "training.json", canonical(summary), replace=True)
        return summary


def _run_epochs(
    config,
    model,
    optimizer,
    scheduler,
    scaler,
    ema,
    state,
    validation,
    dataset,
    checkpoint,
    epochs_this_call,
    deadline=None,
) -> str:
    import torch

    inputs = dataset.pool
    first = len(state["history"])
    stop = min(config.epochs, first + epochs_this_call) if epochs_this_call else config.epochs
    for index in range(first, stop):
        if (
            validation is not None
            and index - state["best_epoch"] >= config.patience
            and state["best_epoch"]
        ):
            return "early_stopping"
        torch.manual_seed(config.seed + index)
        generator = np.random.default_rng(config.seed + index)
        shuffled = [inputs[i] for i in generator.permutation(len(inputs))]
        batches = [
            shuffled[i : i + config.batch_size] for i in range(0, len(inputs), config.batch_size)
        ]
        if config.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            with _gpu_samples(config.device == "cuda" and validation is None) as utilization:
                loss = _fit_epoch(
                    model, optimizer, scaler, ema, batches, dataset, config, index, deadline
                )
                if config.device == "cuda":
                    torch.cuda.synchronize()
                training_s = time.perf_counter() - started
        except TrainingDeadline:
            return "time_limit"
        inference = (ema.ema if ema else model).eval()
        metrics = None
        if validation is not None:
            predictions = []
            with torch.inference_mode():
                for row, tensor, scale in selected_rows(validation, dataset.root, config.size):
                    result = inference(torch.from_numpy(tensor).to(config.device)).cpu().numpy()
                    predictions.extend(decoded_rows(result, row, scale, config.nms_iou))
            metrics = coco_ap(validation, predictions)
        epoch_s = time.perf_counter() - started
        if metrics is not None and metrics["ap50_95"] > state["best_ap"]:
            state["best"] = {
                key: value.detach().cpu().clone() for key, value in inference.state_dict().items()
            }
            state["best_epoch"] = index + 1
            state["best_ap"] = metrics["ap50_95"]
        state["history"].append(
            {
                "epoch": index + 1,
                "training_s": training_s,
                "training_images": len(inputs),
                "training_images_per_s": len(inputs) / training_s,
                "validation_s": epoch_s - training_s if validation is not None else None,
                "epoch_s": epoch_s,
                "validation_and_training_s": epoch_s if validation is not None else None,
                "loss": loss,
                "lr": optimizer.param_groups[0]["lr"],
                "validation": metrics,
                "micro_batch": config.batch_size,
                "accumulation": config.accumulation,
                "effective_batch": config.batch_size * config.accumulation,
                "last_effective_batch": (len(inputs) - 1)
                % (config.batch_size * config.accumulation)
                + 1,
                "gpu_utilization_mean_pct": sum(utilization) / len(utilization)
                if utilization
                else None,
                "gpu_utilization_samples": len(utilization),
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated()
                if config.device == "cuda"
                else None,
                "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved()
                if config.device == "cuda"
                else None,
            }
        )
        scheduler.step()
        _save_training_state(checkpoint, state, model, optimizer, scheduler, scaler, ema)
        if validation is None:
            _periodic(checkpoint, config, index + 1)
            publish(
                checkpoint.with_name("epochs.json"),
                canonical({"mode": "engineering", "history": state["history"]}),
                replace=True,
            )
    return "completed" if stop == config.epochs else "epoch_limit"
