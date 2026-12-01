"""V1.3 training entry point for QORGAU-Vision-Nano.

Supports real datasets prepared by ``scripts/v1_3_dataset.py`` and a synthetic
``--synthetic-smoke`` mode used to validate the loop and export locally without
downloading data. PyTorch is optional; the script exits with an actionable message if
it is missing.

    python scripts/v1_3_train.py --synthetic-smoke --epochs 1 --export artifacts/v1_3/model.onnx
    python scripts/v1_3_train.py --manifest datasets/vehicles/dataset_manifest.json \
        --epochs 30 --batch 8 --amp --device cuda --resume auto \
        --export artifacts/v1_3/vision_nano.onnx
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qorgau.training.augment import AugmentConfig, augment_sample, letterbox_image  # noqa: E402
from qorgau.training.model import NanoConfig  # noqa: E402

# Keep downloaded pretrained weights inside the workspace: the user-level cache may be
# read-only in sandboxes, and weights must stay out of Git (artifacts/ is ignored).
os.environ.setdefault("TORCH_HOME", str(ROOT / "artifacts" / "torch-cache"))

INPUT = 416
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def require_torch():
    try:
        import torch
        import torchvision
    except ModuleNotFoundError as exc:
        print(
            "PyTorch/torchvision are not installed. Install pinned CPU wheels with:\n"
            "  pip install -r requirements-training.txt\n"
            "or on Brev: requirements-training-cu121.txt",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc
    return torch, torchvision


# --------------------------------------------------------------------------- data
class VehicleDataset:
    """Reads YOLOX-format labels referenced by a dataset manifest."""

    def __init__(self, manifest: dict, split: str, config: AugmentConfig, seed: int = 0):
        self.images = [item for item in manifest["images"] if item["split"] == split]
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.class_names = manifest["class_names"]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        import torch

        item = self.images[index]
        image = cv2.imread(item["image"], cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"cannot read image: {item['image']}")
        height, width = image.shape[:2]
        boxes, labels = [], []
        for line in Path(item["label"]).read_text(encoding="utf-8").splitlines():
            values = line.split()
            if len(values) != 5:
                continue
            class_id, cx, cy, bw, bh = int(values[0]), *map(float, values[1:])
            boxes.append(
                [
                    (cx - bw / 2) * width,
                    (cy - bh / 2) * height,
                    (cx + bw / 2) * width,
                    (cy + bh / 2) * height,
                ]
            )
            labels.append(class_id)
        boxes_array = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        labels_array = np.asarray(labels, dtype=np.int64)
        image, boxes_array, labels_array = augment_sample(
            image, boxes_array, labels_array, self.rng, self.config
        )
        canvas, scale, dx, dy = letterbox_image(image, (INPUT, INPUT))
        mapped = boxes_array * scale
        mapped[:, [0, 2]] += dx
        mapped[:, [1, 3]] += dy
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = (rgb - MEAN) / STD
        tensor = torch.from_numpy(tensor.transpose(2, 0, 1)).float()
        return tensor, {
            "boxes": torch.from_numpy(mapped.astype(np.float32)),
            "labels": torch.from_numpy(labels_array.astype(np.int64)),
            "image_size": (INPUT, INPUT),
            "scale": float(scale),
            "offset": (float(dx), float(dy)),
        }


def collate(batch):
    import torch

    images = torch.stack([item[0] for item in batch], dim=0)
    return images, [item[1] for item in batch]


# -------------------------------------------------------------------------- loss
def compute_loss(output, targets, num_classes: int, stride: int):
    import torch

    from qorgau.training.assignment import assign_targets

    batch, _channels, height, width = output.shape
    obj_loss = output.new_tensor(0.0)
    box_loss = output.new_tensor(0.0)
    cls_loss = output.new_tensor(0.0)
    positives = 0
    collisions = 0
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    smooth = torch.nn.functional.smooth_l1_loss
    for index, target in enumerate(targets):
        objectness, ltrb, classes, positive, stats = assign_targets(
            target["boxes"], target["labels"], height, width, stride, num_classes
        )
        collisions += stats["collisions"]
        objectness = objectness.to(output.device)
        ltrb = ltrb.to(output.device)
        classes = classes.to(output.device)
        positive = positive.to(output.device)
        obj_logits = output[index, 0]
        weight = torch.ones_like(obj_logits)
        weight[positive] = 4.0
        obj_loss = obj_loss + bce(obj_logits, objectness, weight=weight, reduction="mean")
        if positive.any():
            pred_ltrb = output[index, 1:5][:, positive]
            box_loss = box_loss + smooth(pred_ltrb, ltrb[:, positive], reduction="sum")
            cls_logits = output[index, 5 : 5 + num_classes][:, positive].transpose(0, 1)
            cls_loss = cls_loss + bce(
                cls_logits, classes[:, positive].transpose(0, 1), reduction="sum"
            )
            positives += int(positive.sum().item())
    normaliser = max(1, positives)
    return {
        "loss": (obj_loss + (box_loss + cls_loss) / normaliser) / max(1, batch),
        "obj": float(obj_loss.detach()) / max(1, batch),
        "box": float(box_loss.detach()) / normaliser,
        "cls": float(cls_loss.detach()) / normaliser,
        "positives": positives,
        "collisions": collisions,
    }


# ---------------------------------------------------------------------- training
def synthetic_manifest(tmp: Path, count: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    images_dir = tmp / "images"
    labels_dir = tmp / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": "synthetic-smoke",
        "license": "synthetic fixture (no third-party data)",
        "commercial_use": True,
        "class_names": ["car", "motorcycle", "bus", "truck"],
        "stats": {"images": count},
        "images": [],
        "splits": {"train": [], "val": [], "test": []},
    }
    for index in range(count):
        image = np.full((240, 320, 3), 90, dtype=np.uint8)
        for _ in range(int(rng.integers(1, 4))):
            x = int(rng.integers(10, 240))
            y = int(rng.integers(10, 160))
            w = int(rng.integers(24, 70))
            h = int(rng.integers(18, 50))
            colour = tuple(int(v) for v in rng.integers(40, 230, size=3))
            cv2.rectangle(image, (x, y), (x + w, y + h), colour, -1)
            image_path = images_dir / f"img_{index:03d}.jpg"
            cv2.imwrite(str(image_path), image)
            label = labels_dir / f"img_{index:03d}.txt"
            with label.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"0 {(x + w / 2) / 320:.6f} {(y + h / 2) / 240:.6f} "
                    f"{w / 320:.6f} {h / 240:.6f}\n"
                )
        split = "train" if index < count - 1 else "val"
        manifest["images"].append(
            {
                "image": str((images_dir / f"img_{index:03d}.jpg").resolve()),
                "label": str((labels_dir / f"img_{index:03d}.txt").resolve()),
                "split": split,
                "scene": f"synthetic-{index}",
                "boxes": 1,
            }
        )
        manifest["splits"][split].append(str(images_dir / f"img_{index:03d}.jpg"))
    return manifest


def evaluate_model(model, loader, device, stride: int, max_images: int = 50) -> dict:
    """Detection mAP/P/R on the validation split (loss is diagnostic only)."""
    import torch

    from qorgau.training.metrics import Detection, GroundTruth, evaluate_detections
    from qorgau.training.model import NanoConfig, raw_to_detections

    predictions: list[list[Detection]] = []
    ground_truth: list[list[GroundTruth]] = []
    seen = 0
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            outputs = model(images.to(device)).detach().cpu()
            decoded = raw_to_detections(
                outputs,
                NanoConfig(input_size=INPUT, num_classes=4, stride=stride),
                threshold=0.05,
                iou_threshold=0.5,
            )
            for detections, target in zip(decoded, targets, strict=True):
                scale = float(target["scale"])
                dx, dy = target["offset"]

                def to_original(box, scale=scale, dx=dx, dy=dy):
                    return (
                        (box[0] - dx) / scale,
                        (box[1] - dy) / scale,
                        (box[2] - dx) / scale,
                        (box[3] - dy) / scale,
                    )

                predictions.append(
                    [
                        Detection(
                            box=to_original(item["box"]),
                            score=item["score"],
                            class_id=item["class_id"],
                        )
                        for item in detections
                    ]
                )
                ground_truth.append(
                    [
                        GroundTruth(box=to_original(box.tolist()), class_id=int(label))
                        for box, label in zip(target["boxes"], target["labels"], strict=True)
                    ]
                )
            seen += len(images)
            if seen >= max_images:
                break
    if not ground_truth:
        return {
            "map50": 0.0,
            "map50_95": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "recall_by_size": {},
            "images": 0,
        }
    result = evaluate_detections(predictions, ground_truth, score_threshold=0.25).to_dict()
    result["images"] = len(ground_truth)
    return result


def train(args: argparse.Namespace) -> int:
    torch, _torchvision = require_torch()
    from qorgau.training.model import build_model

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    )
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.synthetic_smoke:
        output_dir = Path(args.output_dir) if args.output_dir else ROOT / "artifacts" / "v1_3_smoke"
        manifest = synthetic_manifest(output_dir / "data", args.smoke_images)
    else:
        if not args.manifest:
            raise SystemExit("--manifest is required unless --synthetic-smoke is used")
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        output_dir = Path(args.output_dir or "artifacts/v1_3_train")
    output_dir.mkdir(parents=True, exist_ok=True)

    augment = AugmentConfig()
    train_dataset = VehicleDataset(manifest, "train", augment, seed=args.seed)
    val_dataset = VehicleDataset(
        manifest,
        "val",
        AugmentConfig(
            horizontal_flip=0.0,
            small_object_prob=0.0,
            occlusion_prob=0.0,
            perspective_prob=0.0,
            low_light_prob=0.0,
        ),
        seed=args.seed + 1,
    )
    if len(train_dataset) == 0:
        raise SystemExit("training split is empty")
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate,
        drop_last=False,
        persistent_workers=args.workers > 0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate,
    )
    model = build_model(
        NanoConfig(
            input_size=INPUT,
            num_classes=4,
            stride=args.stride,
            pretrained_backbone=not args.no_pretrained,
        )
    ).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    start_epoch, best_map = 0, -1.0
    resume_path = None
    if args.resume and args.resume != "auto":
        resume_path = Path(args.resume)
    elif args.resume == "auto":
        candidate = output_dir / "last.pt"
        resume_path = candidate if candidate.is_file() else None
    if resume_path and resume_path.is_file():
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_map = float(checkpoint.get("best_map", -1.0))
        print(f"resumed {resume_path} at epoch {start_epoch} (best mAP50 {best_map:.4f})")

    history = []
    stale = 0
    for epoch in range(start_epoch, args.epochs):
        started = time.perf_counter()
        model.train()
        totals = {"loss": 0.0, "obj": 0.0, "box": 0.0, "cls": 0.0, "positives": 0, "collisions": 0}
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=args.amp and device.type == "cuda",
            ):
                output = model(images)
                losses = compute_loss(output, targets, 4, INPUT // args.stride)
            if scaler.is_enabled():
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(parameters, 5.0)
                optimizer.step()
            for key in ("loss", "obj", "box", "cls", "positives", "collisions"):
                totals[key] += losses[key]
        scheduler.step()
        steps = max(1, len(train_loader))
        model.eval()
        val_total, val_steps = 0.0, 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                output = model(images)
                val_total += float(compute_loss(output, targets, 4, INPUT // args.stride)["loss"])
                val_steps += 1
        metrics = evaluate_model(
            model, val_loader, device, args.stride, max_images=args.val_eval_images
        )
        record = {
            "epoch": epoch,
            "train_loss": float(totals["loss"]) / steps,
            "val_loss": float(val_total) / max(1, val_steps),
            "map50": metrics.get("map50", 0.0),
            "map50_95": metrics.get("map50_95", 0.0),
            "precision": metrics.get("precision", 0.0),
            "recall": metrics.get("recall", 0.0),
            "recall_by_size": metrics.get("recall_by_size", {}),
            "seconds": round(time.perf_counter() - started, 2),
            "images": len(train_dataset),
            "positives": int(totals["positives"]),
            "assignment_collisions": int(totals["collisions"]),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        print(json.dumps(record))
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_map": best_map,
            "config": {
                "input": INPUT,
                "num_classes": 4,
                "stride": args.stride,
                "classes": manifest.get("class_names", []),
            },
        }
        torch.save(checkpoint, output_dir / "last.pt")
        # Selection is by held-out detection mAP; training loss can never promote a
        # checkpoint. mAP50 is primary, mAP50-95 breaks ties.
        improved = record["map50"] > best_map + 1e-6 or (
            abs(record["map50"] - best_map) <= 1e-6
            and record["map50_95"] > (history[-2]["map50_95"] if len(history) > 1 else -1.0)
        )
        if improved:
            best_map = record["map50"]
            checkpoint["best_map"] = best_map
            torch.save(checkpoint, output_dir / "best.pt")
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop at epoch {epoch} (patience {args.patience})")
                break
        if args.smoke and epoch >= 0:
            break

    summary = {
        "epochs_run": len(history),
        "history": history,
        "best_map50": best_map,
        "selection_metric": "validation mAP50 (mAP50-95 tie-break); loss is diagnostic",
        "stride": args.stride,
        "synthetic_smoke": bool(args.synthetic_smoke),
        "device": str(device),
        "amp": bool(args.amp and device.type == "cuda"),
        "seconds_per_epoch": [record["seconds"] for record in history],
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if args.export:
        export_path = Path(args.export)
        export_parity(model, export_path, device, report_path=output_dir / "export_parity.json")
    return 0


def export_parity(model, export_path: Path, device, report_path: Path | None = None) -> None:
    import onnxruntime as ort
    import torch

    export_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.zeros((1, 3, INPUT, INPUT), dtype=torch.float32, device=device)
    torch.onnx.export(
        model,
        dummy,
        str(export_path),
        opset_version=17,
        input_names=["images"],
        output_names=["head"],
        do_constant_folding=True,
    )
    with torch.no_grad():
        reference = model(dummy).detach().cpu().numpy()
    session = ort.InferenceSession(str(export_path), providers=["CPUExecutionProvider"])
    exported = session.run(["head"], {"images": dummy.cpu().numpy()})[0]
    difference = float(np.max(np.abs(reference - exported)))
    payload = {
        "onnx": str(export_path),
        "input_shape": [1, 3, INPUT, INPUT],
        "output_shape": list(exported.shape),
        "max_abs_diff": difference,
        "parity_ok": difference <= 1e-4,
        "note": "Numerical parity only; detection parity requires the same preprocessing.",
    }
    print(json.dumps(payload))
    if report_path is not None:
        report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", default=None, help="'auto' or a checkpoint path")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--export", default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--stride", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument(
        "--val-eval-images", type=int, default=50, help="cap validation images used for mAP"
    )
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="stop after one epoch")
    parser.add_argument("--smoke-images", type=int, default=6)
    args = parser.parse_args(argv)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
