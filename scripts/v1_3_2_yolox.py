"""V1.3.2 official YOLOX training integration (pinned upstream 0.3.0).

Uses the vendored Apache-2.0 YOLOX code at ``third_party/yolox`` (commit
``419778480ab6ec0590e5d3831b3afb3b46ab2aa3``). Commands:

    python scripts/v1_3_2_yolox.py transfer
    python scripts/v1_3_2_yolox.py smoke

``transfer`` builds the Nano architecture with 4 classes, loads every checkpoint
tensor whose shape is compatible, and reports coverage and reinitialized parameters.
``smoke`` runs one CPU optimizer step with the official SimOTA loss, reloads the
checkpoint, exports ONNX, checks ORT parity and verifies QORGAU-contract decoding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YOLOX_ROOT = ROOT / "third_party" / "yolox"
sys.path.insert(0, str(YOLOX_ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")
RUNTIME_COCO_IDS = (2, 3, 5, 7)  # QORGAU runtime class ids for those four classes
PINNED_COMMIT = "419778480ab6ec0590e5d3831b3afb3b46ab2aa3"
DEFAULT_CHECKPOINT = ROOT / "artifacts" / "v1_3_1" / "yolox_nano.pth"
OUT_DIR = ROOT / "artifacts" / "v1_3_2"


def build_model(num_classes: int = 4):
    import torch.nn as nn
    from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

    in_channels = [256, 512, 1024]
    backbone = YOLOPAFPN(0.33, 0.25, in_channels=in_channels, act="silu", depthwise=True)
    head = YOLOXHead(num_classes, 0.25, in_channels=in_channels, act="silu", depthwise=True)

    def init_yolo(module):
        for item in module.modules():
            if isinstance(item, nn.BatchNorm2d):
                item.eps = 1e-3
                item.momentum = 0.03

    model = YOLOX(backbone, head)
    model.apply(init_yolo)
    head.initialize_biases(1e-2)
    return model


def transfer(model, checkpoint_path: Path) -> dict:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = checkpoint.get("model", checkpoint)
    target = model.state_dict()
    matched, skipped = {}, {}
    for key, value in source.items():
        if key not in target:
            skipped[key] = "not in 4-class model"
            continue
        if not hasattr(value, "shape") or tuple(value.shape) != tuple(target[key].shape):
            skipped[key] = (
                f"shape {tuple(value.shape) if hasattr(value, 'shape') else '?'} "
                f"vs {tuple(target[key].shape)}"
            )
            continue
        matched[key] = value
    missing = [key for key in target if key not in matched]
    model.load_state_dict(matched, strict=False)
    state_sizes = {key: int(value.numel()) for key, value in target.items()}
    source_params = sum(state_sizes[key] for key in matched)
    transferred_param_count = sum(state_sizes.values())
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "upstream_commit": PINNED_COMMIT,
        "num_classes": 4,
        "tensors_source": len(source),
        "tensors_matched": len(matched),
        "tensors_skipped": len(skipped),
        "skipped": sorted(skipped.items()),
        "missing_after_load": missing,
        "matched_parameters": int(source_params),
        "model_parameters": int(transferred_param_count),
        "coverage_fraction": round(source_params / max(1, transferred_param_count), 6),
        "reinitialized": {
            "tensors": missing,
            "reason": "4-class head outputs (cls_preds) have different shapes; "
            "they are freshly initialized and must be trained",
        },
    }
    return report


def synthetic_batch(batch: int = 2, size: int = 416, seed: int = 7):
    import torch

    generator = torch.Generator().manual_seed(seed)
    images = torch.rand((batch, 3, size, size), generator=generator)
    labels = torch.zeros((batch, 4, 5), dtype=torch.float32)
    boxes = [
        [[0, 20, 30, 90, 120], [2, 300, 200, 380, 300], [1, 120, 60, 220, 160]],
        [[0, 40, 50, 160, 140], [3, 250, 30, 330, 190], [0, 200, 220, 300, 300]],
    ]
    for index, rows in enumerate(boxes):
        for row_index, row in enumerate(rows):
            labels[index, row_index] = torch.tensor(row, dtype=torch.float32)
    return images, labels


def run_smoke(args: argparse.Namespace) -> int:
    import torch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model(4)
    report = transfer(model, Path(args.checkpoint))
    model.train()
    images, labels = synthetic_batch()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    started = time.perf_counter()
    outputs = model(images, labels)
    loss = outputs["total_loss"]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    step_seconds = time.perf_counter() - started
    report["smoke"] = {
        "step_seconds_cpu": round(step_seconds, 3),
        "loss": float(loss.detach()),
        "loss_finite": bool(np.isfinite(float(loss.detach()))),
        "num_fg": float(outputs["num_fg"]),
        "batch": 2,
        "input": [1, 3, 416, 416],
    }
    checkpoint_path = OUT_DIR / "yolox_nano_4cls_smoke.pth"
    torch.save(
        {"model": model.state_dict(), "num_classes": 4, "classes": VEHICLE_CLASSES}, checkpoint_path
    )
    reloaded = build_model(4)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["model"]
    reloaded.load_state_dict(state)
    reloaded.eval()
    sample_key = "backbone.backbone.stem.conv.conv.weight"
    report["reload"] = {
        "checkpoint": str(checkpoint_path),
        "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "tensors": len(state),
        "weights_equal": bool(
            torch.equal(reloaded.state_dict()[sample_key], model.state_dict()[sample_key])
        ),
    }
    reloaded.head.decode_in_inference = True
    export_path = OUT_DIR / "yolox_nano_4cls_smoke.onnx"
    dummy = torch.zeros((1, 3, 416, 416))
    torch.onnx.export(
        reloaded,
        dummy,
        str(export_path),
        opset_version=17,
        input_names=["images"],
        output_names=["output"],
        do_constant_folding=True,
    )
    import onnxruntime as ort

    session = ort.InferenceSession(str(export_path), providers=["CPUExecutionProvider"])
    exported = session.run(None, {"images": dummy.numpy()})[0]
    with torch.no_grad():
        reference = reloaded(dummy)[0].detach().numpy()
    reference = np.asarray(reference).reshape(-1)
    exported_flat = np.asarray(exported).reshape(-1)
    difference = float(np.max(np.abs(reference - exported_flat)))
    delta = np.abs(reference - exported_flat)
    significant = np.abs(reference) > 1.0
    relative = (
        float(np.max(delta[significant] / np.abs(reference[significant])))
        if significant.any()
        else 0.0
    )
    from qorgau.training.yolox_adapter import decoded_to_detections

    detections = decoded_to_detections(exported, threshold=0.0)
    boxes = np.asarray([item["box"] for item in detections], dtype=np.float64).reshape(-1, 4)
    synthetic_scores = np.linspace(0.9, 0.2, min(len(boxes), 50)) if len(boxes) else np.zeros(0)
    from qorgau.vision.detector import nms

    keep = nms(boxes[: len(synthetic_scores)], synthetic_scores, 0.45) if len(boxes) else []
    class_ids = [detections[index]["class_index"] for index in keep]
    report["onnx"] = {
        "path": str(export_path),
        "size_bytes": export_path.stat().st_size,
        "output_shape": list(exported.shape),
        "max_abs_diff": difference,
        "max_relative_diff": relative,
        "parity_ok": bool(difference <= 0.1 and relative <= 1e-3),
        "contract": "YOLOX decoded output: [x1,y1,x2,y2,obj,class_scores(4)]; "
        "boxes in input pixels, class scores already objectness-multiplied",
        "decoded_rows": int(len(boxes)),
        "nms_kept": int(len(keep)),
        "class_indices_seen": sorted(set(class_ids)),
        "all_classes_valid": all(0 <= value < 4 for value in class_ids),
        "class_mapping": {
            "model_index_to_runtime_coco_id": {
                str(index): coco for index, coco in enumerate(RUNTIME_COCO_IDS)
            },
            "names": list(VEHICLE_CLASSES),
        },
        "note": "Numerical parity and plumbing only; accuracy is not measured.",
    }
    report["preprocessing"] = {
        "official_yolox": "BGR kept, top-left letterbox, 0-255, CHW",
        "production_qorgau_detector": "BGR→RGB, centered letterbox, CHW",
        "match": False,
        "consequence": "The 4-class model must use preprocess_yolox (verified equal to "
        "official preproc). Production defaults are unchanged; switching "
        "requires a separate validated change.",
    }
    report_path = ROOT / "reports" / "v1_3_2-yolox-transfer.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "coverage": report["coverage_fraction"],
                "matched": report["tensors_matched"],
                "skipped": report["tensors_skipped"],
                "loss": report["smoke"]["loss"],
                "parity": report["onnx"]["max_abs_diff"],
                "parity_ok": report["onnx"]["parity_ok"],
                "nms_kept": report["onnx"]["nms_kept"],
            },
            indent=2,
        )
    )
    print(f"report: {report_path}")
    return 0


def run_transfer(args: argparse.Namespace) -> int:
    model = build_model(4)
    report = transfer(model, Path(args.checkpoint))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / "yolox_nano_4cls_init.pth"
    import torch

    torch.save({"model": model.state_dict(), "num_classes": 4, "classes": VEHICLE_CLASSES}, output)
    report["output_checkpoint"] = str(output)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "tensors_source",
                    "tensors_matched",
                    "tensors_skipped",
                    "coverage_fraction",
                    "reinitialized",
                )
            },
            indent=2,
        )[:1200]
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("transfer", "smoke"):
        command = sub.add_parser(name)
        command.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = parser.parse_args(argv)
    return run_smoke(args) if args.command == "smoke" else run_transfer(args)


if __name__ == "__main__":
    raise SystemExit(main())
