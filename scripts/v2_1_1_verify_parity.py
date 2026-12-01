"""Verify PyTorch vs ONNX numerical parity for the exported UVH-26 YOLOX model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "yolox"))
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--exp", default="training/yolox_exp/qorgau_uvh26_4cls.py")
    parser.add_argument("--output", default="artifacts/v2_1_1/onnx_parity.json")
    args = parser.parse_args(argv)

    import torch
    from yolox.exp import get_exp

    from qorgau.training.model import NanoConfig  # noqa: F401  (ensures repo import path)

    exp = get_exp(args.exp, None)
    model = exp.get_model()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.head.decode_in_inference = True
    dummy = torch.zeros((1, 3, 416, 416), dtype=torch.float32)
    with torch.no_grad():
        reference = np.asarray(model(dummy)[0]).reshape(-1)

    import onnxruntime as ort

    session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    exported = np.asarray(session.run(None, {"images": dummy.numpy()})[0]).reshape(-1)
    delta = np.abs(reference - exported)
    significant = np.abs(reference) > 1.0
    relative = float(delta[significant].max() / np.abs(reference[significant]).max()) \
        if significant.any() else 0.0
    payload = {
        "checkpoint": args.checkpoint,
        "onnx": args.onnx,
        "reference_shape": list(model(dummy)[0].shape) if False else None,
        "max_abs_diff": float(delta.max()),
        "max_relative_diff": relative,
        "parity_ok": bool(delta.max() <= 0.1 and relative <= 1e-3),
        "note": "Decoded ONNX output vs PyTorch on a zero input; pixel/relative tolerance.",
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not payload["parity_ok"]:
        print("PARITY FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
