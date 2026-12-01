"""V1.3.1 architecture audit: ONNX latency, size and memory on the N100.

Compares untrained QORGAU-Vision-Nano stride-8/16/32 heads against the official
pretrained YOLOX-Nano ONNX graph. This measures *architecture cost only*; it says
nothing about accuracy, and the untrained exports have no detection ability.

    python scripts/bench_v1_3_1_architectures.py
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "artifacts" / "torch-cache"))

from qorgau.vision.metrics import read_process_ram_mb  # noqa: E402

OUT = ROOT / "artifacts" / "v1_3_1"
ONNX_YOLOX = ROOT / "models" / "yolox_nano.onnx"


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))
    return ordered[index]


def count_onnx_params(path: Path) -> int:
    import onnx

    model = onnx.load(str(path))
    total = 0
    for initializer in model.graph.initializer:
        dims = list(initializer.dims)
        count = 1
        for dim in dims:
            count *= int(dim)
        total += count
    return total


def load_session(path: Path, threads: int = 4):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    rss_before = read_process_ram_mb() or 0.0
    started = time.perf_counter()
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    load_s = time.perf_counter() - started
    rss_loaded = read_process_ram_mb() or 0.0
    return {
        "session": session,
        "load_s": load_s,
        "rss_before": rss_before,
        "rss_loaded": rss_loaded,
        "input_name": session.get_inputs()[0].name,
        "output_shapes": [list(output.shape) for output in session.get_outputs()],
        "params": count_onnx_params(path),
        "size_bytes": path.stat().st_size,
        "path": str(path.relative_to(ROOT)),
    }


def time_session(session, input_name: str, runs: int) -> list[float]:
    dummy = np.zeros((1, 3, 416, 416), dtype=np.float32)
    times = []
    for _ in range(runs):
        begin = time.perf_counter()
        session.run(None, {input_name: dummy})
        times.append((time.perf_counter() - begin) * 1000.0)
    return times


def measure_all(paths: dict[str, Path], rounds: int = 3, runs: int = 15) -> dict:
    prepared = {name: load_session(path) for name, path in paths.items()}
    for payload in prepared.values():
        time_session(payload["session"], payload["input_name"], 3)  # warm-up
    samples: dict[str, list[float]] = {name: [] for name in prepared}
    for _ in range(rounds):
        for name, payload in prepared.items():
            samples[name].extend(time_session(payload["session"], payload["input_name"], runs))
    results: dict[str, dict] = {}
    rss_now = read_process_ram_mb() or 0.0
    for name, payload in prepared.items():
        times = samples[name]
        results[name] = {
            "path": payload["path"],
            "size_bytes": payload["size_bytes"],
            "params": payload["params"],
            "load_s": round(payload["load_s"], 3),
            "rss_before_mib": round(payload["rss_before"], 1),
            "rss_after_load_mib": round(payload["rss_loaded"], 1),
            "rss_after_all_mib": round(rss_now, 1),
            "rss_session_delta_mib": round(payload["rss_loaded"] - payload["rss_before"], 1),
            "latency_ms": {
                "mean": round(statistics.fmean(times), 3),
                "median": round(statistics.median(times), 3),
                "p95": round(percentile(times, 95), 3),
                "min": round(min(times), 3),
                "max": round(max(times), 3),
            },
            "fps": round(1000.0 / statistics.fmean(times), 2),
            "samples": len(times),
            "output_shapes": payload["output_shapes"],
        }
    return results


def export_nano(stride: int, width: int = 128, pretrained: bool = False) -> Path:
    import torch

    from qorgau.training.model import NanoConfig, build_model

    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"vision_nano_s{stride}_w{width}.onnx"
    model = build_model(
        NanoConfig(stride=stride, width=width, pretrained_backbone=pretrained)
    ).eval()
    dummy = torch.zeros((1, 3, 416, 416))
    torch.onnx.export(
        model,
        dummy,
        str(target),
        opset_version=17,
        input_names=["images"],
        output_names=["head"],
        do_constant_folding=True,
    )
    return target


def main() -> int:
    import onnxruntime  # noqa: F401

    paths: dict[str, Path] = {}
    if ONNX_YOLOX.is_file():
        paths["yolox_nano_pretrained"] = ONNX_YOLOX
    for stride, width in (
        (8, 64),
        (16, 64),
        (8, 96),
        (16, 96),
        (8, 128),
        (16, 128),
        (32, 128),
    ):
        paths[f"qorgau_nano_s{stride}_w{width}_untrained"] = export_nano(stride, width)
    results = {
        "label": "V1.3.1 untrained architecture comparison (accuracy not measured)",
        "host": "Intel N100, Windows 11",
        "threads": 4,
        "input": [1, 3, 416, 416],
        "protocol": "3 interleaved rounds x 15 runs after 3 warm-up runs per model",
        "models": measure_all(paths),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "architectures.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for name, payload in results["models"].items():
        print(
            f"{name}: {payload['fps']} FPS, {payload['latency_ms']['mean']} ms, "
            f"{payload['size_bytes'] / 1e6:.2f} MB, {payload['params']:,} params, "
            f"RSS +{payload['rss_session_delta_mib']} MiB"
        )
    print(f"report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
