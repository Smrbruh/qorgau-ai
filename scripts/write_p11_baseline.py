import json
import platform
import sys
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path

from qorgau.vision.metrics import hardware_info, read_process_ram_mb


def tests(path: str) -> dict:
    root = ET.parse(path).getroot()
    suite = root.find("testsuite")
    return {
        "tests": int(suite.get("tests", 0)),
        "failures": int(suite.get("failures", 0)),
        "errors": int(suite.get("errors", 0)),
        "skipped": int(suite.get("skipped", 0)),
        "seconds": round(float(suite.get("time", 0.0)), 2),
    }


bench = json.loads(Path("artifacts/benchmark_p11_baseline.json").read_text(encoding="utf-8"))
metrics = bench["metrics"]
lat = metrics["latencies"]
payload = {
    "report": "P1.1 baseline reproduction (before hardening)",
    "measured_utc": "2026-11-30",
    "git_branch": "feat/p1-hardening-p2-intelligence",
    "git_base": "origin/main @ 0574415 (P0/P1 merged)",
    "environment": hardware_info(),
    "python": {
        "version": platform.python_version(),
        "executable": sys.executable,
        "opencv": version("opencv-python-headless"),
        "onnxruntime": version("onnxruntime"),
        "numpy": version("numpy"),
    },
    "previously_reported": {
        "source": "reports/p1-report.md (P1 delivery)",
        "tests_full": 142,
        "median_benchmark_fps": 22.43,
        "mean_e2e_ms": "38.9-48.9",
        "p95_e2e_ms": "47.5-70.0",
        "peak_ram_mib": 108.5,
        "note": "Not re-used as a measured fact; reproduced independently below.",
    },
    "reproduced": {
        "tests": tests("artifacts/pytest-baseline.xml"),
        "benchmark": {
            "source": bench["source"],
            "frames": bench["benchmark"]["measured_frames"],
            "warmup_frames": bench["benchmark"]["warmup_frames"],
            "processed_fps": metrics["processed_fps"],
            "mean_e2e_ms": lat["frame_total_ms"]["mean_ms"],
            "median_e2e_ms": lat["frame_total_ms"]["median_ms"],
            "p95_e2e_ms": lat["frame_total_ms"]["p95_ms"],
            "p99_e2e_ms": lat["frame_total_ms"]["p99_ms"],
            "inference_mean_ms": lat["inference_ms"]["mean_ms"],
            "peak_rss_mib": metrics["ram_rss_mb"],
            "threads": bench["runtime"]["threads"],
            "providers": bench["runtime"]["providers"],
            "model_sha256": bench["model"]["sha256"],
        },
        "ram_after_run_mib": round(read_process_ram_mb() or 0.0, 1),
    },
    "conditions": (
        "Intel N100 mini-PC, Windows 11, ONNX Runtime 1.20.1 CPUExecutionProvider, "
        "YOLOX-Nano 416x416, 640x480 CC BY 3.0 clip, 30 warm-up frames excluded."
    ),
    "notes": [
        "The baseline was reproduced before any P1.1 change; artifacts/pytest-baseline.xml "
        "and artifacts/benchmark_p11_baseline.json are the raw records.",
        "Run-to-run variance on this CPU is large (thermal throttling); subsequent "
        "comparisons use per-stage latency, not only FPS.",
    ],
}
Path("reports/p1_1_baseline.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
print("written reports/p1_1_baseline.json")
