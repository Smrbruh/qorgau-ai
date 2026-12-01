"""V1.3.5: interleaved Control Center benchmark, candidate vs production.

Same source, zones, frame limit and polling in both arms. The candidate is enabled
only through the opt-in ``QORGAU_CONFIG_PATH`` environment variable; production uses
the default configuration. Order is P-C-C-P to spread thermal drift.

    python scripts/bench_v1_3_5_control_center.py
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
PORT = 8098
BASE = f"http://127.0.0.1:{PORT}"
PASSWORD = "v135-benchmark-password-123"
PYTHON = sys.executable
CANDIDATE = ROOT / "configs" / "experimental_v1_3_4.yaml"


def wait_health(client: httpx.Client, timeout: float = 30.0) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        try:
            if client.get(f"{BASE}/api/v1/health").status_code == 200:
                return time.perf_counter() - started
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise RuntimeError("server did not become healthy")


def run_once(label: str, config_path: Path | None, index: int) -> dict:
    db = ROOT / "artifacts" / "v1_3_5" / f"{label}_{index}.sqlite3"
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    env = dict(os.environ, QORGAU_ADMIN_PASSWORD=PASSWORD)
    if config_path is not None:
        env["QORGAU_CONFIG_PATH"] = str(config_path)
    else:
        env.pop("QORGAU_CONFIG_PATH", None)
    process = subprocess.Popen(
        [PYTHON, "-m", "qorgau", "serve", "--port", str(PORT), "--db", str(db)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        with httpx.Client(timeout=10.0) as client:
            startup_s = wait_health(client)
            client.post(
                f"{BASE}/api/v1/auth/login", json={"username": "admin", "password": PASSWORD}
            )
            headers = {"X-Qorgau-CSRF": "1"}
            client.post(
                f"{BASE}/api/v1/sources",
                headers=headers,
                json={
                    "id": "bench",
                    "name": "Benchmark clip",
                    "path": str(ROOT / "data" / "raw" / "gothenburg.ogv"),
                },
            )
            client.put(
                f"{BASE}/api/v1/zones/bench",
                headers=headers,
                json=[
                    {
                        "zone_id": "bench_zone",
                        "name": "Benchmark zone",
                        "zone_type": "NO_STOPPING",
                        "points": [[300, 360], [560, 360], [600, 465], [270, 465]],
                        "hysteresis_px": 4,
                        "flow_direction": [1, 0],
                    }
                ],
            )
            client.post(
                f"{BASE}/api/v1/processing/start",
                headers=headers,
                json={"source_id": "bench", "mode": "pipeline", "max_frames": 120},
            )
            latencies: list[float] = []
            rss: list[float] = []
            started = time.perf_counter()
            last = None
            while time.perf_counter() - started < 180:
                begin = time.perf_counter()
                status = client.get(f"{BASE}/api/v1/processing/status").json()
                latencies.append((time.perf_counter() - begin) * 1000.0)
                system = client.get(f"{BASE}/api/v1/metrics/system").json()
                rss.append(float(system.get("process_ram_mb") or 0.0))
                last = status
                if status["state"] not in ("running", "starting"):
                    break
                time.sleep(0.2)
            wall_s = time.perf_counter() - started
            preview = client.get(f"{BASE}/api/v1/preview.mjpg")
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    ordered = sorted(latencies)
    return {
        "arm": label,
        "config": str(config_path) if config_path else "production default",
        "run": index,
        "startup_s": round(startup_s, 2),
        "state": (last or {}).get("state"),
        "frames": (last or {}).get("frames"),
        "worker_fps": (last or {}).get("fps"),
        "events": (last or {}).get("events"),
        "wall_s": round(wall_s, 2),
        "api_p50_ms": round(statistics.median(latencies), 2),
        "api_p95_ms": round(ordered[int(0.95 * (len(ordered) - 1))], 2),
        "rss_peak_mib": round(max(rss) if rss else 0.0, 1),
        "preview_status": preview.status_code,
        "preview_bytes": len(preview.content),
        "host_condition": "Edge/OneDrive/other apps active; interleaved P-C-C-P",
    }


def main() -> int:
    order = [
        ("production", None),
        ("candidate", CANDIDATE),
        ("candidate", CANDIDATE),
        ("production", None),
    ]
    results = []
    for index, (label, path) in enumerate(order, start=1):
        payload = run_once(label, path, index)
        results.append(payload)
        print(
            json.dumps(
                {
                    key: payload[key]
                    for key in ("arm", "run", "worker_fps", "api_p95_ms", "rss_peak_mib", "wall_s")
                }
            )
        )
    output = ROOT / "reports" / "v1_3_5-control-center.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
