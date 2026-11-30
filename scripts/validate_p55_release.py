"""Replay paired observations and measure a bounded Windows loopback release gate."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import secrets
import statistics
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import httpx

from qorgau.api.auth import create_session_token, hash_password
from qorgau.api.db import Database
from qorgau.config import PROJECT_ROOT, load_config
from qorgau.intelligence.context_experiment import ContextIntelligenceEngine
from qorgau.intelligence.engine import ViolationEngine
from qorgau.intelligence.evaluation.harness import scenario_frames
from qorgau.intelligence.evaluation.scenarios import build_scenario
from qorgau.intelligence.evaluation.stress_scenarios import build_stress_scene
from qorgau.intelligence.policies import load_policy
from qorgau.intelligence.serialization import iter_replay_frames
from qorgau.intelligence.zones import load_zones

CLI = [sys.executable, "-m", "qorgau"]


def paired(root: Path, run: str) -> dict:
    folder = root / "runs" / run
    entry = next(iter(load_zones(folder / "zones.yaml").sources.values()))
    tracks = folder / "tracks.jsonl"
    timeline = tracks.with_suffix(".timeline.jsonl")
    observed = tuple(
        iter_replay_frames(
            tracks,
            timeline_path=timeline,
            source_id=entry.source_id,
            resolution=entry.resolution,
        )
    )
    assert observed and any(frame.tracks for frame in observed)
    dropped = tuple(
        replace(frame, tracks=(), frame_processed=False) if index % 7 == 0 else frame
        for index, frame in enumerate(observed, 1)
    )
    policy = load_policy(PROJECT_ROOT / "configs/demo_policy.yaml")
    config = load_config().intelligence
    flags = {
        name: getattr(config, name)
        for name in (
            "enable_context",
            "enable_quality_gates",
            "enable_occlusion_handling",
            "enable_spatial_hysteresis",
            "enable_robust_motion",
        )
    }

    def compare(frames, zones, calibration) -> dict:
        calibrations = {zones[0].source_id: calibration} if calibration else {}
        engines = {
            "B4": ViolationEngine(list(zones), policy, calibrations=calibrations, **flags),
            "experimental": ContextIntelligenceEngine(
                list(zones),
                policy,
                calibrations=calibrations,
                context_mode="collective",
                gaps=flags["enable_occlusion_handling"],
                **flags,
            ),
        }
        for frame in frames:
            for engine in engines.values():
                engine.observe(frame)
        output = {"frames": len(frames), "unprocessed": sum(not f.frame_processed for f in frames)}
        for label, engine in engines.items():
            engine.finalize("validation_end")
            output[label] = sorted(
                (event.zone_id, event.track_id, round(event.start_s, 3))
                for event in engine.events.values()
            )
        return output

    result = {
        "recorded_observations": compare(observed, entry.zones, entry.calibration),
        "recorded_with_dropped_observations": compare(dropped, entry.zones, entry.calibration),
        "synthetic_diagnostics": {},
    }
    for kind, seed in (("stop_inside", 55001), ("drive_through", 55002)):
        spec = build_scenario(kind, seed)
        result["synthetic_diagnostics"][kind] = compare(
            scenario_frames(spec),
            spec.zones,
            spec.calibration,
        )
    for kind, seed in (("queue_stop_go", 55003), ("combined", 55004)):
        stress = build_stress_scene(kind, seed)
        result["synthetic_diagnostics"][kind] = compare(
            stress.frames,
            (stress.zone,),
            stress.calibration,
        )
    return result


def process_cpu_s(pid: int) -> float:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    times = [wintypes.FILETIME() for _ in range(4)]
    try:
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)
    return sum((value.dwHighDateTime << 32) | value.dwLowDateTime for value in times[2:]) / 1e7


def serve_gate(args, target: Path, browser: dict, token: str, baseline: Path) -> dict:
    command = [
        *CLI,
        "serve",
        "--db",
        str(target),
        "--runs",
        str(args.browser / "runs"),
        "--port",
        str(args.port),
        "--config-baseline",
        str(baseline),
    ]
    log_path = args.output / "server.log"
    with (
        log_path.open("w", encoding="utf-8") as log,
        subprocess.Popen(command, stdout=log, stderr=log) as process,
    ):
        try:
            return exercise(args, browser, token, process, log_path)
        finally:
            if process.poll() is None:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True,
                    check=True,
                    timeout=15,
                )
                process.wait(timeout=15)


def exercise(args, browser: dict, token: str, process: subprocess.Popen, log_path: Path) -> dict:
    base = f"http://127.0.0.1:{args.port}/api/v1"
    with httpx.Client(
        base_url=base, headers={"Authorization": f"Bearer {token}"}, trust_env=False, timeout=5
    ) as http:
        for _ in range(100):
            if process.poll() is not None:
                raise RuntimeError("anchored server exited, inspect server.log")
            try:
                system = http.get("metrics/system").raise_for_status().json()
                break
            except httpx.TransportError:
                time.sleep(0.1)
        else:
            raise RuntimeError("anchored server did not start")
        # The Windows virtualenv launcher can spawn a separate Python process.
        match = re.search(r"Started server process \[(\d+)\]", log_path.read_text(encoding="utf-8"))
        if match is None:
            raise RuntimeError("could not identify the Uvicorn process for CPU measurement")
        server_pid = int(match[1])
        security = http.get("security/status").raise_for_status().json()
        assert security["configuration"] == security["model"] == "verified"
        assert security["audit"]["ok"]
        assert security["evidence"]["checked"] and not security["evidence"]["failures"]
        evidence = {}
        for mode in ("pipeline", "synthetic"):
            event_id = browser[mode]["event_id"]
            detail = http.get(f"events/{event_id}").raise_for_status().json()
            assert detail["event"]["review_status"] == "INCONCLUSIVE" and detail["evidence"]
            for row in detail["evidence"]:
                name = quote(Path(row["path"]).name)
                data = http.get(f"evidence/{event_id}/{name}").raise_for_status().content
                assert data and len(data) == row["bytes"]
                assert hashlib.sha256(data).hexdigest() == row["sha256"]
            evidence[mode] = len(detail["evidence"])
        idle = system["process_ram_mb"]
        cpu_start = process_cpu_s(server_pid)
        start = time.perf_counter()
        http.post(
            "processing/start",
            json={
                "source_id": "p5-video",
                "mode": "pipeline",
                "max_frames": args.frames,
            },
        ).raise_for_status()
        ram, latency = [], []
        while time.perf_counter() - start < args.timeout:
            request = time.perf_counter()
            status = http.get("processing/status").raise_for_status().json()
            request_ms = (time.perf_counter() - request) * 1000
            if status["state"] not in {"starting", "running"}:
                break
            if status["frames"] >= 20:
                latency.append(request_ms)
                if len(latency) % 3 == 1:
                    ram.append(
                        http.get("metrics/system").raise_for_status().json()["process_ram_mb"]
                    )
            time.sleep(0.25)
        elapsed = time.perf_counter() - start
        cpu_s = process_cpu_s(server_pid) - cpu_start
        assert status["state"] == "completed" and status["frames"] == args.frames, status
        assert len(latency) >= 2 and ram and cpu_s > 0
        cores = os.cpu_count() or 1
        return {
            "frames": status["frames"],
            "seconds": round(elapsed, 2),
            "fps": round(status["frames"] / elapsed, 2),
            "cpu_seconds": round(cpu_s, 2),
            "cpu_percent_of_host_logical_capacity": round(100 * cpu_s / elapsed / cores, 2),
            "logical_cores": cores,
            "idle_rss_mib": idle,
            "sampled_peak_rss_mib": max(ram),
            "rss_samples": len(ram),
            "status_samples": len(latency),
            "status_p50_ms": round(statistics.median(latency), 2),
            "status_p95_ms": round(statistics.quantiles(latency, n=100, method="inclusive")[94], 2),
            "events": status["events"],
            "evidence_downloads": evidence,
            "configuration": security["configuration"],
            "model": security["model"],
        }


def run(*arguments: str) -> dict:
    result = subprocess.run([*CLI, *arguments], check=True, capture_output=True, timeout=30)
    return json.loads(result.stdout) if result.stdout else {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--openssl", default="openssl")
    parser.add_argument("--port", type=int, default=8077)
    parser.add_argument("--frames", type=int, default=1500)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    if os.name != "nt" or not 100 <= args.frames <= 10_000 or args.timeout < 30:
        parser.error("requires Windows, 100–10,000 frames and a timeout of at least 30 seconds")
    args.output.mkdir(parents=True)
    target = args.browser / "control_center.sqlite3"
    browser = json.loads((args.browser / "result.json").read_text(encoding="utf-8"))
    assert browser["restart_verified"]
    comparison = paired(args.browser, browser["pipeline"]["session_id"])
    baseline = args.output / "config-sha256.json"
    run("security", "config-baseline", "--output", str(baseline))
    db = Database(target)
    salt = secrets.token_hex(16)
    admin = db.create_user(
        f"p55-{secrets.token_hex(4)}", hash_password(secrets.token_urlsafe(24), salt), salt, "admin"
    )
    token = create_session_token(db, admin)
    checkpoint, public = args.output / "audit-checkpoint.json", args.output / "audit-public.pem"
    audit = ["--db", str(target), "--openssl", args.openssl]
    with tempfile.TemporaryDirectory(prefix="qorgau-p55-key-") as folder:
        private = Path(folder) / "private.pem"
        subprocess.run(
            [args.openssl, "genpkey", "-algorithm", "ED25519", "-out", str(private)],
            check=True,
            timeout=15,
        )
        subprocess.run(
            [args.openssl, "pkey", "-in", str(private), "-pubout", "-out", str(public)],
            check=True,
            timeout=15,
        )
        signed = run(
            "security",
            "audit-checkpoint",
            *audit,
            "--private-key",
            str(private),
            "--output",
            str(checkpoint),
        )
    try:
        endurance = serve_gate(args, target, browser, token, baseline)
    finally:
        db.execute("DELETE FROM auth_tokens WHERE user_id = ?", (admin,))
        db.execute("DELETE FROM users WHERE id = ?", (admin,))
    verified = run(
        "security",
        "audit-verify",
        *audit,
        "--checkpoint",
        str(checkpoint),
        "--public-key",
        str(public),
    )
    assert signed["ok"] and verified["ok"] and verified["entries"] > signed["entries"]
    payload = {
        "paired": comparison,
        "endurance": endurance,
        "signed_entries": signed["entries"],
        "verified_entries_after_append": verified["entries"],
    }
    rendered = json.dumps(payload, indent=2)
    (args.output / "release-result.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
