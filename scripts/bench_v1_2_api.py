"""Benchmark local app throughput and status latency under a research recipe."""

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import cv2
import httpx
import uvicorn

from diagnose_v1_1 import Scene, read_manifest
from evaluate_v1_svmot import latency
from fetch_v1_2_svmot import COUNT, WINDOWS
from fetch_v1_svmot import ROOT, private_root
from qorgau.api.app import create_app
from qorgau.api.auth import create_session_token, hash_password
from qorgau.api.db import Database
from qorgau.config import load_config
from qorgau.vision import pipeline
from qorgau.vision.tracker import ByteTracker
from v1_2_detectors import build
from vision_v1_2 import SCREEN, TRACKERS, ObservedIoU, detect


class ResearchDetector:
    def __init__(self, inner, options):
        self.inner, self.options = inner, options

    def detect(self, frame):
        return detect(self.inner, frame, self.options)[0]

    def warmup(self):
        if hasattr(self.inner, "warmup"):
            self.inner.warmup()

    def close(self):
        self.inner.close()


def serve(folder, models, recipe, tracker, port):
    settings = SCREEN[recipe]
    cfg = load_config(ROOT / "configs/default.yaml")

    def detector(_):
        return ResearchDetector(
            build(
                settings["model"],
                models,
                cfg,
                settings.get("backend", "ort"),
                settings.get("normalize", False),
            ),
            settings,
        )

    def tracker_factory(config):
        return (
            ObservedIoU() if tracker == "iou" else ByteTracker(replace(config, **TRACKERS[tracker]))
        )

    if (recipe, tracker) != ("nano", "default"):
        pipeline.create_detector = detector
        pipeline.ByteTracker = tracker_factory
    uvicorn.run(create_app(artifacts_dir=folder), host="127.0.0.1", port=port, access_log=False)


def run(folder, clip, frame_count, models, recipe, tracker, port, width, height):
    folder.mkdir()
    salt = secrets.token_hex(16)
    db = Database(folder / "control_center.sqlite3")
    user = db.create_user("research", hash_password(secrets.token_urlsafe(24), salt), salt, "admin")
    url = f"http://127.0.0.1:{port}/api/v1/"
    with (folder / "server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                __file__,
                "serve",
                str(folder),
                str(models),
                recipe,
                tracker,
                str(port),
            ],
            stdout=log,
            stderr=log,
        )
        try:
            with httpx.Client(
                base_url=url,
                trust_env=False,
                timeout=5,
                headers={"Authorization": f"Bearer {create_session_token(db, user)}"},
            ) as api:
                for _ in range(80):
                    if process.poll() is not None:
                        raise RuntimeError("research server failed to start")
                    try:
                        if api.get("health").is_success:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.15)
                api.post(
                    "sources", json={"id": "dev", "name": "Development scene", "path": str(clip)}
                ).raise_for_status()
                polygon = [[1, 1], [width - 2, 1], [width - 2, height - 2], [1, height - 2]]
                api.put(
                    "zones/dev",
                    json=[{"zone_id": "demo_roi", "name": "Demo ROI", "points": polygon}],
                ).raise_for_status()
                start = time.perf_counter()
                api.post(
                    "processing/start",
                    json={"source_id": "dev", "mode": "pipeline", "max_frames": frame_count},
                ).raise_for_status()
                samples, ram = [], []
                while time.perf_counter() - start < 180:
                    now = time.perf_counter()
                    state = api.get("processing/status").raise_for_status().json()
                    delta = (time.perf_counter() - now) * 1000
                    if state["state"] not in {"starting", "running"}:
                        break
                    if state["frames"] >= 10:
                        samples.append(delta)
                        ram.append(
                            api.get("metrics/system").raise_for_status().json()["process_ram_mb"]
                        )
                    time.sleep(0.12)
                elapsed = time.perf_counter() - start
                if state["state"] != "completed" or state["frames"] != frame_count or not samples:
                    log.flush()
                    raise RuntimeError(
                        f"research pipeline did not finish: {state.get('error', '')}"
                    )
                return {
                    "frames": frame_count,
                    "wall_s": elapsed,
                    "fps": frame_count / elapsed,
                    "sampled_peak_working_set_mib": max(ram),
                    "api_status_ms": latency(samples),
                    "api_samples": len(samples),
                }
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        check=True,
                        timeout=15,
                    )
                else:
                    process.terminate()
                process.wait(timeout=15)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        folder, models, recipe, tracker, port = sys.argv[2:]
        serve(Path(folder), Path(models), recipe, tracker, int(port))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("recipe", choices=SCREEN)
    parser.add_argument("tracker", choices=TRACKERS)
    parser.add_argument("--port", type=int, default=8068)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = private_root(args.data)
    if read_manifest(root)["split"] != "development":
        raise ValueError("API timing uses only the development recording")
    seq = WINDOWS["development"]["scene_01"]
    scene = Scene(root, seq, COUNT)
    with tempfile.TemporaryDirectory(prefix="v1-2-lab-") as folder:
        folder = Path(folder)
        clip = folder / "development.avi"
        writer = cv2.VideoWriter(
            str(clip), cv2.VideoWriter_fourcc(*"MJPG"), scene.fps, (scene.width, scene.height)
        )
        if not writer.isOpened():
            raise RuntimeError("MJPEG benchmark video writer unavailable")
        try:
            for _ in range(2):
                for packet in scene.packets():
                    writer.write(packet.image)
        finally:
            writer.release()
        output = {}
        for i, (recipe, tracker) in enumerate(
            (
                ("nano", "default"),
                (args.recipe, args.tracker),
                (args.recipe, args.tracker),
                ("nano", "default"),
            )
        ):
            row = run(
                folder / f"run-{i}",
                clip,
                COUNT * 2,
                args.models.resolve(),
                recipe,
                tracker,
                args.port,
                scene.width,
                scene.height,
            )
            output[str(i)] = {"recipe": recipe, "tracker": tracker, **row}
            print(recipe, tracker, round(row["fps"], 2), flush=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
