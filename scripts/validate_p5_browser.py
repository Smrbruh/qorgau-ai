"""Run both P5 demos in Chromium and measure the real-video run over loopback HTTP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import socket
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import httpx
from playwright.sync_api import Page, expect, sync_playwright

from qorgau.api.auth import hash_password
from qorgau.api.db import Database


@contextmanager
def server(root: Path, port: int):
    base = f"http://127.0.0.1:{port}"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
    command = (
        "import sys, uvicorn; from qorgau.api.app import create_app; "
        "uvicorn.run(create_app(artifacts_dir=sys.argv[1]), port=int(sys.argv[2]), access_log=False)"
    )
    with (root / "server.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", command, str(root), str(port)],
            stdout=log,
            stderr=log,
        )
        try:
            with httpx.Client(base_url=base, trust_env=False, timeout=1) as client:
                for _ in range(100):
                    if process.poll() is not None:
                        break
                    try:
                        if client.get("/api/v1/health").is_success:
                            yield base
                            return
                    except httpx.TransportError:
                        pass
                    time.sleep(0.1)
            raise RuntimeError(f"server did not start, see {root / 'server.log'}")
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        check=True,
                    )
                else:
                    process.terminate()
                process.wait(timeout=15)


def read(page: Page, path: str):
    response = page.request.get(f"/api/v1{path}")
    assert response.ok, f"{path}: HTTP {response.status}"
    return response.json()


def navigate(page: Page, name: str) -> None:
    page.locator("nav").get_by_role("button", name=name).click()


def configure(page: Page, clip: Path) -> None:
    navigate(page, "Video sources")
    page.get_by_label("Identifier").fill("p5-video")
    page.get_by_label("Display name").fill("P5 local video")
    page.get_by_label("Absolute file path").fill(str(clip))
    page.get_by_role("button", name="Add source").click()
    expect(page.get_by_text("P5 local video", exact=True)).to_be_visible()

    navigate(page, "Zone editor")
    svg = page.locator(".zone-canvas svg.drawable")
    svg.scroll_into_view_if_needed()
    for x, y in ((0.03, 0.03), (0.97, 0.03), (0.97, 0.97), (0.03, 0.97)):
        point = svg.evaluate(
            """(svg, [x, y]) => {
                const box = svg.viewBox.baseVal;
                const point = new DOMPoint(x * box.width, y * box.height)
                    .matrixTransform(svg.getScreenCTM());
                return [point.x, point.y];
            }""",
            [x, y],
        )
        page.mouse.click(*point)
    page.get_by_label("Zone name").fill("P5 illustrative area")
    page.get_by_role("button", name="New zone").click()
    page.get_by_role("button", name="Save all zones").click()
    expect(page.get_by_text("Zones saved (1)", exact=True)).to_be_visible()
    assert len(read(page, "/zones?source_id=p5-video")["zones"][0]["points"]) == 4


def run_video(page: Page, base: str, mode: str, frames: int) -> tuple[dict, dict]:
    navigate(page, "Live monitoring")
    page.locator("select").filter(has=page.locator("option[value=pipeline]")).select_option(mode)
    if mode == "synthetic":
        expect(page.locator(".warn-note")).to_be_visible()
    page.get_by_placeholder("300").fill(str(frames))
    idle_ram = read(page, "/metrics/system")["process_ram_mb"]
    with page.expect_response(lambda res: res.url.endswith("/api/v1/processing/start")) as start:
        page.get_by_role("button", name="Start processing").click()
    assert start.value.ok, start.value.text()
    session_id = start.value.json()["session_id"]
    preview = page.get_by_role("img", name="Preview")
    expect(preview).to_be_visible()
    preview_deadline = time.monotonic() + 12
    while time.monotonic() < preview_deadline:
        if preview.evaluate("(image) => image.naturalWidth") > 0:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("browser did not decode a preview frame")

    samples: list[tuple[float, int, float, float]] = []
    cookies = {item["name"]: item["value"] for item in page.context.cookies()}
    with httpx.Client(base_url=base, cookies=cookies, timeout=5, trust_env=False) as client:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            started = time.monotonic()
            status = client.get("/api/v1/processing/status").raise_for_status().json()
            elapsed = time.monotonic() - started
            if status["state"] not in {"starting", "running"}:
                break
            if mode == "pipeline" and status["frames"] >= 20:
                system = client.get("/api/v1/metrics/system").raise_for_status().json()
                if system["processing"]["state"] == "running":
                    samples.append((started, status["frames"], elapsed, system["process_ram_mb"]))
            time.sleep(0.15)
        assert status["state"] == "completed" and status["frames"] == frames, status
        assert status["mode"] == mode and status["session_id"] == session_id

    if mode == "synthetic":
        return status, {}
    assert len(samples) >= 2
    latencies = [sample[2] * 1000 for sample in samples]
    return status, {
        "interval_frames": [samples[0][1], samples[-1][1]],
        "application_fps": round(
            (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0]), 2
        ),
        "working_set_mib_idle": idle_ram,
        "working_set_mib_peak_sample": max(sample[3] for sample in samples),
        "status_http_samples": len(latencies),
        "status_http_p50_ms": round(statistics.median(latencies), 2),
        "status_http_p95_ms": round(
            statistics.quantiles(latencies, n=100, method="inclusive")[94], 2
        ),
    }


def verify_evidence(page: Page, event_id: str) -> list[dict]:
    rows = read(page, f"/events/{event_id}")["evidence"]
    assert rows
    for row in rows:
        filename = quote(Path(row["path"]).name)
        result = page.request.get(f"/api/v1/evidence/{event_id}/{filename}")
        assert result.ok and hashlib.sha256(result.body()).hexdigest() == row["sha256"]
    return rows


def review(page: Page, status: dict) -> str:
    events = read(page, "/events?source_id=p5-video")["events"]
    event = next(event for event in events if event["session_id"] == status["session_id"])
    assert event["mode"] == status["mode"] and event["review_status"] == "PENDING_REVIEW"
    navigate(page, "Events & review")
    page.get_by_role("row").filter(has_text=f"#{event['track_id']}").filter(
        has_text=event["zone_id"]
    ).first.click()
    expect(page.get_by_text(event["event_id"], exact=True)).to_be_visible()
    files = page.locator("details > summary").filter(has_text="Evidence files")
    if files.count() and not files.first.evaluate("node => node.parentElement.open"):
        files.first.click()
    expect(page.get_by_role("link", name="metadata", exact=False).first).to_be_visible()
    if status["mode"] == "synthetic":
        expect(
            page.locator(".warn-note").get_by_text("SYNTHETIC REPLAY", exact=False)
        ).to_be_visible()
    verify_evidence(page, event["event_id"])
    page.get_by_label("Reason (stored in the audit log)").fill("P5 workflow demonstration")
    with page.expect_response(
        lambda res: res.url.endswith(f"/events/{event['event_id']}/review")
    ) as response:
        page.get_by_role("button", name="Mark inconclusive").click()
    assert response.value.ok, response.value.text()
    return event["event_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument(
        "--output", required=True, type=Path, help="new directory for local artifacts"
    )
    parser.add_argument("--mode", choices=("both", "pipeline", "synthetic"), default="both")
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--port", type=int, default=8079)
    parser.add_argument("--channel", default="msedge")
    args = parser.parse_args()
    clip = args.video.resolve(strict=True)
    root = args.output.resolve()
    root.mkdir(parents=True)
    db = Database(root / "control_center.sqlite3")
    password = secrets.token_urlsafe(24)
    salt = secrets.token_hex(16)
    db.create_user("operator", hash_password(password, salt), salt, "operator")

    results = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        page = browser.new_page(
            base_url=f"http://127.0.0.1:{args.port}",
            viewport={"width": 1440, "height": 1000},
        )
        page.set_default_timeout(12_000)
        page.add_init_script("localStorage.setItem('qorgau.locale', 'en')")
        with server(root, args.port) as base:
            page.goto(base, wait_until="domcontentloaded")
            page.get_by_label("Username").fill("operator")
            page.get_by_label("Password").fill(password)
            page.get_by_role("button", name="Sign in").click()
            expect(page.get_by_role("heading", name="Operations overview")).to_be_visible()
            configure(page, clip)
            modes = ("pipeline", "synthetic") if args.mode == "both" else (args.mode,)
            for mode in modes:
                status, perf = run_video(page, base, mode, args.frames)
                event_id = review(page, status)
                results[mode] = {
                    "session_id": status["session_id"],
                    "event_id": event_id,
                    "frames": status["frames"],
                    "events": status["events"],
                    **perf,
                }
                if mode == "pipeline":
                    metrics = root / "runs" / status["session_id"] / "metrics.json"
                    results[mode]["pipeline"] = json.loads(metrics.read_text(encoding="utf-8"))[
                        "context"
                    ]
        with server(root, args.port) as base:
            page.goto(base, wait_until="domcontentloaded")
            expect(page.get_by_role("heading", name="Operations overview")).to_be_visible()
            assert read(page, "/auth/me")["role"] == "operator"
            assert read(page, "/sources")["sources"][0]["id"] == "p5-video"
            assert len(read(page, "/zones?source_id=p5-video")["zones"]) == 1
            sessions = read(page, "/processing/sessions")["sessions"]
            for result in results.values():
                event_id = result["event_id"]
                event = read(page, f"/events/{event_id}")["event"]
                assert (
                    event["review_status"] == "INCONCLUSIVE"
                    and event["review"]["reviewer"] == "operator"
                )
                assert any(
                    row["id"] == result["session_id"] and row["state"] == "completed"
                    for row in sessions
                )
                verify_evidence(page, event_id)
        browser.close()
    results["restart_verified"] = True
    output = json.dumps(results, indent=2)
    (root / "result.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
