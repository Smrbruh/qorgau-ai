"""Validate localhost Security Center, bounded inference, and crash recovery in Edge."""

from __future__ import annotations

import argparse
import json
import secrets
import tempfile
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from qorgau.api.auth import hash_password
from qorgau.api.db import Database
from validate_p5_browser import navigate, read, server


def login(page, origin: str, role: str, password: str) -> None:
    page.add_init_script("localStorage.setItem('qorgau.locale', 'en')")
    page.goto(origin, wait_until="domcontentloaded")
    page.get_by_label("Username").fill(role)
    page.get_by_label("Password").fill(password)
    page.get_by_role("button", name="Sign in").click()
    expect(page.get_by_role("heading", name="Operations overview")).to_be_visible()


def mutate(page, path: str, data: dict) -> dict:
    response = page.request.post(f"/api/v1{path}", data=data, headers={"X-Qorgau-CSRF": "1"})
    assert response.ok, f"{path}: HTTP {response.status} {response.text()}"
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8075)
    parser.add_argument("--frames", type=int, default=360)
    args = parser.parse_args()
    clip = args.video.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qorgau-p54-") as work, sync_playwright() as session:
        root = Path(work)
        db = Database(root / "control_center.sqlite3")
        passwords = {}
        for role in ("operator", "admin"):
            password, salt = secrets.token_urlsafe(24), secrets.token_hex(16)
            db.create_user(role, hash_password(password, salt), salt, role)
            passwords[role] = password
        browser = session.chromium.launch(channel="msedge")
        base = f"http://127.0.0.1:{args.port}"
        operator = browser.new_page(base_url=base)
        with server(root, args.port) as origin:
            login(operator, origin, "operator", passwords["operator"])
            expect(operator.get_by_role("button", name="Security Center")).to_have_count(0)
            assert operator.request.get("/api/v1/security/status").status == 403
            mutate(
                operator,
                "/sources",
                {
                    "id": "p54-local",
                    "name": "Authorized local fixture",
                    "path": str(clip),
                },
            )
            started = time.monotonic()
            mutate(
                operator,
                "/processing/start",
                {
                    "source_id": "p54-local",
                    "mode": "pipeline",
                    "max_frames": args.frames,
                },
            )
            polls = 0
            while time.monotonic() - started < 120:
                status = read(operator, "/processing/status")
                polls += 1
                if status["state"] not in ("running", "starting"):
                    break
                time.sleep(0.25)
            elapsed = round(time.monotonic() - started, 3)
            assert status["state"] == "completed" and status["frames"] == args.frames, status
            interrupted = mutate(
                operator,
                "/processing/start",
                {
                    "source_id": "p54-local",
                    "mode": "pipeline",
                    "max_frames": 1000,
                },
            )["session_id"]
            assert read(operator, "/processing/status")["state"] in ("running", "starting")
        operator.close()
        with server(root, args.port) as origin:
            admin = browser.new_page(base_url=base, viewport={"width": 1440, "height": 900})
            errors = []
            admin.on("pageerror", lambda error: errors.append(str(error)))
            admin.on(
                "console",
                lambda message: errors.append(message.text)
                if message.type == "error" and "content security policy" in message.text.lower()
                else None,
            )
            login(admin, origin, "admin", passwords["admin"])
            rows = read(admin, "/processing/sessions")["sessions"]
            assert next(row for row in rows if row["id"] == interrupted)["state"] == "failed"
            navigate(admin, "Security Center")
            expect(admin.get_by_role("heading", name="Security Center")).to_be_visible()
            expect(admin.get_by_text("sessions_recovered", exact=True)).to_be_visible()
            checks = read(admin, "/security/status")
            assert checks["audit"]["ok"] and checks["model"] == "verified", checks
            assert not errors, errors
            admin.screenshot(path=args.output / "p5_4-security-center.png")
            print(
                json.dumps(
                    {
                        "browser": browser.version,
                        "frames": status["frames"],
                        "seconds": elapsed,
                        "status_polls": polls,
                        "recovered_after_forced_exit": True,
                        "operator_security_status": 403,
                        "audit_entries": checks["audit"]["entries"],
                        "model": checks["model"],
                        "console_errors": errors,
                    }
                )
            )
        browser.close()


if __name__ == "__main__":
    main()
