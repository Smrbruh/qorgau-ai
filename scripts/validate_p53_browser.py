"""Verify the P5.3 workspace in Edge and capture the two desktop layouts."""

from __future__ import annotations

import argparse
import secrets
import tempfile
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

from qorgau.api.auth import hash_password
from qorgau.api.db import Database
from validate_p5_browser import configure, navigate, read, server

VIEWPORTS = ((1920, 1080), (1366, 768))


def capture(page: Page, name: str, output: Path) -> None:
    for width, height in VIEWPORTS:
        page.set_viewport_size({"width": width, "height": height})
        page.evaluate("window.scrollTo(0, 0)")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), name
        if name == "monitoring":
            assert page.locator(".preview-frame").evaluate(
                "frame => Math.abs(frame.clientWidth - frame.parentElement.clientWidth) <= 1"
            )
        page.screenshot(path=output / f"{name}-{width}.png", animations="disabled")


def verify_session(page: Page, mode: str, frames: int) -> None:
    page.locator("select").filter(has=page.locator("option[value=pipeline]")).select_option(mode)
    page.get_by_label("Frame limit (optional)").fill(str(frames))
    with page.expect_response(
        lambda response: response.url.endswith("/api/v1/processing/start")
    ) as started:
        page.get_by_role("button", name="Start processing").click()
    assert started.value.ok, started.value.text()
    assert started.value.json()["mode"] == mode
    preview = page.get_by_role("img", name="Preview")
    expect(preview).to_be_visible()
    expect(preview).not_to_have_js_property("naturalWidth", 0)
    expect(page.locator(".video-panel .badge")).to_have_text(
        "Real footage" if mode == "pipeline" else "Synthetic replay"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", default=8076, type=int)
    args = parser.parse_args()
    clip = args.video.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    page_errors: list[str] = []
    http_errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="qorgau-p53-") as folder:
        root = Path(folder)
        db = Database(root / "control_center.sqlite3")
        password = secrets.token_urlsafe(24)
        salt = secrets.token_hex(16)
        db.create_user("operator", hash_password(password, salt), salt, "operator")
        with sync_playwright() as playwright, server(root, args.port) as origin:
            browser = playwright.chromium.launch(channel="msedge")
            page = browser.new_page(base_url=origin)
            page.set_default_timeout(40_000)

            def console(message) -> None:
                if message.type == "error" and not message.location.get("url", "").endswith(
                    "/api/v1/auth/me"
                ):
                    console_errors.append(message.text)

            def response(row) -> None:
                if row.status >= 400 and not (
                    row.status == 401 and row.url.endswith("/api/v1/auth/me")
                ):
                    http_errors.append(f"{row.status} {row.url}")

            page.on("console", console)
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            page.on("response", response)
            page.goto(origin, wait_until="domcontentloaded")
            page.get_by_role("button", name="РУС", exact=True).click()
            expect(page.locator("html")).to_have_attribute("lang", "ru")
            page.get_by_role("button", name="ҚАЗ", exact=True).click()
            expect(page.locator("html")).to_have_attribute("lang", "kk")
            page.get_by_role("button", name="ENG", exact=True).click()
            expect(page.get_by_role("heading", name="Sign in")).to_be_visible()
            assert page.request.get("/qorgau-logo.webp").ok
            assert page.request.get("/favicon-32.png").ok
            capture(page, "login", output)
            page.get_by_label("Username").fill("operator")
            page.get_by_label("Password").fill(password)
            page.get_by_role("button", name="Sign in").click()
            expect(page.get_by_role("heading", name="Operations overview")).to_be_visible()
            configure(page, clip)

            # Edit a persisted vertex through the keyboard-accessible numeric fields.
            before = read(page, "/zones?source_id=p5-video")["zones"][0]["points"]
            page.get_by_role("button", name="Edit vertices").click()
            page.locator("button[aria-pressed=false]").filter(has_text="1").first.click()
            page.get_by_label("X (px)").fill(str(before[0][0] + 2))
            page.get_by_role("button", name="Save", exact=True).click()
            page.get_by_role("button", name="Update zone").click()
            page.get_by_role("button", name="Save all zones").click()
            expect(page.get_by_role("status")).to_contain_text("Zones saved")
            after = read(page, "/zones?source_id=p5-video")["zones"][0]["points"]
            assert abs(after[0][0] - before[0][0] - 2) < 0.01
            capture(page, "zones", output)

            navigate(page, "Video sources")
            search = page.get_by_role("searchbox", name="Filter sources")
            search.fill("no-such-source")
            expect(page.get_by_text("No sources match the filter.")).to_be_visible()
            search.fill("")
            expect(page.get_by_text("P5 local video", exact=True)).to_be_visible()
            capture(page, "sources", output)

            navigate(page, "Live monitoring")
            verify_session(page, "pipeline", 240)
            expect(page.get_by_role("button", name="Open review")).to_be_visible(timeout=90_000)
            expect(page.get_by_text("Completed", exact=True).first).to_be_visible(timeout=90_000)
            capture(page, "monitoring", output)
            page.get_by_role("button", name="Open review").click()
            expect(page.get_by_role("heading", name="Event detail")).to_be_visible()
            expect(page.get_by_role("table").filter(has_text="Revision A")).to_be_visible()
            assert page.get_by_label("Revision A").locator("option").count() >= 3
            capture(page, "review", output)
            page.get_by_label("Review status").select_option("ACCEPTED")
            expect(page.get_by_text("No events match the current filters.")).to_be_visible()
            page.get_by_role("button", name="Clear filters").click()
            page.get_by_label("Reason (stored in the audit log)").fill("P5.3 demonstration review")
            with page.expect_response(lambda row: row.url.endswith("/review")) as reviewed:
                page.get_by_role("button", name="Mark inconclusive").click()
            assert reviewed.value.json()["event"]["review_status"] == "INCONCLUSIVE"
            expect(page.get_by_text("P5.3 demonstration review", exact=True)).to_be_visible()

            navigate(page, "Live monitoring")
            verify_session(page, "synthetic", 240)
            capture(page, "synthetic", output)
            page.get_by_role("button", name="Stop", exact=True).click()
            expect(page.get_by_text("Stopped", exact=True).first).to_be_visible()
            page.locator("nav button").first.focus()
            page.keyboard.press("Tab")
            assert page.evaluate(
                "document.activeElement.matches('nav button:focus-visible') && "
                "getComputedStyle(document.activeElement).outlineStyle === 'solid'"
            )
            assert not (page_errors or console_errors or http_errors), (
                page_errors,
                console_errors,
                http_errors,
            )
            browser.close()
    print("Edge workflows passed at 1920x1080 and 1366x768.")


if __name__ == "__main__":
    main()
