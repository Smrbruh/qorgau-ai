"""Serve the assisted version of the local QORGAU Pilot Review V2 COCO editor."""

from __future__ import annotations

import argparse
import json
import secrets
import webbrowser
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from qorgau.research.annotation import export
from qorgau.research.annotation_workspace import Workspace
from qorgau.research.io import canonical, fingerprint, publish, read_json


def _rows(workspace: Workspace, path: str) -> list[dict]:
    file = workspace.document(path)
    return read_json(file)["frames"] if file.is_file() else []


def editor(workspace: Workspace, port: int) -> ThreadingHTTPServer:
    """Create a token-scoped loopback editor for one local reviewer."""
    token = secrets.token_urlsafe(24)
    html = Path(__file__).with_suffix(".html").read_bytes()
    candidates = {row["file"]: row for row in _rows(workspace, "candidates.json")}
    privacy = {row["file"]: row for row in _rows(workspace, "privacy-queue.json")}
    resume = workspace.document("editor-position.json")
    duplicates_path = workspace.document("duplicates.json")
    pairs = read_json(duplicates_path)["image_pairs"] if duplicates_path.is_file() else []

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, format: str, *args: object) -> None:
            # The URL contains the local capability token.
            return

        def send(self, payload: bytes, mime: str = "application/json", status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                "img-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(payload)

        def route(self) -> tuple[str, str]:
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                raise ValueError("Use the editor's loopback address")
            url = urlsplit(self.path)
            prefix = f"/{token}/"
            if not url.path.startswith(prefix):
                raise ValueError("Unknown editor session")
            return url.path.removeprefix(prefix), parse_qs(url.query).get("file", [""])[0]

        def json(self, value: object) -> None:
            self.send(canonical(value))

        def do_GET(self) -> None:
            try:
                route, name = self.route()
                if route == "":
                    return self.send(html, "text/html; charset=utf-8")
                if route == "items":
                    rows = []
                    for file in workspace.items:
                        record = workspace.record(file)
                        candidate = candidates.get(file, {})
                        score = (
                            candidate.get("uncertainty", 0)
                            if candidate.get("sha256") == workspace.items[file]["sha256"]
                            else 0
                        )
                        rows.append(
                            {
                                "file": file,
                                "privacy": record["privacy"],
                                "reviewed": record["reviewed"],
                                "uncertainty": score,
                            }
                        )
                    rows.sort(
                        key=lambda row: (
                            row["reviewed"] or row["privacy"] == "exclude",
                            -row["uncertainty"],
                            row["file"],
                        )
                    )
                    last = read_json(resume).get("file") if resume.is_file() else None
                    return self.json({"items": rows, "last_file": last})
                if name not in workspace.items:
                    raise ValueError("Unknown pilot frame")
                if route == "image":
                    return self.send(workspace.image_bytes(name), "image/png")
                if route != "record":
                    raise ValueError("Unknown editor action")
                record = workspace.record(name)
                digest = workspace.items[name]["sha256"]
                candidate, flags = candidates.get(name, {}), privacy.get(name, {})
                legacy = workspace._legacy(name)
                self.json(
                    {
                        "record": record,
                        "revision": fingerprint(record),
                        "read_only": legacy["reviewed"] or legacy["privacy"] == "exclude",
                        "candidate_boxes": candidate.get("candidate_boxes", [])
                        if candidate.get("sha256") == digest
                        else [],
                        "privacy_regions": flags.get("regions", [])
                        if flags.get("sha256") == digest
                        else [],
                        "duplicates": [row for row in pairs if name in row["files"]]
                        if candidate.get("sha256") == digest
                        else [],
                        "box_duplicates": candidate.get("box_duplicates", [])
                        if candidate.get("sha256") == digest
                        else [],
                    }
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.send(str(exc).encode(), "text/plain; charset=utf-8", 400)

        def do_POST(self) -> None:
            try:
                route, name = self.route()
                origin = f"http://127.0.0.1:{self.server.server_port}"
                if (
                    self.headers.get("Origin") != origin
                    or self.headers.get("X-QORGAU-Review") != "1"
                ):
                    raise ValueError("Editor mutations require a same-origin request")
                if route == "export":
                    return self.json(export(workspace))
                if route == "position" and name in workspace.items:
                    publish(resume, canonical({"file": name}), replace=True)
                    return self.json({})
                if route not in {"save", "accept"} or name not in workspace.items:
                    raise ValueError("Unknown editor action")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1_000_000:
                    raise ValueError("Invalid review size")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict) or not isinstance(body.get("record"), dict):
                    raise ValueError("Invalid review record")
                record = workspace.save(
                    name, body["revision"], body["record"], accept=route == "accept"
                )
                self.json({"record": record, "revision": fingerprint(record)})
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.send(str(exc).encode(), "text/plain; charset=utf-8", 400)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.review_url = f"http://127.0.0.1:{server.server_port}/{token}/"
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with editor(Workspace(args.workspace), args.port) as server:
        print(server.review_url, flush=True)
        if not args.no_browser:
            webbrowser.open(server.review_url)
        with suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    main()
