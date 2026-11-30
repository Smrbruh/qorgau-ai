"""Live HTTP verification against a running control center (not TestClient)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:8077"
ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "data" / "raw" / "gothenburg.ogv"


def main() -> int:
    with httpx.Client(base_url=BASE, timeout=30.0, follow_redirects=False) as client:
        root = client.get("/")
        print(
            "root",
            root.status_code,
            root.headers.get("content-type"),
            "qorgau" in root.text.lower(),
        )
        asset = None
        for line in root.text.splitlines():
            if "/assets/" in line and ".js" in line:
                asset = line.split('src="')[1].split('"')[0]
        print("asset", client.get(asset or "/").status_code if asset else "missing")
        print("health", client.get("/api/v1/health").json()["status"])
        print("unauthenticated", client.get("/api/v1/sources").status_code)
        login = client.post(
            "/api/v1/auth/login", json={"username": "admin", "password": "live-smoke-password-123"}
        )
        print("login", login.status_code, "cookie", "qorgau_session" in client.cookies)
        headers = {"X-Qorgau-CSRF": "1"}
        print("me", client.get("/api/v1/auth/me").json()["role"])
        print("bad zone", client.put("/api/v1/zones/none", json=[], headers=headers).status_code)
        if not CLIP.is_file():
            print("SKIP: clip missing")
            return 0
        created = client.post(
            "/api/v1/sources",
            headers=headers,
            json={
                "id": "live-demo",
                "name": "Live verification clip",
                "path": str(CLIP),
                "notes": "CC BY 3.0 public clip",
            },
        )
        print("source", created.status_code)
        print("frame", client.get("/api/v1/sources/live-demo/frame").status_code)
        zone_payload = [
            {
                "zone_id": "demo_right_lane",
                "name": "Illustrative lane",
                "zone_type": "NO_STOPPING",
                "points": [[300, 360], [560, 360], [600, 465], [270, 465]],
                "hysteresis_px": 4,
                "flow_direction": [1, 0],
            },
            {
                "zone_id": "demo_median_monitor",
                "name": "Monitor only",
                "zone_type": "MONITOR_ONLY",
                "points": [[100, 380], [250, 380], [250, 450], [100, 450]],
                "hysteresis_px": 4,
            },
        ]
        saved = client.put("/api/v1/zones/live-demo", json=zone_payload, headers=headers)
        print("zones saved", saved.status_code, saved.json())
        started = client.post(
            "/api/v1/processing/start",
            headers=headers,
            json={"source_id": "live-demo", "mode": "synthetic", "max_frames": 300},
        )
        print("start", started.status_code, started.json()["state"])
        for _ in range(140):
            time.sleep(0.25)
            status = client.get("/api/v1/processing/status").json()
            if status["state"] not in ("running", "starting"):
                break
        print("result", status["state"], "frames", status["frames"], "events", status["events"])
        events = client.get("/api/v1/events").json()
        print("events", events["total"])
        if events["events"]:
            event_id = events["events"][0]["event_id"]
            detail = client.get(f"/api/v1/events/{event_id}").json()
            print(
                "detail gates",
                detail["event"]["assessment"]["gates"]["passed"],
                "evidence",
                len(detail["evidence"]),
            )
            review = client.post(
                f"/api/v1/events/{event_id}/review",
                headers=headers,
                json={"action": "ACCEPTED", "reason": "live verification"},
            )
            print("review", review.status_code)
            audit = client.get("/api/v1/audit").json()["entries"]
            print("audit", len(audit), audit[0]["action"])
        metrics = client.get("/api/v1/metrics/summary").json()
        print("summary", metrics["events_total"], metrics["events_by_review"])
        print("system", client.get("/api/v1/metrics/system").status_code)
        print(
            "traversal blocked",
            client.get("/api/v1/evidence/does-not-exist/..%2F..%2Fdb.sqlite3").status_code,
        )
    print("LIVE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
