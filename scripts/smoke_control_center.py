"""End-to-end HTTP smoke test of the control center (no browser required).

Run with a throwaway database:

    python scripts/smoke_control_center.py
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("QORGAU_ADMIN_PASSWORD", "smoke-test-password-123")

from fastapi.testclient import TestClient  # noqa: E402

from qorgau.api.app import create_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts" / "cc_smoke"


def main() -> int:
    shutil.rmtree(BASE, ignore_errors=True)
    app = create_app(db_path=BASE / "db.sqlite3", runs_dir=BASE / "runs", artifacts_dir=BASE)
    client = TestClient(app)
    print("health", client.get("/api/v1/health").status_code)
    assert client.get("/api/v1/sources").status_code == 401
    login = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": os.environ["QORGAU_ADMIN_PASSWORD"]},
    )
    print("login", login.status_code, login.json()["user"])
    headers = {"X-Qorgau-CSRF": "1"}
    clip = ROOT / "data" / "raw" / "gothenburg.ogv"
    if not clip.is_file():
        print("SKIP pipeline: validation clip missing")
        return 0
    response = client.post(
        "/api/v1/sources",
        json={
            "id": "demo-gothenburg",
            "name": "Gothenburg demo (CC BY 3.0)",
            "path": str(clip),
            "notes": "Public CC BY 3.0 clip used for integration.",
        },
        headers=headers,
    )
    print(
        "source",
        response.status_code,
        response.json().get("resolution_w"),
        response.json().get("resolution_h"),
    )
    zones = [
        {
            "zone_id": "demo_right_lane",
            "name": "Illustrative right lane",
            "zone_type": "NO_STOPPING",
            "points": [[300, 360], [560, 360], [600, 465], [270, 465]],
            "hysteresis_px": 4,
            "flow_direction": [1, 0],
        },
    ]
    response = client.put("/api/v1/zones/demo-gothenburg", json=zones, headers=headers)
    print("zones", response.status_code, response.json())
    bad = client.put(
        "/api/v1/zones/demo-gothenburg",
        json=[{"zone_id": "bad", "name": "bad", "points": [[0, 0], [10, 0]]}],
        headers=headers,
    )
    print("invalid zone rejected", bad.status_code)
    assert bad.status_code == 422
    csrf = client.post(
        "/api/v1/processing/start", json={"source_id": "demo-gothenburg", "mode": "synthetic"}
    )
    print("csrf without header rejected", csrf.status_code)
    assert csrf.status_code == 403
    started = client.post(
        "/api/v1/processing/start",
        json={"source_id": "demo-gothenburg", "mode": "synthetic"},
        headers=headers,
    )
    print("synthetic start", started.status_code, started.json()["state"])
    for _ in range(120):
        time.sleep(0.25)
        snapshot = client.get("/api/v1/processing/status").json()
        if snapshot["state"] not in ("running", "starting"):
            break
    print("synthetic result", snapshot["state"], "frames", snapshot["frames"])
    events = client.get("/api/v1/events").json()
    print("events", events["total"], "disclaimer ok", "human review" in events["disclaimer"])
    if events["events"]:
        event = events["events"][0]
        reviewed = client.post(
            f"/api/v1/events/{event['event_id']}/review",
            json={"action": "ACCEPTED", "reason": "smoke review"},
            headers=headers,
        )
        print("review", reviewed.status_code, reviewed.json()["event"]["review_status"])
        evidence = client.get(f"/api/v1/events/{event['event_id']}").json()["evidence"]
        print("evidence rows", len(evidence))
        if evidence:
            name = Path(evidence[0]["path"]).name
            download = client.get(f"/api/v1/evidence/{event['event_id']}/{name}")
            print("evidence download", download.status_code, len(download.content))
    metrics = client.get("/api/v1/metrics/summary").json()
    print("metrics", metrics["events_total"], metrics["queue_depth"], metrics["events_by_review"])
    audit = client.get("/api/v1/audit").json()["entries"]
    print("audit entries", len(audit), "latest", audit[0]["action"])
    real = client.post(
        "/api/v1/processing/start",
        json={"source_id": "demo-gothenburg", "mode": "pipeline", "max_frames": 12},
        headers=headers,
    )
    print("pipeline start", real.status_code)
    for _ in range(160):
        time.sleep(0.5)
        snapshot = client.get("/api/v1/processing/status").json()
        if snapshot["state"] not in ("running", "starting"):
            break
    print(
        "pipeline result",
        snapshot["state"],
        "frames",
        snapshot["frames"],
        "error",
        snapshot["error"][:120],
    )
    preview = client.get("/api/v1/preview.mjpg")
    print("preview stream", preview.status_code, preview.headers.get("content-type"))
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
